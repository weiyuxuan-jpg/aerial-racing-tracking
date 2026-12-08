"""Score car boxes (a detector run, or tracks) against a person's boxes, one video at a time.

    python scripts/eval_detections.py --truth 人工标注/赛车标注/<shot>/annotations/car_boxes.csv
                                      --pred outputs/multi/<shot>/detections.csv
                                      --video <the truth's video value> [--iou 0.5]
                                      [--score 0.3] [--classes car,truck] [--nms-iou 0.5]
                                      [--no-centre-rule] [--source detector] [--out FILE.json]

Only frames present in the truth table are scored (a frame with no car is a valid "no car"
frame); sampled frames left out of the table are not scored at all. Predictions are matched to
true boxes one-to-one, in descending score order, each to the unmatched true box with the
highest IoU, if IoU >= --iou. For small true boxes (< 32 px on the shorter side) a prediction
whose centre lies inside the box also matches, unless --no-centre-rule: a few pixels of offset
decide IoU for a 30 px car.

Reported per video (never pooled), at the operating threshold --score: precision, recall, F1,
misses and false boxes (also per frame), IoU of the matched pairs, recall by size (small /
medium / large) and by the truth's visibility. AP is the area under the precision-recall curve
over ALL predictions kept (after --min-score and --classes), with all-point interpolation (as in
PASCAL VOC 2010+), at the same matching rule. Boxes and frames without an ``annotator`` are
counted, as are rows with an empty ``checked_by``; the result says when it is not a human
reference. ``--source`` keeps only predictions whose source starts with it (e.g. ``detector``):
motion candidates are not car detections and are scored only when asked for explicitly.
``--classes`` keeps only predictions with these labels; with several classes, --nms-iou merges
their overlapping boxes (class-agnostic NMS), as a detector run with those classes would.
``--suppress-contained F`` is an optional post-processing variant (off by default): it drops
partial boxes lying mostly inside a higher-scoring box; results with it must be reported as such.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aerialrace import runinfo

SMALL, LARGE = 32, 96  # shorter side, px


def iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def centre_inside(t, p) -> bool:
    cx, cy = p[0] + p[2] / 2, p[1] + p[3] / 2
    return t[0] <= cx <= t[0] + t[2] and t[1] <= cy <= t[1] + t[3]


def matches(t, p, thr: float, centre_rule: bool = True) -> bool:
    if iou(t, p) >= thr:
        return True
    return centre_rule and min(t[2], t[3]) < SMALL and centre_inside(t, p)


def size_bin(b) -> str:
    s = min(b[2], b[3])
    return "small" if s < SMALL else ("large" if s >= LARGE else "medium")


def agnostic_nms(pred: pd.DataFrame, thr: float) -> pd.DataFrame:
    """Class-agnostic NMS per frame (greedy by score)."""
    keep = []
    for _, g in pred.groupby("frame"):
        g = g.sort_values("score", ascending=False)
        boxes = g[["x", "y", "w", "h"]].to_numpy(float)
        kept: list[int] = []
        for i in range(len(g)):
            if all(iou(boxes[i], boxes[j]) <= thr for j in kept):
                kept.append(i)
        keep += list(g.index[kept])
    return pred.loc[sorted(keep)]


def suppress_contained(pred: pd.DataFrame, frac: float) -> pd.DataFrame:
    """Per frame, greedy by score: drop a box when >= ``frac`` of its own area lies inside a box
    already kept (partial boxes of one large car from overlapping tiles, which IoU-based NMS
    keeps because their IoU with the whole-car box is small)."""
    keep = []
    for _, g in pred.groupby("frame"):
        g = g.sort_values("score", ascending=False)
        b = g[["x", "y", "w", "h"]].to_numpy(float)
        kept: list[int] = []
        for i in range(len(g)):
            inside = False
            for j in kept:
                ix = max(0.0, min(b[i, 0] + b[i, 2], b[j, 0] + b[j, 2]) - max(b[i, 0], b[j, 0]))
                iy = max(0.0, min(b[i, 1] + b[i, 3], b[j, 1] + b[j, 3]) - max(b[i, 1], b[j, 1]))
                if ix * iy >= frac * b[i, 2] * b[i, 3]:
                    inside = True
                    break
            if not inside:
                kept.append(i)
        keep += list(g.index[kept])
    return pred.loc[sorted(keep)]


def average_precision(scores, tps, n_true: int) -> float | None:
    """All-point interpolated AP (PASCAL VOC 2010+) from per-prediction scores and TP flags."""
    if n_true == 0:
        return None
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores, float), kind="stable")
    tp = np.asarray(tps, float)[order]
    rec = np.cumsum(tp) / n_true
    prec = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def evaluate(
    truth: pd.DataFrame,
    pred: pd.DataFrame,
    thr: float = 0.5,
    score: float = 0.0,
    centre_rule: bool = True,
) -> dict:
    """One video: truth rows (frame, x, y, w, h[, visibility, annotator]) with empty x for a frame
    without cars; prediction rows (frame, x, y, w, h, score[, label]). Matching uses every
    prediction; counts are at ``score``; AP uses every prediction."""
    frames = sorted(truth.frame.unique())
    has_box = truth.dropna(subset=["x", "y", "w", "h"])
    pred = pred[pred.frame.isin(frames)]
    pred_recs, gt_recs = [], []
    for f in frames:
        g = has_box[has_box.frame == f]
        T = [tuple(r) for r in g[["x", "y", "w", "h"]].to_numpy(float)]
        vis = list(g["visibility"].fillna("?")) if "visibility" in g else ["?"] * len(T)
        P = pred[pred.frame == f].sort_values("score", ascending=False, kind="stable")
        best: dict[int, tuple[float, float]] = {}  # truth index -> (score, iou)
        for idx, p in zip(P.index, P[["x", "y", "w", "h"]].to_numpy(float), strict=True):
            cand = [
                (iou(t, p), j)
                for j, t in enumerate(T)
                if j not in best and matches(t, p, thr, centre_rule)
            ]
            j = max(cand)[1] if cand else None
            s = float(P.at[idx, "score"])
            if j is not None:
                best[j] = (s, iou(T[j], p))
            pred_recs.append(
                {
                    "frame": int(f),
                    "x": p[0],
                    "y": p[1],
                    "w": p[2],
                    "h": p[3],
                    "score": s,
                    "label": P.at[idx, "label"] if "label" in P else "",
                    "tp": j is not None,
                    "truth_row": int(g.index[j]) if j is not None else None,
                    "iou": round(iou(T[j], p), 4) if j is not None else None,
                }
            )
        for j, t in enumerate(T):
            s, ov = best.get(j, (None, None))
            gt_recs.append(
                {
                    "frame": int(f),
                    "truth_row": int(g.index[j]),
                    "x": t[0],
                    "y": t[1],
                    "w": t[2],
                    "h": t[3],
                    "visibility": vis[j],
                    "size": size_bin(t),
                    "match_score": s,
                    "match_iou": None if ov is None else round(ov, 4),
                    "hit": s is not None and s >= score,
                }
            )
    cols = ["frame", "x", "y", "w", "h", "score", "label", "tp"]
    pr = pd.DataFrame(pred_recs) if pred_recs else pd.DataFrame(columns=cols)
    gt = pd.DataFrame(gt_recs)
    on = pr[pr.score >= score] if len(pr) else pr
    tp = int(on.tp.sum()) if len(on) else 0
    fp = len(on) - tp
    n_true = len(gt)
    fn = n_true - tp
    rec = tp / n_true if n_true else None
    prec = tp / len(on) if len(on) else None
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    hit_iou = gt[gt.hit].match_iou.astype(float) if n_true else pd.Series(dtype=float)

    def by(col):
        if not n_true:
            return {}
        return {k: round(float(v.hit.mean()), 3) for k, v in gt.groupby(col)}

    who = truth["annotator"].fillna("").astype(str).str.strip() if "annotator" in truth else None
    if who is None:
        unchecked = len(has_box) + len(frames)
    else:
        named = who.ne("")
        unchecked = int((~named[has_box.index]).sum()) + int(
            (~named.groupby(truth.frame).any()).sum()
        )
    second = (
        int(truth["checked_by"].fillna("").astype(str).str.strip().eq("").sum())
        if "checked_by" in truth
        else len(truth)
    )
    return {
        "frames_scored": len(frames),
        "score_threshold": score,
        "true_boxes": n_true,
        "predicted_boxes": len(on),
        "true_positives": tp,
        "misses": fn,
        "false_boxes": fp,
        "recall": None if rec is None else round(rec, 3),
        "precision": None if prec is None else round(prec, 3),
        "f1": None if f1 is None else round(f1, 3),
        "false_boxes_per_frame": round(fp / len(frames), 3) if frames else None,
        "matched_iou_mean": round(float(hit_iou.mean()), 3) if len(hit_iou) else None,
        "matched_iou_median": round(float(hit_iou.median()), 3) if len(hit_iou) else None,
        "matched_iou_min": round(float(hit_iou.min()), 3) if len(hit_iou) else None,
        "matched_below_iou_0.5": int((hit_iou < 0.5).sum()) if len(hit_iou) else 0,
        "ap": None if not n_true else round(average_precision(pr.score, pr.tp, n_true), 3),
        "recall_by_size": by("size"),
        "true_boxes_by_size": gt["size"].value_counts().to_dict() if n_true else {},
        "recall_by_visibility": by("visibility"),
        "boxes_or_frames_without_annotator": unchecked,
        "rows_without_checked_by": second,
        "human_reference": unchecked == 0,
        "miss_list": gt[~gt.hit].to_dict("records")[:300] if n_true else [],
        "false_list": on[~on.tp].to_dict("records")[:300] if len(on) else [],
        "pred_records": pred_recs,
        "truth_records": gt_recs,
    }


def load_pred(
    path, source: str, classes: list[str] | None, min_score: float, nms_iou, contained=None
):
    pred = pd.read_csv(path, encoding="utf-8-sig")
    if "source" in pred:
        kept = pred[pred.source.fillna("").str.startswith(source)]
        if kept.empty and len(pred):
            sources = sorted(set(pred.source.fillna("")))
            print(
                f"no predictions with source {source!r} (sources: {sources}). Motion "
                "candidates are not car detections; use --source motion only to score them as such."
            )
        pred = kept
    if classes:
        if "label" not in pred:
            raise SystemExit("--classes needs a 'label' column in the predictions")
        pred = pred[pred.label.isin(classes)]
    pred = pred[pred.score >= min_score]
    if nms_iou is not None and classes and len(classes) > 1:
        pred = agnostic_nms(pred, nms_iou)
    if contained is not None:
        pred = suppress_contained(pred, contained)
    return pred


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--truth", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--video", required=True, help="score only truth rows of this video")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--score", type=float, default=0.3, help="operating score threshold")
    ap.add_argument("--min-score", type=float, default=0.0, help="drop predictions below this")
    ap.add_argument("--classes", default=None, help="comma-separated labels kept, e.g. car,truck")
    ap.add_argument("--nms-iou", type=float, default=None, help="merge several classes' boxes")
    ap.add_argument(
        "--suppress-contained",
        type=float,
        default=None,
        help="post-processing variant: drop a box with this share of its area inside a "
        "higher-scoring kept box (off by default; report it as a variant)",
    )
    ap.add_argument("--no-centre-rule", action="store_true", help="IoU only, also for small cars")
    ap.add_argument("--source", default="detector", help="prediction source prefix kept")
    ap.add_argument("--out", default=None, help="JSON result; also <out>_preds.csv, _truth.csv")
    args = ap.parse_args()
    runinfo.configure(
        roots=[Path(args.out).absolute().parent] if args.out else None,
        args=args,
        inputs=[args.truth, args.pred],
    )

    truth = pd.read_csv(args.truth, encoding="utf-8-sig")
    if truth.video.nunique() > 1 or args.video not in set(truth.video):
        truth = truth[truth.video == args.video]
        if truth.empty:
            ap.error(f"no truth rows for video {args.video!r}: one video at a time")
    classes = [c.strip() for c in args.classes.split(",")] if args.classes else None
    pred = load_pred(
        args.pred, args.source, classes, args.min_score, args.nms_iou, args.suppress_contained
    )
    if "video" in pred and len(pred) and set(pred.video) != {args.video}:
        ap.error(f"predictions are for {sorted(set(pred.video))}, not {args.video!r}")
    res = {
        "video": args.video,
        "truth": args.truth,
        "pred": args.pred,
        "source": args.source,
        "classes": classes,
        "nms_iou_across_classes": args.nms_iou if classes and len(classes) > 1 else None,
        "suppress_contained": args.suppress_contained,
        "iou": args.iou,
        "centre_rule_for_small_boxes": not args.no_centre_rule,
    } | evaluate(truth, pred, args.iou, args.score, not args.no_centre_rule)
    if not res["human_reference"]:
        n = res["boxes_or_frames_without_annotator"]
        print(
            f"WARNING: {n} truth boxes or frames have no annotator: this is not a checked human "
            "reference."
        )
    if res["rows_without_checked_by"]:
        print(f"NOTE: {res['rows_without_checked_by']} truth rows have an empty checked_by.")
    skip = ("_list", "_records")
    print(
        json.dumps(
            {k: v for k, v in res.items() if not k.endswith(skip)}, indent=1, ensure_ascii=False
        )
    )
    if args.out:
        out = Path(args.out)
        pd.DataFrame(res["pred_records"]).to_csv(
            out.with_name(out.stem + "_preds.csv"), index=False
        )
        pd.DataFrame(res["truth_records"]).to_csv(
            out.with_name(out.stem + "_truth.csv"), index=False
        )
        body = {k: v for k, v in res.items() if not k.endswith("_records")}
        out.write_text(
            json.dumps(body, indent=1, default=str, ensure_ascii=False), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
