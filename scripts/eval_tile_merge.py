"""Score other tile merges of ONE detector run on ONE video, from its raw boxes (no model rerun).

    python scripts/eval_tile_merge.py --run-dir DIR
        --truth 人工标注/赛车标注/<shot>/annotations/car_boxes_draft.csv
        [--merges nms,contained,border,size,border+contained,size+contained]
        [--contained-frac 0.8] [--border-margin 4] [--large-frac 0.25]

DIR is a scripts/detect_frames.py --save-raw output (raw_boxes.csv: every box of every tile and of
the whole frame before the merge; run.json). Each frame's raw boxes are merged again with
aerialrace.detection.merge_tile_boxes, as ``tiled_detect`` would with ``tile_merge`` set, and
written to DIR/merge_<name>/detections.csv (the columns of detect_frames.py). The run's own merge
(run.json ``tile_merge``: "nms" for runs made before 2026-10-17, "contained" by default since)
must reproduce DIR/detections.csv exactly, or nothing is scored; "nms" is always scored too, as
the reference for hits lost / gained. The merge parameters default to the run's own.

Each merge is scored with scripts/eval_detections.py at fixed settings, not tuned here:

  car        class "car", score >= 0.3, IoU >= 0.5 (centre rule for cars < 32 px)  [main]
  car_iou03  as car, IoU >= 0.3
  car@0.1 / car@0.5  as car, scores 0.1 / 0.5

and false boxes of the main setting are sorted with scripts/review_detections.py's rules
(duplicate / merged / loose_box / background; no "static", which needs registration). Per truth
box, hits of the main setting lost and gained against "nms" are counted, by size.

``cut_orphans`` (no truth needed) counts, at score >= 0.3, the car boxes from a tile that touch an
inner tile edge (what "border" drops) and that no other car box >= 0.3 overlaps: neither the
whole frame nor a tile in which the box is not cut. Groups of overlapping orphans count once.
Such a car is seen only cut, so "border" removes it entirely.

Writes DIR/merge_<name>/eval_<setting>.json (+ _preds.csv, _truth.csv) and DIR/tile_merge.csv
(one row per merge and setting; with --no-files only the table). One video per call: nothing is
pooled.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

from aerialrace import runinfo
from aerialrace.config import PROJECT_ROOT, resolve
from aerialrace.detection import (
    COCO80,
    Detection,
    DetectorSpec,
    TileBox,
    merge_steps,
    merge_tile_boxes,
    touches_inner_edge,
)

MERGES = "nms,contained,border,size,border+contained,size+contained"
SETTINGS = {  # name: (iou, score)
    "car": (0.5, 0.3),
    "car_iou03": (0.3, 0.3),
    "car@0.1": (0.5, 0.1),
    "car@0.5": (0.5, 0.5),
}
COLS = ["video", "frame", "x", "y", "w", "h", "score", "label", "source", "labelled"]
KEYS = [
    "true_boxes", "predicted_boxes", "true_positives", "misses", "false_boxes", "precision",
    "recall", "f1", "ap", "matched_iou_mean", "matched_iou_median", "false_boxes_per_frame",
]  # fmt: skip


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def remerge(raw: pd.DataFrame, spec: DetectorSpec, size, video, labelled) -> pd.DataFrame:
    """detections.csv rows of ``raw`` merged under ``spec``, rounded as detect_frames.py does."""
    rows = []
    for f, g in raw.groupby("frame", sort=True):
        found = [
            TileBox(
                Detection((r.x, r.y, r.w, r.h), float(r.score), r.label, r.source),
                None if r["pass"] == "full" else (r.tile_x, r.tile_y, r.tile_w, r.tile_h),
            )
            for _, r in g.iterrows()
        ]
        for d in merge_tile_boxes(found, spec, size):
            x, y, w, h = d.box
            rows.append(
                {
                    "video": video,
                    "frame": int(f),
                    "x": round(x, 1),
                    "y": round(y, 1),
                    "w": round(w, 1),
                    "h": round(h, 1),
                    "score": round(d.score, 4),
                    "label": d.label,
                    "source": d.source,
                    "labelled": int(f) in labelled,
                }
            )
    return pd.DataFrame(rows, columns=COLS)


def cut_orphans(raw: pd.DataFrame, size, margin: float, score: float = 0.3) -> int:
    """Cars seen only in tiles that cut them (see the module docstring), over all frames."""
    n = 0
    cars = raw[(raw.label == "car") & (raw.score >= score)]
    for _, g in cars.groupby("frame"):
        boxes = [(r.x, r.y, r.w, r.h) for _, r in g.iterrows()]
        cut = [
            r["pass"] == "tile"
            and touches_inner_edge(b, (r.tile_x, r.tile_y, r.tile_w, r.tile_h), size, margin)
            for b, (_, r) in zip(boxes, g.iterrows(), strict=True)
        ]
        orphans = [
            b
            for b, c in zip(boxes, cut, strict=True)
            if c and not any(not c2 and _overlap(b, b2) for b2, c2 in zip(boxes, cut, strict=True))
        ]
        groups: list[list] = []
        for b in orphans:
            hit = [k for k, grp in enumerate(groups) if any(_overlap(b, o) for o in grp)]
            merged = [b] + [o for k in hit for o in groups[k]]
            groups = [grp for k, grp in enumerate(groups) if k not in hit] + [merged]
        n += len(groups)
    return n


def _overlap(a, b) -> bool:
    return min(a[0] + a[2], b[0] + b[2]) > max(a[0], b[0]) and min(a[1] + a[3], b[1] + b[3]) > max(
        a[1], b[1]
    )


def false_causes(res: dict, R) -> dict:
    """False boxes of one scoring, sorted with review_detections.py's rules."""
    gts = pd.DataFrame(res["truth_records"])
    pr = pd.DataFrame(res["pred_records"])
    fps = pr[(pr.score >= res["score_threshold"]) & ~pr.tp.astype(bool)] if len(pr) else pr
    counts: dict[str, int] = {}
    for _, p in fps.iterrows():
        g = gts[gts.frame == p.frame]
        cars = [R.box(r) for _, r in g.iterrows()]
        matched = [R.box(r) for _, r in g[g.hit].iterrows()]
        unmatched = [R.box(r) for _, r in g[~g.hit].iterrows()]
        c = R.false_cause(p, cars, matched, unmatched)
        counts[c] = counts.get(c, 0) + 1
    return counts


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--truth", required=True)
    ap.add_argument("--run-dir", required=True, help="detect_frames.py --save-raw output")
    ap.add_argument("--merges", default=MERGES)
    ap.add_argument("--contained-frac", type=float, default=None, help="default: the run's")
    ap.add_argument("--border-margin", type=float, default=None, help="default: the run's")
    ap.add_argument("--large-frac", type=float, default=None, help="default: the run's")
    ap.add_argument("--tag", default="", help="suffix of the merge folders and table")
    ap.add_argument(
        "--no-files",
        action="store_true",
        help="write only the table (e.g. for a parameter sensitivity check), no merge folders",
    )
    args = ap.parse_args()
    scratch = tempfile.TemporaryDirectory() if args.no_files else None

    E, R = _script("eval_detections"), _script("review_detections")
    run = resolve(args.run_dir)
    runinfo.configure(roots=[run], args=args)
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    inf = meta["inference"]
    if "NMS at IoU 0.5 " not in inf["merge"]:
        ap.error(f"{run} was not merged with NMS at IoU 0.5: {inf['merge']}")
    own_merge = inf.get("tile_merge", "nms")
    for key, default in (("contained_frac", 0.8), ("border_margin", 4.0), ("large_frac", 0.25)):
        if getattr(args, key) is None:
            setattr(args, key, inf.get(key, default))
    video, size = meta["video"], tuple(meta["frame_size"])
    labelled = set(meta["labelled_frames"])
    raw = pd.read_csv(run / "raw_boxes.csv", encoding="utf-8")
    own = pd.read_csv(run / "detections.csv", encoding="utf-8")
    truth = pd.read_csv(args.truth, encoding="utf-8-sig")
    truth = truth[truth.video == video]
    if truth.empty:
        ap.error(f"no truth rows for {video!r}")

    rows, hits = [], {}
    orphans = cut_orphans(raw, size, args.border_margin)
    merges = [m.strip() for m in args.merges.split(",") if m.strip()]
    if merges[0] != "nms":
        merges = ["nms", *[m for m in merges if m != "nms"]]
    if not any(merge_steps(m) == merge_steps(own_merge) for m in merges):
        merges.append(own_merge)
    for merge in merges:
        spec = DetectorSpec(
            weights=meta["model"]["weights"],
            classes=tuple(COCO80),
            score_threshold=inf["score_floor"],
            nms_iou=0.5,
            tile=inf["tile"],
            tile_overlap=inf["tile_overlap"],
            full_frame=inf["full_frame"],
            class_aware_nms=True,
            tile_merge=merge,
            contained_frac=args.contained_frac,
            border_margin=args.border_margin,
            large_frac=args.large_frac,
        )
        out = Path(scratch.name if scratch else run) / f"merge_{merge}{args.tag}"
        out.mkdir(exist_ok=True)
        remerge(raw, spec, size, video, labelled).to_csv(out / "detections.csv", index=False)
        if merge_steps(merge) == merge_steps(own_merge):
            again = pd.read_csv(out / "detections.csv", encoding="utf-8")
            if not again[COLS[1:9]].equals(own[COLS[1:9]]):
                print(f"NO MATCH: the {merge} re-merge does not reproduce {run / 'detections.csv'}")
                return 1
        pred = E.load_pred(out / "detections.csv", "detector", ["car"], 0.0, None)
        for name, (thr_iou, score) in SETTINGS.items():
            res = {
                "video": video,
                "truth": args.truth,
                "pred": str(out / "detections.csv"),
                "classes": ["car"],
                "tile_merge": merge,
                "iou": thr_iou,
                "centre_rule_for_small_boxes": True,
            } | E.evaluate(truth, pred, thr_iou, score, True)
            stem = out / f"eval_{name.replace('@', '_s')}"
            pd.DataFrame(res["pred_records"]).to_csv(f"{stem}_preds.csv", index=False)
            pd.DataFrame(res["truth_records"]).to_csv(f"{stem}_truth.csv", index=False)
            body = {k: v for k, v in res.items() if not k.endswith("_records")}
            Path(f"{stem}.json").write_text(
                json.dumps(body, indent=1, default=str, ensure_ascii=False), encoding="utf-8"
            )
            row = {"merge": merge, "setting": name, "score_threshold": score, "iou": thr_iou}
            row |= {
                "contained_frac": args.contained_frac,
                "border_margin": args.border_margin,
                "large_frac": args.large_frac,
            }
            row |= {k: res[k] for k in KEYS}
            for b in ("small", "medium", "large"):
                row[f"true_{b}"] = res["true_boxes_by_size"].get(b, 0)
                row[f"recall_{b}"] = res["recall_by_size"].get(b)
            if name == "car":
                gt = pd.DataFrame(res["truth_records"]).set_index("truth_row")
                hits[merge] = gt
                base = hits["nms"]
                lost = base.hit & ~gt.hit
                gained = ~base.hit & gt.hit
                row["hits_lost_vs_nms"] = int(lost.sum())
                row["hits_gained_vs_nms"] = int(gained.sum())
                row["small_hits_lost_vs_nms"] = int((lost & (gt["size"] == "small")).sum())
                for c, n in sorted(false_causes(res, R).items()):
                    row[f"fp_cause_{c}"] = n
            rows.append(row)
    df = pd.DataFrame(rows)
    df["cut_orphans"] = orphans
    df.insert(0, "model", meta["model"]["name"])
    df.insert(0, "video", video)
    df.to_csv(run / f"tile_merge{args.tag}.csv", index=False)
    main_rows = df[df.setting == "car"]
    show = ["merge", "precision", "recall", "f1", "ap", "false_boxes", "misses", "hits_lost_vs_nms"]
    print(f"{video} / {meta['model']['name']} (car, 0.3, IoU 0.5):")
    print(main_rows[show].to_string(index=False))
    print(f"cars seen only in tiles that cut them (score >= 0.3): {orphans}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
