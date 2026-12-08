"""Explain a detector's misses and false boxes on ONE video, and draw them for a person to check.

    python scripts/review_detections.py
        --truth 人工标注/赛车标注/<shot>/annotations/car_boxes_draft.csv
        --dets DIR/detections.csv --eval DIR/eval_car.json
        --frames-dir 人工标注/赛车标注/<shot>/frames
        --out-dir DIR/review_car [--h-ref outputs/reinit_eval/reference/<shot>_front_end_v2.npz]

Inputs come from scripts/detect_frames.py (every class, low score floor) and
scripts/eval_detections.py --out (the matching at the operating threshold). Each miss gets the
first cause that applies, in this order:

  below_threshold  a box of the scored classes matches the car, but scores under the threshold
  other_class      a box of another class (e.g. "truck", "kite") matches it above the threshold
  merged           a scored box above the threshold covers this car's centre and another car's
  loose_box        a scored box above the threshold overlaps it (IoU >= 0.1) but too little
  tiny             no box, and the car's shorter side is under 16 px
  occluded         no box, and the truth marks the car partial / glimpse
  not_detected     nothing at all

Each false box gets: duplicate (it overlaps a car already matched by another box), merged (it
covers two or more cars' centres), loose_box (it overlaps an unmatched car with IoU >= 0.1),
static (with --h-ref: it recurs at the same place of the reference frame on >= 3 scored frames,
so most likely a parked vehicle or a fixed object), or background.

These are rules for sorting, not ground truth about why the model failed: the drawings exist so
that a person can check them. People are blurred in the drawings wherever the detector itself
found a "person" (score >= 0.3) away from the labelled cars (a "person" box on a car is a misread
car); that is best effort, and the images stay local (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from aerialrace import runinfo

TINY = 16
COLOURS = {  # BGR
    "hit": (255, 255, 255),
    "miss": (255, 0, 255),
    "tp": (0, 220, 0),
    "fp": (0, 0, 255),
}


def iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def centre(b):
    return b[0] + b[2] / 2, b[1] + b[3] / 2


def inside(pt, b) -> bool:
    return b[0] <= pt[0] <= b[0] + b[2] and b[1] <= pt[1] <= b[1] + b[3]


def box(r) -> tuple[float, float, float, float]:
    return float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"])


def miss_cause(t, scored, others, thr_iou, centre_rule, cars) -> tuple[str, str]:
    """``scored``: boxes of the scored classes above the threshold, ``others``: other classes."""
    tb = box(t)
    if t["match_score"] == t["match_score"] and t["match_score"] is not None:
        return "below_threshold", f"best {t['match_score']:.2f}"
    for _, d in others.iterrows():
        db = box(d)
        small = min(tb[2], tb[3]) < 32
        if iou(tb, db) >= thr_iou or (centre_rule and small and inside(centre(db), tb)):
            return "other_class", f"{d['label']} {d['score']:.2f}"
    for _, d in scored.iterrows():
        db = box(d)
        if inside(centre(tb), db) and sum(inside(centre(c), db) for c in cars) >= 2:
            return "merged", f"box {db[2]:.0f}x{db[3]:.0f}"
    best = max((iou(tb, box(d)) for _, d in scored.iterrows()), default=0.0)
    if best >= 0.1:
        return "loose_box", f"IoU {best:.2f}"
    if min(tb[2], tb[3]) < TINY:
        return "tiny", f"{tb[2]:.0f}x{tb[3]:.0f}"
    if str(t.get("visibility", "full")) not in ("full", "?", "nan"):
        return "occluded", str(t.get("visibility"))
    return "not_detected", f"{tb[2]:.0f}x{tb[3]:.0f}"


def false_cause(p, cars, matched, unmatched) -> str:
    pb = box(p)
    if sum(inside(centre(c), pb) for c in cars) >= 2:
        return "merged"
    if any(iou(pb, c) >= 0.1 or inside(centre(pb), c) for c in matched):
        return "duplicate"
    if any(iou(pb, c) >= 0.1 for c in unmatched):
        return "loose_box"
    return "background"


def to_ref(H, pts):
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ np.asarray(H, float).T
    return p[:, :2] / p[:, 2:3]


def mark_static(fp: pd.DataFrame, Hs, radius: float) -> pd.Series:
    """True where a false box's centre, carried into the reference frame, recurs within
    ``radius`` px on >= 3 scored frames (including its own)."""
    if fp.empty:
        return pd.Series(dtype=bool)
    c = np.c_[fp.x + fp.w / 2, fp.y + fp.h / 2]
    ref = np.vstack([to_ref(Hs[int(f)], [pt])[0] for f, pt in zip(fp.frame, c, strict=True)])
    frames = fp.frame.to_numpy()
    out = []
    for i in range(len(fp)):
        d = np.hypot(*(ref - ref[i]).T)
        out.append(len(set(frames[d <= radius])) >= 3)
    return pd.Series(out, index=fp.index)


def blur_people(img, people, scale):
    for b in people:
        x, y, w, h = (int(round(v * scale)) for v in b)
        x0, y0, x1, y1 = (
            max(0, x - 2),
            max(0, y - 2),
            min(img.shape[1], x + w + 2),
            min(img.shape[0], y + h + 2),
        )
        if x1 > x0 and y1 > y0:
            img[y0:y1, x0:x1] = cv2.GaussianBlur(img[y0:y1, x0:x1], (0, 0), 6)


def draw_box(img, b, scale, colour, text=None, thick=2):
    x, y, w, h = (int(round(v * scale)) for v in b)
    cv2.rectangle(img, (x, y), (x + w, y + h), colour, thick)
    if text:
        cv2.putText(img, text, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(img, text, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)


def legend(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def crop_sheet(items, images, path, title, size=160, cols=8):
    if not items:
        return
    tiles = []
    for it in items:
        img = images[it["frame"]]
        x, y, w, h = it["box"]
        s = max(w, h) * 2.5 + 40
        cx, cy = x + w / 2, y + h / 2
        x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
        x1, y1 = int(min(img.shape[1], cx + s / 2)), int(min(img.shape[0], cy + s / 2))
        c = img[y0:y1, x0:x1].copy()
        cv2.rectangle(
            c, (int(x - x0), int(y - y0)), (int(x - x0 + w), int(y - y0 + h)), it["colour"], 2
        )
        c = cv2.resize(c, (size, size))
        cv2.rectangle(c, (0, size - 18), (size, size), (0, 0, 0), -1)
        cv2.putText(
            c, it["text"][:26], (3, size - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1
        )
        tiles.append(c)
    while len(tiles) % cols:
        tiles.append(np.zeros((size, size, 3), np.uint8))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    sheet = np.vstack(rows)
    head = np.zeros((28, sheet.shape[1], 3), np.uint8)
    cv2.putText(head, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.imwrite(str(path), np.vstack([head, sheet]), [cv2.IMWRITE_JPEG_QUALITY, 88])


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--truth", required=True)
    ap.add_argument("--dets", required=True, help="detect_frames.py output (every class)")
    ap.add_argument("--eval", required=True, help="eval_detections.py --out JSON")
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--h-ref", default=None, help="npz with H_C2 (frame t -> reference frame)")
    ap.add_argument("--static-radius", type=float, default=15.0)
    ap.add_argument("--width", type=int, default=1920, help="drawing width")
    args = ap.parse_args()
    runinfo.configure(
        roots=[Path(args.out_dir).absolute()], args=args, inputs=[args.truth, args.eval]
    )

    res = json.loads(Path(args.eval).read_text(encoding="utf-8"))
    stem = Path(args.eval)
    preds = pd.read_csv(stem.with_name(stem.stem + "_preds.csv"))
    gts = pd.read_csv(stem.with_name(stem.stem + "_truth.csv"))
    dets = pd.read_csv(args.dets)
    classes = res["classes"] or sorted(set(dets.label))
    thr, thr_iou, centre_rule = (
        res["score_threshold"],
        res["iou"],
        res["centre_rule_for_small_boxes"],
    )
    out = Path(args.out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)

    on = preds[preds.score >= thr].copy()
    gts["cause"], gts["detail"] = "", ""
    on["cause"] = ""
    # every scored frame: frames with truth boxes and confirmed-empty frames that have boxes
    frames = sorted(set(gts.frame.unique()) | set(on.frame.unique()))
    for f in frames:
        g = gts[gts.frame == f]
        cars = [box(r) for _, r in g.iterrows()]
        fd = dets[(dets.frame == f) & (dets.score >= thr)]
        others = fd[~fd.label.isin(classes)]
        scored = on[on.frame == f]
        for i, t in g[~g.hit].iterrows():
            gts.loc[i, ["cause", "detail"]] = miss_cause(
                t, scored, others, thr_iou, centre_rule, cars
            )
        matched = [box(r) for _, r in g[g.hit].iterrows()]
        unmatched = [box(r) for _, r in g[~g.hit].iterrows()]
        for i, p in scored[~scored.tp.astype(bool)].iterrows():
            on.loc[i, "cause"] = false_cause(p, cars, matched, unmatched)
    fp = on[~on.tp.astype(bool)]
    if args.h_ref and len(fp):
        Hs = np.load(args.h_ref)["H_C2"]
        bg = fp[fp.cause == "background"]
        static = mark_static(bg, Hs, args.static_radius)
        on.loc[static[static].index, "cause"] = "static"
        fp = on[~on.tp.astype(bool)]

    images, people = {}, {}
    for f in frames:
        img = cv2.imread(str(Path(args.frames_dir) / f"{int(f):06d}.jpg"))
        if img is None:
            print(f"missing frame image {f}")
            return 1
        ppl = dets[(dets.frame == f) & (dets.label == "person") & (dets.score >= 0.3)]
        cars_f = [box(r) for _, r in gts[gts.frame == f].iterrows()]
        people[f] = [  # a "person" box on a labelled car is a misread car, not a person
            b
            for b in (box(r) for _, r in ppl.iterrows())
            if not any(iou(b, c) > 0.1 or inside(centre(b), c) for c in cars_f)
        ]
        blur_people(img, people[f], 1.0)
        images[int(f)] = img
        s = min(1.0, args.width / img.shape[1])
        vis = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        for _, t in gts[gts.frame == f].iterrows():
            if t.hit:
                draw_box(vis, box(t), s, COLOURS["hit"], None, 1)
            else:
                draw_box(vis, box(t), s, COLOURS["miss"], f"MISS {t.cause}", 2)
        for _, p in on[on.frame == f].iterrows():
            if p.tp:
                draw_box(vis, box(p), s, COLOURS["tp"], f"{p.score:.2f}", 1)
            else:
                draw_box(vis, box(p), s, COLOURS["fp"], f"FP {p.label} {p.score:.2f} {p.cause}", 1)
        n_t = int((gts.frame == f).sum())
        n_h = int(gts[(gts.frame == f)].hit.sum())
        n_f = int(((on.frame == f) & ~on.tp.astype(bool)).sum())
        legend(
            vis,
            f"frame {int(f)}  truth {n_t}: hit {n_h} (white) / MISS {n_t - n_h} (magenta)   "
            f"boxes >= {thr}: TP green, FP red ({n_f})   classes {','.join(classes)}",
        )
        cv2.imwrite(str(out / "frames" / f"{int(f):06d}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])

    misses = gts[~gts.hit].sort_values(["frame", "y"])
    crop_sheet(
        [
            {
                "frame": int(r.frame),
                "box": box(r),
                "colour": COLOURS["miss"],
                "text": f"{int(r.frame)} {r.cause}",
            }
            for _, r in misses.head(96).iterrows()
        ],
        images,
        out / "miss_crops.jpg",
        f"misses (first 96 of {len(misses)}), magenta = person's box",
    )
    crop_sheet(
        [
            {
                "frame": int(r.frame),
                "box": box(r),
                "colour": COLOURS["fp"],
                "text": f"{int(r.frame)} {r.cause} {r.score:.2f}",
            }
            for _, r in fp.sort_values("score", ascending=False).head(96).iterrows()
        ],
        images,
        out / "false_crops.jpg",
        f"false boxes (top 96 of {len(fp)} by score), red = detector box",
    )
    side = np.minimum(gts.w, gts.h)
    bins = pd.cut(
        side,
        [0, 16, 24, 32, 48, 64, 1e9],
        right=False,
        labels=["<16", "16-24", "24-32", "32-48", "48-64", ">=64"],
    )
    by_px = gts.groupby(bins, observed=False).hit.agg(["size", "mean"]).round(3)
    src = pd.read_csv(args.truth, encoding="utf-8-sig")
    by_src = {}
    if "annotation_source" in src:
        gts["annotation_source"] = gts.truth_row.map(src["annotation_source"])
        by_src = {
            str(k): {"n": int(len(v)), "recall": round(float(v.hit.mean()), 3)}
            for k, v in gts.groupby("annotation_source")
        }
    summary = {
        "recall_by_annotation_source": by_src,
        "miss_causes": gts[~gts.hit].cause.value_counts().to_dict(),
        "false_causes": fp.cause.value_counts().to_dict(),
        "recall_by_short_side_px": {
            str(k): {"n": int(v["size"]), "recall": None if v["size"] == 0 else float(v["mean"])}
            for k, v in by_px.iterrows()
        },
        "frames_most_misses": gts[~gts.hit].frame.value_counts().head(8).to_dict(),
        "frames_most_false": fp.frame.value_counts().head(8).to_dict(),
        "people_blurred": int(sum(len(v) for v in people.values())),
    }
    gts.to_csv(out / "truth_with_causes.csv", index=False)
    on.to_csv(out / "boxes_with_causes.csv", index=False)
    (out / "causes.json").write_text(
        json.dumps(summary, indent=1, default=str, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=1, default=str, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
