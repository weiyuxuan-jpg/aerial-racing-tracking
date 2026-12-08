"""Score predicted region maps against REVIEWED masks, one video at a time.

    python scripts/eval_regions.py --pred-dir OUT --video KEY --out-dir EVAL
        [--root 人工标注/区域标注] [--truth-boxes truth.csv --video-name NAME]
        [--allow-drafts]

OUT is a scripts/segment_regions.py output (labels/<frame>.png). Only frames whose mask is
reviewed (and unchanged since) count; without any, the run stops with exit 3 ("BLOCKED").
--allow-drafts scores unreviewed masks to check the plumbing only: every output then says
"NOT REVIEWED: not a result".

Pixels whose reviewed label is UNLABELLED or "uncertain" are ignored. Per learnable class: IoU,
Dice, pixel counts and how many were predicted "uncertain" or left undecided (abstained),
pooled over the video's frames (videos are never pooled together). Also:

  * runoff check: share of reviewed runoff_grass pixels predicted parking_paddock or
    fixed_scene (crash-relevant ground mistaken for ordinary background);
  * box check (--truth-boxes): each truth car box's bottom-centre region in the reviewed mask
    and in the prediction; a car standing on track / run-off / pit predicted as
    parking_paddock is listed;
  * comparisons/<frame>.jpg: frame | reviewed mask | prediction | errors (red; grey = ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from aerialrace import regions as R
from aerialrace import runinfo
from aerialrace.region_store import VideoDir, reviewed_frames


def comparison(img, gt, pred, title) -> np.ndarray:
    err = np.zeros_like(img)
    ign = (gt == R.UNLABELLED) | (gt == R.UNCERTAIN)
    err[ign] = (70, 70, 70)
    err[~ign & (gt != pred)] = (0, 0, 255)
    err[~ign & (gt == pred)] = (0, 160, 0)
    tiles = [img, R.overlay(img, gt), R.overlay(img, pred), err]
    s = 960 / img.shape[1]
    tiles = [cv2.resize(t, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for t in tiles]
    names = ["frame", "reviewed mask", "prediction", "errors (red) / ignored (grey)"]
    for t, n in zip(tiles, names, strict=True):
        cv2.putText(t, n, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    head = np.zeros((36, grid.shape[1], 3), np.uint8)
    cv2.putText(head, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return np.vstack([head, grid, R.legend(grid.shape[1])])


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--video", required=True, help="video key in the annotation work directory")
    ap.add_argument("--root", default="人工标注/区域标注")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--truth-boxes", default=None)
    ap.add_argument("--video-name", default=None)
    ap.add_argument("--allow-drafts", action="store_true")
    args = ap.parse_args()
    runinfo.configure(roots=[Path(args.out_dir).absolute()], args=args)

    vd = VideoDir(args.root, args.video)
    usable, refused = reviewed_frames(args.root, [args.video])
    frames = [u["frame"] for u in usable]
    draft_mode = False
    if not frames:
        if not args.allow_drafts:
            print(f"BLOCKED: no reviewed masks for {args.video} "
                  f"({len(refused)} frames not reviewed). "
                  "Formal region metrics need masks approved by a person.")  # fmt: skip
            return 3
        frames, draft_mode = vd.frames(), True
    pdir = Path(args.pred_dir) / "labels"
    out = Path(args.out_dir)
    (out / "comparisons").mkdir(parents=True, exist_ok=True)
    tag = "NOT REVIEWED: not a result (plumbing check)" if draft_mode else "reviewed masks"
    cm = np.zeros((len(R.CLASSES), len(R.CLASSES)), np.int64)
    gts, preds, scored = {}, {}, []
    for f in frames:
        p = pdir / f"{f:06d}.png"
        if not p.exists():
            continue
        gt = R.rasterise(vd.record(f))
        pred = R.load_mask(p)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        cm += R.confusion(gt, pred)
        gts[f], preds[f] = gt, pred
        scored.append(f)
        img = cv2.imread(str(vd.frame_path(f)))
        cv2.imwrite(str(out / "comparisons" / f"{f:06d}.jpg"),
                    comparison(img, gt, pred, f"{args.video} frame {f}: {tag}"),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])  # fmt: skip
    if not scored:
        print("no predicted label map for any scorable frame")
        return 2
    scores = R.per_class_scores(cm)
    run = cm[R.BY_NAME["runoff_grass"].id]
    bad = run[R.BY_NAME["parking_paddock"].id] + run[R.BY_NAME["fixed_scene"].id]
    res = {"video": args.video, "status": tag, "frames_scored": scored,
           "frames_not_reviewed": len(refused), "per_class": scores,
           "confusion_rows_gt_cols_pred": {"classes": [c.name for c in R.CLASSES],
                                           "counts": cm.tolist()},
           "runoff_predicted_as_parking_or_fixed_scene": {
               "pixels": int(bad), "of_runoff_pixels": int(run.sum()),
               "share": round(float(bad / run.sum()), 4) if run.sum() else None}}  # fmt: skip
    if args.truth_boxes:
        t = pd.read_csv(args.truth_boxes, encoding="utf-8-sig").dropna(subset=["x", "y", "w", "h"])
        if args.video_name and "video" in t:
            t = t[t.video == args.video_name]
        rows = []
        for _, r in t[t.frame.isin(scored)].iterrows():
            pt = R.box_point(r.x, r.y, r.w, r.h)
            g = R.region_at(gts[int(r.frame)], None, pt)[0]
            p = R.region_at(preds[int(r.frame)], None, pt)[0]
            rows.append({"frame": int(r.frame), "x": r.x, "y": r.y, "w": r.w, "h": r.h,
                         "point_x": round(pt[0], 1), "point_y": round(pt[1], 1),
                         "gt_region": R.NAMES[g], "pred_region": R.NAMES[p],
                         "race_car_predicted_parking":
                             R.NAMES[g] in ("track", "runoff_grass", "pit")
                         and R.NAMES[p] == "parking_paddock"})  # fmt: skip
        bc = pd.DataFrame(rows)
        bc.to_csv(out / "box_checks.csv", index=False)
        n_bad = int(bc.race_car_predicted_parking.sum()) if len(bc) else 0
        counts = bc.gt_region.value_counts().to_dict() if len(bc) else {}
        res["box_check"] = {
            "truth_boxes": len(bc),
            "race_car_predicted_parking": n_bad,
            "gt_region_counts": counts,
        }
    pd.DataFrame([{"class": k, **v} for k, v in scores.items()]).to_csv(
        out / "per_class.csv", index=False
    )
    (out / "eval.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "confusion_rows_gt_cols_pred"}, indent=1,
                     ensure_ascii=False))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
