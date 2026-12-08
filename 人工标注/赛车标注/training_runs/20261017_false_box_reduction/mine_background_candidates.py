"""Variant 2, first step only: a CANDIDATE list of background crops for a person to confirm.
Nothing here is used for training. Run from the project root after run_evals.sh:

    .venv/bin/python \
        人工标注/training_runs/20261017_false_box_reduction/mine_background_candidates.py

Why a list and not training: the reviewed tables box race cars only. By the annotation rules,
vehicles in pits, garages, paddocks, car parks and service roads are deliberately left unboxed
(hua2: cars parked in the pit garages; hua3: car parks, paddock, pickups, golf carts, trucks;
overtaking: white road cars; shot01: paddock and road cars), and their positions were never
recorded. So "no reviewed box" does not show that a crop is free of cars, nor that it holds no
race car (a race car parked in a garage is unboxed). Only a person looking at the crop can.

Where the candidates come from (hard negatives, with no leak into any held-out video): the
false boxes of the inner models of select_thresholds.py on their inner validation video. An inner
model never trained on the outer fold's held-out video, so a crop it found may be used, once
confirmed, only in that outer fold (column usable_in_folds). Kept: car boxes with score >= 0.3
(default nms merge) that touch no reviewed box (no overlap at all). Each becomes a 640 x 640
window (the tile size) that contains the false box with a 16 px margin and overlaps no reviewed
box grown by 8 px; among such windows the one centred nearest the false box is used. Windows of
one frame that overlap (IoU >= 0.5) are merged into one candidate.

Writes background_candidates.csv (all), background_shortlist.csv (per video the 24 found by
the most models, then by score; column user_confirmed_car_free left empty for the person), and
candidate_sheets/<video>.jpg (the shortlist, the false box drawn in red; images stay local).
Sampled frames without a reviewed box are listed separately (empty_frame_candidates.csv).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

OUT = Path("人工标注/training_runs/20261017_false_box_reduction")
MV = Path("人工标注/training_runs/20261017_multiview_s")
WIN, MARGIN, GROW, SCORE, SHORT = 640, 16, 8, 0.3, 24


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S = _load("select_thresholds", OUT / "select_thresholds.py")


def overlaps(a, b) -> bool:
    return min(a[0] + a[2], b[0] + b[2]) > max(a[0], b[0]) and min(a[1] + a[3], b[1] + b[3]) > max(
        a[1], b[1]
    )


def window_for(fb, cars, size) -> tuple[int, int] | None:
    """Top-left of the box-free WIN x WIN window holding ``fb`` nearest to centred on it."""
    W, H = size
    x, y, w, h = fb
    if w + 2 * MARGIN > WIN or h + 2 * MARGIN > WIN:
        return None
    grown = [(cx - GROW, cy - GROW, cw + 2 * GROW, ch + 2 * GROW) for cx, cy, cw, ch in cars]
    xs = np.arange(max(0, x + w + MARGIN - WIN), min(W - WIN, x - MARGIN) + 1, 16)
    ys = np.arange(max(0, y + h + MARGIN - WIN), min(H - WIN, y - MARGIN) + 1, 16)
    best, cx, cy = None, x + w / 2, y + h / 2
    for x0 in xs:
        for y0 in ys:
            win = (x0, y0, WIN, WIN)
            if any(overlaps(win, g) for g in grown):
                continue
            d = (x0 + WIN / 2 - cx) ** 2 + (y0 + WIN / 2 - cy) ** 2
            if best is None or d < best[0]:
                best = (d, int(x0), int(y0))
    return None if best is None else best[1:]


def iou(a, b) -> float:
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def main() -> int:
    manifest = json.loads((MV / "data_manifest.json").read_text(encoding="utf-8"))
    sizes = {v["name"]: tuple(v["frame_size"]) for v in manifest["videos"]}
    hits, skipped = [], {}
    for fold, inner in S.inner_plan().items():
        for model, video in inner:
            run = S.inner_dir(model, video)
            truth = pd.read_csv(S.TRUTH[video], encoding="utf-8-sig").dropna(subset=["x"])
            det = pd.read_csv(run / "merge_nms" / "detections.csv")
            det = det[(det.label == "car") & (det.score >= SCORE) & det.labelled.astype(bool)]
            for f, g in det.groupby("frame"):
                cars = [tuple(r) for r in truth[truth.frame == f][["x", "y", "w", "h"]].to_numpy()]
                for r in g.itertuples():
                    fb = (r.x, r.y, r.w, r.h)
                    if any(overlaps(fb, c) for c in cars):
                        continue  # touches a race car: a duplicate or loose box, not background
                    w0 = window_for(fb, cars, sizes[video])
                    if w0 is None:
                        skipped[video] = skipped.get(video, 0) + 1
                        continue
                    hits.append({"video": video, "frame": int(f), "wx": w0[0], "wy": w0[1],
                                 "fx": r.x, "fy": r.y, "fw": r.w, "fh": r.h, "score": r.score,
                                 "model": model, "fold": fold})  # fmt: skip
    hits = pd.DataFrame(hits).sort_values("score", ascending=False, kind="stable")
    cands = []
    for (video, f), g in hits.groupby(["video", "frame"], sort=True):
        groups: list[dict] = []
        for r in g.itertuples():
            win = (r.wx, r.wy, WIN, WIN)
            grp = next((q for q in groups if iou(q["win"], win) >= 0.5), None)
            if grp is None:
                grp = {"win": win, "rows": []}
                groups.append(grp)
            grp["rows"].append(r)
        for q in groups:
            rows = q["rows"]
            top = rows[0]
            cands.append(
                {
                    "video": video,
                    "frame": int(f),
                    "crop_x": q["win"][0],
                    "crop_y": q["win"][1],
                    "crop_side": WIN,
                    "n_models": len({r.model for r in rows}),
                    "max_score": round(max(r.score for r in rows), 3),
                    "false_box_xywh": f"{top.fx:.0f},{top.fy:.0f},{top.fw:.0f},{top.fh:.0f}",
                    "found_by": ",".join(sorted({r.model for r in rows})),
                    "usable_in_folds": ",".join(sorted({r.fold for r in rows})),
                    "user_confirmed_car_free": "",
                }
            )
    cands = pd.DataFrame(cands).sort_values(
        ["video", "n_models", "max_score"], ascending=[True, False, False], kind="stable"
    )
    rank = cands.groupby("video").cumcount()
    ids = [f"{v}_{k:04d}" for v, k in zip(cands.video, rank, strict=True)]
    cands.insert(0, "candidate_id", ids)
    cands.to_csv(OUT / "background_candidates.csv", index=False)
    short = cands.groupby("video").head(SHORT)
    short.to_csv(OUT / "background_shortlist.csv", index=False)

    sheets = OUT / "candidate_sheets"
    sheets.mkdir(exist_ok=True)
    frames_dir = {v["name"]: Path(v["dir"]) / "frames" for v in manifest["videos"]}
    for video, g in short.groupby("video"):
        tiles = []
        for r in g.itertuples():
            img = cv2.imread(str(frames_dir[video] / f"{r.frame:06d}.jpg"))
            crop = img[r.crop_y : r.crop_y + WIN, r.crop_x : r.crop_x + WIN].copy()
            fx, fy, fw, fh = (float(v) for v in r.false_box_xywh.split(","))
            p0 = (int(fx - r.crop_x), int(fy - r.crop_y))
            cv2.rectangle(crop, p0, (int(p0[0] + fw), int(p0[1] + fh)), (0, 0, 255), 2)
            crop = cv2.resize(crop, (320, 320), interpolation=cv2.INTER_AREA)
            cv2.rectangle(crop, (0, 0), (320, 22), (0, 0, 0), -1)
            cv2.putText(crop, f"{r.candidate_id} f{r.frame} n{r.n_models}", (4, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)  # fmt: skip
            tiles.append(crop)
        while len(tiles) % 6:
            tiles.append(np.full((320, 320, 3), 255, np.uint8))
        rows = [np.hstack(tiles[k : k + 6]) for k in range(0, len(tiles), 6)]
        cv2.imwrite(str(sheets / f"{video}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])

    empty = []
    for v in manifest["videos"]:
        if v["name"] == "truck":
            continue
        for f in v["excluded_frames"]:
            why = v["excluded_reason"]
            empty.append({"video": v["name"], "frame": f, "reason_in_manifest": why,
                          "user_confirmed_car_free": ""})  # fmt: skip
    pd.DataFrame(empty).to_csv(OUT / "empty_frame_candidates.csv", index=False)

    summary = cands.groupby("video").agg(
        candidates=("candidate_id", "size"),
        found_by_2plus=("n_models", lambda s: int((s >= 2).sum())),
    )
    summary["false_boxes_kept"] = hits.groupby("video").size()
    summary["no_box_free_window"] = pd.Series(skipped)
    summary = summary.fillna(0).astype(int)
    summary.to_csv(OUT / "background_candidates_summary.csv")
    print(summary.to_string())
    print(f"sampled frames without a reviewed box: {len(empty)} (empty_frame_candidates.csv)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
