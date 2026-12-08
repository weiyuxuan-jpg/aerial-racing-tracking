"""Draft drivable-road polygons on keyframes from annotator seed points (a drawing aid).

For each keyframe in ``road_seeds.json`` the frame is thresholded for road-like surface (grey
asphalt or sunlit beige gravel: low saturation, not dark, not green-dominant), the annotator's
exclusion boxes (the car where it covers the road) are removed, and the connected components that
contain a seed are kept, closed and hole-filled. Their outlines become polygons in full-resolution
frame px. The output is a DRAFT: review every polygon on the overlay sheet, correct or redraw it,
and flag stretches whose edge cannot be seen (trees, shadows, crowd) as uncertain in road.json.

Usage:  python scripts/draft_road_annotation.py 人工标注/专项事件标注/solberg_crash
Writes: <dir>/road.json (polygons per keyframe) and <dir>/road_review.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from aerialrace.config import resolve
from aerialrace.video import iter_frames

SCALE = 0.25  # work on a quarter-resolution copy


def road_mask(frame: np.ndarray, sat_max=70, val_min=50, green_margin=6) -> np.ndarray:
    small = cv2.resize(frame, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    b, g, r = (c.astype(np.int16) for c in cv2.split(small))
    m = (hsv[..., 1] < sat_max) & (hsv[..., 2] > val_min) & (g - np.maximum(r, b) < green_margin)
    m = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m


def seeded_polygons(mask: np.ndarray, seeds, exclude, close_px: int = 9) -> list[np.ndarray]:
    m = mask.copy()
    for x, y, w, h in exclude:
        x0, y0 = int(x * SCALE), int(y * SCALE)
        m[y0 : int((y + h) * SCALE) + 1, x0 : int((x + w) * SCALE) + 1] = 0
    n, labels = cv2.connectedComponents(m)
    keep = np.zeros_like(m)
    for sx, sy in seeds:
        px, py = int(sx * SCALE), int(sy * SCALE)
        lab = labels[py, px]
        if lab == 0:  # seed just off the mask: take the nearest component within 6 px
            win = labels[max(0, py - 6) : py + 7, max(0, px - 6) : px + 7]
            vals = win[win > 0]
            lab = int(np.bincount(vals).argmax()) if len(vals) else 0
        if lab:
            keep[labels == lab] = 255
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((close_px, close_px), np.uint8))
    contours, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < 150:
            continue
        c = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2)
        polys.append((c.astype(np.float64) + 0.5) / SCALE - 0.5)  # back to full-res px
    return polys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ann_dir", help="annotation folder with road_seeds.json")
    args = ap.parse_args()
    ann = Path(args.ann_dir)
    cfg = json.loads((ann / "road_seeds.json").read_text())
    keys = sorted(int(k) for k in cfg["keyframes"])
    out, tiles = {}, []
    for i, _, frame in iter_frames(resolve(cfg["video"]), stop=max(keys) + 1):
        if i not in keys:
            continue
        kf = cfg["keyframes"][str(i)]
        mask = road_mask(frame, **kf.get("mask", {}))
        exclude = kf.get("exclude", []) + cfg.get("exclude_all", [])
        polys = seeded_polygons(mask, kf["seeds"], exclude)
        out[str(i)] = {
            "polygons": [p.round(1).tolist() for p in polys],
            "uncertain": kf.get("uncertain", []),
            "use_for": kf.get("use_for"),  # [first, last] frames served by this keyframe
            "method": "semi-automatic: grey/beige mask grown from annotator seeds, then reviewed",
        }
        view = cv2.resize(frame, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        fill = view.copy()
        for p in polys:
            q = np.round((p + 0.5) * SCALE - 0.5).astype(np.int32)
            cv2.fillPoly(fill, [q], (255, 0, 255))
            cv2.polylines(view, [q], True, (255, 0, 255), 2, cv2.LINE_AA)
        view = cv2.addWeighted(view, 0.75, fill, 0.25, 0)
        for sx, sy in kf["seeds"]:
            cv2.drawMarker(
                view, (int(sx * SCALE), int(sy * SCALE)), (0, 255, 255), cv2.MARKER_CROSS, 10, 2
            )
        cv2.putText(view, f"#{i}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(view)
    doc = {
        "video": cfg["video"],
        "annotator": cfg.get("annotator", "unknown"),
        "coordinates": "full-resolution px of each keyframe (analysis copy)",
        "definition": "drivable road surface (tarmac / gravel), not verges or grass",
        "keyframes": out,
    }
    (ann / "road.json").write_text(json.dumps(doc, indent=1))
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[k : k + 3]) for k in range(0, len(tiles), 3)])
    cv2.imwrite(str(ann / "road_review.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"wrote {ann / 'road.json'} ({len(out)} keyframes) and road_review.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
