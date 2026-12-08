"""Gridded review sheet: frames with truth boxes (green), YOLOX-L false boxes (red) and a pixel
grid, for drawing race-area zones by hand. Usage:

    grid_sheet.py NAME FRAMES_DIR TRUTH PREDS_CSV OUT FRAMES STEP SCALE
"""

import sys

import cv2
import numpy as np
import pandas as pd

video, frames_dir, truth, preds_csv, out, frame_list, step, scale = sys.argv[1:9]
frames = [int(f) for f in frame_list.split(",")]
t = pd.read_csv(truth, encoding="utf-8-sig").dropna(subset=["x"])
p = pd.read_csv(preds_csv)
p = p[(p.score >= 0.3) & (~p.tp.astype(bool))]
step, scale = int(step), float(scale)
tiles = []
for f in frames:
    img = cv2.imread(f"{frames_dir}/{f:06d}.jpg")
    H, W = img.shape[:2]
    for _, r in p[p.frame == f].iterrows():
        cv2.rectangle(img, (int(r.x), int(r.y)), (int(r.x + r.w), int(r.y + r.h)), (0, 0, 255), 3)
    for _, r in t[t.frame == f].iterrows():
        cv2.rectangle(img, (int(r.x), int(r.y)), (int(r.x + r.w), int(r.y + r.h)), (0, 255, 0), 3)
    for x in range(0, W, step):
        cv2.line(img, (x, 0), (x, H), (255, 255, 255), 1)
        if x % (step * 2) == 0:
            cv2.putText(img, str(x), (x + 3, 30), 0, 1.0, (0, 255, 255), 2)
    for y in range(0, H, step):
        cv2.line(img, (0, y), (W, y), (255, 255, 255), 1)
        if y % (step * 2) == 0:
            cv2.putText(img, str(y), (3, y - 4), 0, 1.0, (0, 255, 255), 2)
    cv2.putText(
        img,
        f"{video} frame {f}: green=truth red=YOLOX-L false box",
        (10, H - 20),
        0,
        1.2,
        (0, 255, 255),
        3,
    )
    tiles.append(cv2.resize(img, None, fx=scale, fy=scale))
cv2.imwrite(out, np.vstack(tiles))
