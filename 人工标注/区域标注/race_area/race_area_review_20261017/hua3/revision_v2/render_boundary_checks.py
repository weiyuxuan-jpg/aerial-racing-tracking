"""Review images for the hua3 revision: full frames and close-ups of the new zone edges.

    .venv/bin/python 人工标注/race_area_review_20261017/hua3/revision_v2/render_boundary_checks.py

magenta = new zone (active on this frame only), red = earlier zones, white = truth, cyan =
matched detection, green = false box IN the area, orange = OUTSIDE the area (kept). Official
YOLOX-L, car/truck/bus/motorcycle >= 0.3. Images are footage: they stay out of git.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from aerialrace.race_area import load_race_area

V = Path("人工标注/race_area_review_20261017/hua3/revision_v2")
OUT = V / "boundary_checks"
LEGEND = ("magenta = NEW zone (this frame only), red = earlier zones, white = truth, "
          "cyan = matched,"
          " green = false box IN area, orange = OUTSIDE (kept)")  # fmt: skip
WALL = {528: (3150, 880, 3840, 1360), 552: (2850, 880, 3840, 1600), 576: (2650, 900, 3840, 1640)}
STAND = {504: (0, 200, 2900, 950), 528: (0, 600, 2400, 1150), 552: (0, 600, 2200, 1100),
         576: (0, 600, 1900, 1150)}  # fmt: skip


def render(area, p, t, f):
    img = cv2.imread(f"人工标注/航拍赛车画面3/frames/{f:06d}.jpg")
    for z, poly in area.polygons(f)[1]:
        col = (255, 0, 255) if z.name.endswith(f"_f{f}") else (0, 0, 255)
        cv2.polylines(img, [np.round(poly).astype(np.int32)], True, col, 3)
    for _, r in t[t.frame == f].iterrows():
        cv2.rectangle(
            img, (int(r.x), int(r.y)), (int(r.x + r.w), int(r.y + r.h)), (255, 255, 255), 2
        )
    for _, r in p[(p.frame == f) & (p.score >= 0.3)].iterrows():
        z = area.zone_of(f, [(r.x + r.w / 2, r.y + r.h / 2)])[0]
        col = (0, 165, 255) if z else ((255, 255, 0) if r.tp else (0, 255, 0))
        a, b = (int(r.x) - 2, int(r.y) - 2), (int(r.x + r.w) + 2, int(r.y + r.h) + 2)
        cv2.rectangle(img, a, b, col, 2)
    return img


def label(c, text):
    cv2.rectangle(c, (0, 0), (c.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(c, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return c


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    area = load_race_area("configs/race_areas/candidates/hua3_candidate.yaml")
    p = pd.read_csv(
        "人工标注/model_comparison_20261017/current_yolox_l/航拍赛车画面3/eval_vehicle_preds.csv"
    )
    truth = "人工标注/model_comparison_20261017/truth_copies/航拍赛车画面3_truth_for_eval.csv"
    t = pd.read_csv(truth,
                    encoding="utf-8-sig").dropna(subset=["x"])  # fmt: skip
    q = [cv2.IMWRITE_JPEG_QUALITY, 90]
    for f in (504, 528, 552, 576):
        img = render(area, p, t, f)
        small = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(OUT / f"{f:06d}_full.jpg"), label(small, f"frame {f}. {LEGEND}"), q)
        x0, y0, x1, y1 = STAND[f]
        text = f"frame {f} left: zone bottom edge = treeline / back of the main grandstand. "
        cv2.imwrite(str(OUT / f"{f:06d}_left_grandstand_edge.jpg"),
                    label(img[y0:y1, x0:x1].copy(), text + LEGEND[:60]), q)  # fmt: skip
        if f in WALL:
            x0, y0, x1, y1 = WALL[f]
            text = f"frame {f} right: zone top edge = plaza-side foot of the wall + 2 px. "
            cv2.imwrite(str(OUT / f"{f:06d}_right_wall_edge.jpg"),
                        label(img[y0:y1, x0:x1].copy(), text + LEGEND[:60]), q)  # fmt: skip
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
