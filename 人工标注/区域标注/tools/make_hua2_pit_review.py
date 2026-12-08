"""Review images of hua2's garage-to-straight band: original and class overlay (helper, 2026-10-18).

    python 人工标注/region_segmentation/tools/make_hua2_pit_review.py

For the user's decision on which bands are pit, track or parking_paddock. Each frame gets one
image: the original crop (top) and the current labels over it (bottom), y 450-1650 of the 4K frame
at half size. Frame 0 also gets letters A-G on the bands, placed from the frame-0 band edges
(the other frames move by at most ~21 px). Nothing in the records is changed.
"""

from pathlib import Path

import cv2
import numpy as np

from aerialrace import regions as R
from aerialrace.region_store import VideoDir

ROOT = Path(__file__).resolve().parents[1]
Y0, Y1, S = 450, 1650, 0.5
BANDS = [  # letter, frame-0 y range (4K pixels)
    ("A", 450, 573),
    ("B", 573, 780),
    ("C", 780, 1000),
    ("D", 1000, 1047),
    ("E", 1047, 1206),
    ("F", 1206, 1242),
    ("G", 1242, 1576),
]


def main() -> None:
    vd = VideoDir(ROOT, "hua2")
    out = ROOT / "review_20261018_hua2_pit"
    out.mkdir(exist_ok=True)
    for f in vd.frames():
        img = cv2.imread(str(vd.frame_path(f)))
        mask = R.load_mask(vd.mask_path(f))
        rec = vd.record(f)
        top = img[Y0:Y1]
        bot = R.overlay(img, mask)[Y0:Y1]
        panels = []
        for name, p in (("original", top), (f"labels ({rec['status']})", bot)):
            p = cv2.resize(p, None, fx=S, fy=S, interpolation=cv2.INTER_AREA)
            p = cv2.copyMakeBorder(p, 0, 0, 0, 70, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            if f == 0:
                for letter, a, b in BANDS:
                    ya, yb = int((a - Y0) * S), int((b - Y0) * S)
                    cv2.line(p, (p.shape[1] - 70, ya), (p.shape[1], ya), (0, 0, 0), 1)
                    cv2.putText(p, letter, (p.shape[1] - 50, (ya + yb) // 2 + 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)  # fmt: skip
            head = np.full((40, p.shape[1], 3), 255, np.uint8)
            cv2.putText(head, f"hua2 frame {f}: {name}  (y {Y0}-{Y1} of 2160)", (8, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)  # fmt: skip
            panels += [head, p]
        sheet = np.vstack(panels + [R.legend(panels[-1].shape[1])])
        cv2.imwrite(
            str(out / f"hua2_{f:06d}_pit_review.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]
        )
        print(out / f"hua2_{f:06d}_pit_review.jpg")


if __name__ == "__main__":
    main()
