"""Single-object car tracker (proposal 5.5): manual initialisation + CSRT, with re-init counting."""

from __future__ import annotations

import cv2
import numpy as np

Box = tuple[float, float, float, float]  # x, y, w, h in frame px


def iou(a: Box, b: Box) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def car_mask(shape, box: Box | None, dilation_px: float) -> np.ndarray | None:
    """Static-background mask (255) with the dilated car box zeroed, for Stage A (proposal 5.3)."""
    if box is None:
        return None
    h, w = shape[:2]
    m = np.full((h, w), 255, np.uint8)
    x, y, bw, bh = box
    x0, y0 = int(max(0, x - dilation_px)), int(max(0, y - dilation_px))
    x1, y1 = int(min(w, x + bw + dilation_px)), int(min(h, y + bh + dilation_px))
    m[y0:y1, x0:x1] = 0
    return m


class CarTracker:
    """CSRT wrapper. ``reinit`` restarts it on a given box (the manual re-initialisation)."""

    def __init__(self):
        self._tracker = None
        self.reinits = 0

    def _start(self, frame: np.ndarray, box: Box) -> None:
        self._tracker = cv2.TrackerCSRT.create()
        x, y, w, h = (int(round(v)) for v in box)
        self._tracker.init(frame, (x, y, max(w, 2), max(h, 2)))

    def init(self, frame: np.ndarray, box: Box) -> None:
        self._start(frame, box)

    def reinit(self, frame: np.ndarray, box: Box) -> None:
        self._start(frame, box)
        self.reinits += 1

    def update(self, frame: np.ndarray) -> tuple[bool, Box]:
        ok, box = self._tracker.update(frame)
        return bool(ok), tuple(float(v) for v in box)
