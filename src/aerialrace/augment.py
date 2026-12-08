"""Box-aware rotations for detector training (no PyTorch, so it can be tested anywhere).

Boxes are (x, y, w, h) in image pixels. Aerial race cars appear at any heading, so a detector
trained on a few videos sees only a few orientations; rotating training views adds the others.

- ``rot90``: exact. The image is turned by k x 90 degrees counter-clockwise (as ``np.rot90``)
  and every box maps to an exact box.
- ``rotate``: any angle. The canvas grows to hold the whole turned image (new pixels are 114, the
  letterbox grey), and each box becomes the axis-aligned box around its turned corners, which is
  larger than the car for angles away from 0/90 degrees. Keep angles small (e.g. +-15 degrees)
  and let ``rot90`` provide the large turns.
"""

from __future__ import annotations

import cv2
import numpy as np

PAD = 114


def rot90(img: np.ndarray, boxes: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Turn ``img`` by k x 90 degrees counter-clockwise; boxes follow exactly."""
    k %= 4
    out = boxes.astype(float).reshape(-1, 4).copy()
    for _ in range(k):
        w_img = img.shape[1]
        img = np.rot90(img)  # counter-clockwise: (x, y) -> (y, w_img - x)
        x, y, w, h = out.T.copy()
        out = np.stack([y, w_img - x - w, h, w], 1)
    return np.ascontiguousarray(img), out


def rotate(img: np.ndarray, boxes: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Turn ``img`` by ``angle_deg`` (counter-clockwise) on a canvas that holds all of it."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(np.ceil(w * cos + h * sin)), int(np.ceil(w * sin + h * cos))
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    out_img = cv2.warpAffine(
        img, m, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
        borderValue=(PAD, PAD, PAD),
    )  # fmt: skip
    b = boxes.astype(float).reshape(-1, 4)
    if not len(b):
        return out_img, b.copy()
    x0, y0, x1, y1 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    corners = np.stack([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], 0).transpose(2, 0, 1)  # (N,4,2)
    pts = corners @ m[:, :2].T + m[:, 2]
    lo, hi = pts.min(1), pts.max(1)
    lo = np.clip(lo, 0, [nw, nh])
    hi = np.clip(hi, 0, [nw, nh])
    return out_img, np.c_[lo, hi - lo]
