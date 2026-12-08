"""Grid-bucketed Shi-Tomasi corners and pyramidal KLT tracking (proposal 5.3 step 2)."""

from __future__ import annotations

import cv2
import numpy as np


def prepare_gray(frame: np.ndarray, scale: float) -> np.ndarray:
    """BGR (or gray) frame -> grayscale downscaled by ``scale`` (INTER_AREA)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    if scale != 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return gray


def detect_corners(
    gray: np.ndarray,
    grid: tuple[int, int],
    per_cell: int,
    quality_level: float,
    min_distance: float,
    mask: np.ndarray | None = None,
    existing: np.ndarray | None = None,
) -> np.ndarray:
    """Detect up to ``per_cell`` corners in each grid cell, topping up around ``existing``.

    Bucketing keeps one textured region (e.g. a grandstand with parallax) from dominating the
    fit. ``quality_level`` is relative to the strongest corner *within each cell*, so low-texture
    cells still contribute. Returns ``(N, 2)`` float32 points including ``existing``.
    """
    h, w = gray.shape
    allowed = np.full((h, w), 255, np.uint8) if mask is None else mask.copy()
    existing = np.empty((0, 2), np.float32) if existing is None else existing.reshape(-1, 2)
    for x, y in existing:
        cv2.circle(allowed, (int(x), int(y)), int(min_distance), 0, -1)

    cols, rows = grid
    xs = np.linspace(0, w, cols + 1, dtype=int)
    ys = np.linspace(0, h, rows + 1, dtype=int)
    cell_x = np.clip(np.searchsorted(xs, existing[:, 0], side="right") - 1, 0, cols - 1)
    cell_y = np.clip(np.searchsorted(ys, existing[:, 1], side="right") - 1, 0, rows - 1)
    counts = np.zeros((rows, cols), int)
    np.add.at(counts, (cell_y, cell_x), 1)

    new = []
    for r in range(rows):
        for c in range(cols):
            need = per_cell - counts[r, c]
            if need <= 0:
                continue
            x0, x1, y0, y1 = xs[c], xs[c + 1], ys[r], ys[r + 1]
            pts = cv2.goodFeaturesToTrack(
                gray[y0:y1, x0:x1], need, quality_level, min_distance, mask=allowed[y0:y1, x0:x1]
            )
            if pts is not None:
                new.append(pts.reshape(-1, 2) + (x0, y0))
    return np.vstack([existing, *new]).astype(np.float32)


def track_klt(
    prev: np.ndarray,
    cur: np.ndarray,
    pts: np.ndarray,
    win_size: int,
    max_level: int,
    fb_max_err: float | None = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Track ``pts`` from ``prev`` to ``cur``; return matched ``(p_prev, p_cur)`` arrays.

    With ``fb_max_err`` set, points are tracked back to ``prev`` and dropped when the
    forward-backward error exceeds it (pixels), which removes most drifting tracks.
    """
    if len(pts) == 0:
        return pts.reshape(0, 2), pts.reshape(0, 2)
    p0 = pts.reshape(-1, 1, 2).astype(np.float32)
    kw = dict(winSize=(win_size, win_size), maxLevel=max_level)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **kw)
    ok = st.ravel() == 1
    if fb_max_err is not None:
        p0b, stb, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **kw)
        fb = np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1)
        ok &= (stb.ravel() == 1) & (fb <= fb_max_err)
    h, w = cur.shape[:2]
    q = p1.reshape(-1, 2)
    ok &= (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    return p0.reshape(-1, 2)[ok], q[ok]
