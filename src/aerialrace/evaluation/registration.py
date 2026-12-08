"""Registration scores (RQ1): transfer error of correspondences under an estimated homography."""

from __future__ import annotations

import cv2
import numpy as np

from aerialrace.registration.homography import apply


def transfer_errors(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Per-point ||H(src) - dst||; ``src`` in frame t, ``dst`` in the reference."""
    if len(src) == 0:
        return np.empty(0)
    return np.linalg.norm(apply(H, src) - dst, axis=1)


def median_transfer_error(H: np.ndarray | None, src: np.ndarray, dst: np.ndarray) -> float:
    """Median transfer error (robust to the few parallax points a planar model cannot fit)."""
    if H is None or len(src) == 0:
        return float("nan")
    return float(np.median(transfer_errors(H, src, dst)))


def planar_floor(src: np.ndarray, dst: np.ndarray, H_ls: np.ndarray | None = None) -> float:
    """Lowest median transfer error a single homography reaches on these correspondences.

    Least-median-of-squares (LMEDS) targets the median directly; a least-squares fit ``H_ls``
    can be passed as a second candidate. LMEDS is randomised, so this is approximate.
    """
    if len(src) < 4:
        return float("nan")
    H_lm, _ = cv2.findHomography(
        src.astype(np.float64), dst.astype(np.float64), cv2.LMEDS, maxIters=20000, confidence=0.999
    )
    candidates = [H for H in (H_lm, H_ls) if H is not None]
    return min(median_transfer_error(H, src, dst) for H in candidates)


def drift_rate(t: np.ndarray, err: np.ndarray) -> float:
    """Least-squares slope of error vs. time (px/s), ignoring NaNs."""
    ok = np.isfinite(err)
    if ok.sum() < 2:
        return float("nan")
    return float(np.polyfit(t[ok], err[ok], 1)[0])
