"""Trajectory scores (RQ2): position and speed error against ground truth on common frames."""

from __future__ import annotations

import numpy as np


def error_stats(err: np.ndarray) -> dict[str, float]:
    """Median, RMSE and 95th percentile of an error series, ignoring NaN; plus coverage."""
    ok = np.isfinite(err)
    if not ok.any():
        return {"coverage": 0.0, "median": np.nan, "rmse": np.nan, "p95": np.nan}
    e = np.abs(err[ok])
    return {
        "coverage": float(ok.mean()),
        "median": float(np.median(e)),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "p95": float(np.percentile(e, 95)),
    }


def position_error(est: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.linalg.norm(est - truth, axis=1)


def speed_from_positions(t: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Central-difference speed of a (possibly gappy) position series."""
    v = np.full(len(t), np.nan)
    if len(t) >= 3:
        d = np.linalg.norm(pos[2:] - pos[:-2], axis=1) / (t[2:] - t[:-2])
        v[1:-1] = d
    return v
