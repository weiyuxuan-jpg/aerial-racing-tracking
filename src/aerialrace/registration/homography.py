"""Robust homography fitting and the quantities logged as quality flags (proposal 5.3 steps 3, 5).

Notation follows the proposal: ``H_a_b`` maps coordinates of frame b into frame a.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class HomographyFit:
    H: np.ndarray | None  # 3x3, H[2, 2] == 1; None when the fit failed
    inliers: np.ndarray  # bool mask over the input correspondences
    rms: float  # RMS transfer residual over inliers (input pixel units)

    @property
    def n_inliers(self) -> int:
        return int(self.inliers.sum())

    @property
    def inlier_ratio(self) -> float:
        return self.n_inliers / len(self.inliers) if len(self.inliers) else 0.0


def ransac_trials(inlier_fraction: float, confidence: float = 0.99, sample_size: int = 4) -> int:
    """Number of RANSAC trials S = log(1 - P) / log(1 - p^k) (Szeliski Eq. 8.30)."""
    return math.ceil(math.log(1 - confidence) / math.log(1 - inlier_fraction**sample_size))


def fit_homography(
    src: np.ndarray, dst: np.ndarray, threshold: float, confidence: float = 0.99
) -> HomographyFit:
    """RANSAC (4-point minimal sample) then least-squares + LM refinement on all inliers."""
    n = len(src)
    if n < 4:
        return HomographyFit(None, np.zeros(n, bool), math.inf)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, threshold, confidence=confidence)
    if H is None:
        return HomographyFit(None, np.zeros(n, bool), math.inf)
    inl = mask.ravel().astype(bool)
    if inl.sum() >= 4:
        H_ls, _ = cv2.findHomography(src[inl], dst[inl], 0)  # method 0: LS over all points + LM
        if H_ls is not None:
            H = H_ls
    H = H / H[2, 2]
    return HomographyFit(H, inl, transfer_rms(H, src[inl], dst[inl]))


def apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    if np.size(pts) == 0:  # OpenCV returns None for an empty point set
        return np.empty((0, 2))
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)


def transfer_rms(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> float:
    if len(src) == 0:
        return math.inf
    return float(np.sqrt(np.mean(np.sum((apply(H, src) - dst) ** 2, axis=1))))


def rescale(H: np.ndarray, s: float) -> np.ndarray:
    """Convert H estimated on images downscaled by ``s`` to full-resolution coordinates."""
    S = np.diag([s, s, 1.0])
    out = np.linalg.inv(S) @ H @ S
    return out / out[2, 2]


def describe(H: np.ndarray, size: tuple[int, int]) -> dict[str, float]:
    """Scale, rotation (deg) and image-centre shift (px) implied by H, for quality flags."""
    A = H[:2, :2] / H[2, 2]
    w, h = size
    centre = np.array([[w / 2, h / 2]])
    return {
        "scale": float(math.sqrt(abs(np.linalg.det(A)))),
        "rotation_deg": math.degrees(math.atan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1])),
        "shift_px": float(np.linalg.norm(apply(H, centre) - centre)),
    }


def jacobian(H: np.ndarray, p) -> np.ndarray:
    """2x2 Jacobian of the map x -> H x at point ``p``: how H moves a small step near p."""
    x, y = float(p[0]), float(p[1])
    u = H @ np.array([x, y, 1.0])
    w = u[2]
    return np.array(
        [
            [H[0, 0] * w - u[0] * H[2, 0], H[0, 1] * w - u[0] * H[2, 1]],
            [H[1, 0] * w - u[1] * H[2, 0], H[1, 1] * w - u[1] * H[2, 1]],
        ]
    ) / (w * w)


def local_scale(H: np.ndarray, p) -> float:
    """Zoom of H at point ``p``: sqrt |det J|. Unlike ``describe``'s scale (the affine part, i.e.
    the Jacobian at the origin) it includes the perspective terms, which differ across an
    oblique view."""
    return math.sqrt(abs(float(np.linalg.det(jacobian(H, p)))))


def corner_error(H_a: np.ndarray, H_b: np.ndarray, size: tuple[int, int]) -> float:
    """Mean distance between where H_a and H_b send the four image corners (RQ1 corner error)."""
    w, h = size
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    return float(np.linalg.norm(apply(H_a, corners) - apply(H_b, corners), axis=1).mean())
