"""Ground-point proxies and mapping into the reference frame (proposal 5.4).

The tracked point g_t is a proxy for where the car touches the track. Box centre is the core
choice for aerial views; bottom-centre is kept for the comparison the proposal plans. Every
measurement of a trajectory or an off-track test takes its point from ``ground_point(box, how)``
(``how`` from the config: ``reference.ground_point`` for Stage C, ``offtrack.ground_point`` for
the road test). The tyre centroid g* is not a proxy: it is the annotated reference (M-GT), only
on keyframes with all four tyre points (``tyre_centroid``). The tracker's own geometry (CSRT
boxes, the monitor, re-acquisition, the zoom at the car) keeps the box centre (``box_centre``),
so a cached front end serves every setting.
"""

from __future__ import annotations

import numpy as np

from aerialrace.landmarks import TYRES
from aerialrace.registration.homography import apply

# proxy -> f in (x + w / 2, y + f h); f = 0.5 is exactly the box centre
PROXIES = {"box_centre": 0.5, "lower_centre": 0.55, "bottom_centre": 1.0}
ALIASES = {"box_center": "box_centre", "lower_center": "lower_centre",
           "bottom_center": "bottom_centre"}  # fmt: skip  # the proposal's spelling
TYRE_CENTROID = "tyre_centroid"
DEFAULT = "box_centre"


def proxy_name(how: str) -> str:
    """The canonical name of a box proxy (either spelling); a clear error for the tyre centroid,
    which no box gives, and for an unknown name."""
    name = ALIASES.get(how, how)
    if name == TYRE_CENTROID:
        raise ValueError(
            "ground point 'tyre_centroid' is the annotated reference g* (M-GT, keyframes with "
            "all four tyre points only); a tracked box cannot give it: set box_center or "
            "bottom_center for the measurements (M-auto)"
        )
    if name not in PROXIES:
        known = ", ".join([*PROXIES, *ALIASES])
        raise ValueError(f"unknown ground point {how!r}: one of {known}")
    return name


def setting(cfg: dict) -> str:
    """``reference.ground_point`` of a config (box centre when a config has none)."""
    return (cfg.get("reference") or {}).get("ground_point", DEFAULT)


def ground_point(box, how: str = DEFAULT) -> np.ndarray:
    """The ground point of one box (x, y, w, h) by proxy ``how``; NaN for a NaN box."""
    x, y, w, h = box
    return np.array([x + w / 2, y + PROXIES[proxy_name(how)] * h])


def ground_points(boxes: np.ndarray, how: str = DEFAULT) -> np.ndarray:
    """``ground_point`` of every row of an (n, 4) box array (in the array's own float type)."""
    b = np.asarray(boxes).reshape(-1, 4)
    f = PROXIES[proxy_name(how)]
    return np.column_stack([b[:, 0] + b[:, 2] / 2, b[:, 1] + f * b[:, 3]])


def tyre_centroid(tyres: dict) -> np.ndarray:
    """g* of one keyframe: the centroid of its four tyre-contact points (``{tyre: (x, y, ...)}``
    as in ``aerialrace.landmarks``); NaN unless all four are marked (protocol section 6)."""
    if set(tyres) != set(TYRES):
        return np.full(2, np.nan)
    return np.array([[float(tyres[k][0]), float(tyres[k][1])] for k in TYRES]).mean(axis=0)


def box_centre(box) -> np.ndarray:
    x, y, w, h = box
    return np.array([x + w / 2, y + h / 2])


def box_bottom_centre(box) -> np.ndarray:
    x, y, w, h = box
    return np.array([x + w / 2, y + h])


def to_reference(H_r_t: np.ndarray | None, g: np.ndarray) -> np.ndarray:
    """p_t = H_{r<-t} . g_t; NaN when the condition has no transform for this frame."""
    if H_r_t is None or not np.all(np.isfinite(g)):
        return np.full(2, np.nan)
    return apply(H_r_t, np.asarray(g, float).reshape(1, 2))[0]


def velocity_to(H: np.ndarray, p: np.ndarray, v: np.ndarray, eps: float = 0.5) -> np.ndarray:
    """Map velocities ``v`` at points ``p`` through homography ``H`` (its local Jacobian)."""
    out = np.full_like(v, np.nan)
    ok = np.all(np.isfinite(p), axis=1) & np.all(np.isfinite(v), axis=1)
    if ok.any():
        a = apply(H, p[ok] - eps * _unit(v[ok]))
        b = apply(H, p[ok] + eps * _unit(v[ok]))
        speed = np.linalg.norm(v[ok], axis=1, keepdims=True)
        out[ok] = (b - a) / (2 * eps) * speed
    return out


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, n, out=np.zeros_like(v), where=n > 0)
