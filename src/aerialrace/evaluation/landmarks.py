"""RQ1 on real footage against annotated landmarks (task A-3; proposal 6.3, 7.2).

On each reviewed keyframe t the landmarks are split into an estimation set and an evaluation set
(``landmarks.split_landmarks``). Only the estimation set fits the ground-truth homography
G_{R<-t} (least squares, >= MIN_EST points); only the evaluation set scores, so no point both
fits and scores:

- the error floor of G itself: ||G_{R<-t} x_t - x_R|| on the evaluation landmarks;
- each condition's transfer error: ||H_{R<-r} H^_{r<-t} x_t - x_R|| on the same landmarks
  (C0: H^ = I; C3 only where it is anchored).

x_R is a landmark's position in R. Most landmarks are clicked on R itself; a landmark not
visible there gets its R position through an intermediate keyframe k that is linked to R
directly (x_R = G_{R<-k} x_k, ``reference_positions``), and every score that uses such a point
records it, with the floor of that link as the added uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from aerialrace.registration.homography import apply

MIN_EST = 5  # estimation points needed to fit G (proposal 6.3)
MIN_EVAL = 3


def fit_G(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Least-squares homography dst <- src (all points, no RANSAC: annotations are reviewed);
    None with fewer than MIN_EST points or a degenerate fit."""
    if len(src) < MIN_EST:
        return None
    H, _ = cv2.findHomography(np.asarray(src, np.float64), np.asarray(dst, np.float64), 0)
    if H is None or not np.isfinite(H).all():
        return None
    return H / H[2, 2]


def point_errors(H: np.ndarray | None, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Per-point ||H(src) - dst|| (NaN for every point when H is missing)."""
    if H is None or not np.isfinite(H).all() or len(src) == 0:
        return np.full(len(src), np.nan)
    return np.linalg.norm(apply(H, np.asarray(src, float)) - np.asarray(dst, float), axis=1)


@dataclass
class RefPositions:
    """x_R per landmark id, and how it was obtained."""

    xy: dict[int, tuple[float, float]] = field(default_factory=dict)
    via: dict[int, int | None] = field(default_factory=dict)  # None = clicked on R; else k
    link_floor_px: dict[int, float] = field(default_factory=dict)  # floor of that link


def reference_positions(
    on_R: dict[int, tuple[float, float]],
    keyframes: dict[int, dict[int, tuple[float, float]]],
    splits: dict[int, dict[int, str]],
) -> RefPositions:
    """R positions of every landmark: clicked on R, or carried from the first keyframe (in
    frame order) that sees it and is itself linked to R directly (G fitted on its estimation
    landmarks that R shows). ``keyframes``: frame -> id -> (x, y) (R itself excluded)."""
    ref = RefPositions({i: tuple(p) for i, p in on_R.items()}, dict.fromkeys(on_R))
    for k in sorted(keyframes):
        pts = keyframes[k]
        est = [i for i, s in splits.get(k, {}).items() if s == "est" and i in on_R and i in pts]
        G = fit_G(np.array([pts[i] for i in est]), np.array([on_R[i] for i in est]))
        if G is None:
            continue
        ev = [i for i, s in splits.get(k, {}).items() if s == "eval" and i in on_R and i in pts]
        floor = point_errors(G, np.array([pts[i] for i in ev]), np.array([on_R[i] for i in ev]))
        f = float(np.median(floor)) if len(floor) else float("nan")
        for i, p in pts.items():
            if i not in ref.xy:
                ref.xy[i] = tuple(apply(G, np.array([p], float))[0])
                ref.via[i], ref.link_floor_px[i] = k, f
    return ref


@dataclass
class KeyframeScore:
    frame: int
    t_s: float
    n_est: int
    n_eval: int
    linked: int  # evaluation points whose R position came through an intermediate keyframe
    link_floor_px: float  # largest floor of those links (NaN when none)
    floor_px: float  # median evaluation error of G itself
    errors_px: dict[str, float]  # condition -> median evaluation transfer error
    max_errors_px: dict[str, float]


def score_keyframe(
    frame: int,
    t_s: float,
    pts: dict[int, tuple[float, float]],
    split: dict[int, str],
    ref: RefPositions,
    H_r_t: dict[str, np.ndarray | None],
    H_R_r: np.ndarray,
) -> KeyframeScore | None:
    """Scores of one keyframe; None when it lacks MIN_EST estimation or MIN_EVAL evaluation
    landmarks with an R position. ``H_r_t``: condition -> H_{r<-t} (None / NaN: no estimate)."""
    est = [i for i, s in split.items() if s == "est" and i in ref.xy and i in pts]
    ev = [i for i, s in split.items() if s == "eval" and i in ref.xy and i in pts]
    if len(est) < MIN_EST or len(ev) < MIN_EVAL:
        return None
    src_e, dst_e = np.array([pts[i] for i in est]), np.array([ref.xy[i] for i in est])
    src_v, dst_v = np.array([pts[i] for i in ev]), np.array([ref.xy[i] for i in ev])
    G = fit_G(src_e, dst_e)
    if G is None:
        return None
    floor = point_errors(G, src_v, dst_v)
    errs, maxs = {}, {}
    for c, H in H_r_t.items():
        Hc = None if H is None or not np.isfinite(H).all() else H_R_r @ H
        e = point_errors(Hc, src_v, dst_v)
        errs[c] = float(np.median(e)) if np.isfinite(e).all() else float("nan")
        maxs[c] = float(np.max(e)) if np.isfinite(e).all() else float("nan")
    linked = [i for i in ev if ref.via.get(i) is not None]
    return KeyframeScore(
        frame, t_s, len(est), len(ev), len(linked),
        max((ref.link_floor_px[i] for i in linked), default=float("nan")),
        float(np.median(floor)), errs, maxs,
    )  # fmt: skip


def drift_rate(t: np.ndarray, err: np.ndarray) -> float:
    """Least-squares slope of error vs time (px/s) over the finite points (NaN with < 2)."""
    t, err = np.asarray(t, float), np.asarray(err, float)
    ok = np.isfinite(t) & np.isfinite(err)
    if ok.sum() < 2 or np.ptp(t[ok]) == 0:
        return float("nan")
    return float(np.polyfit(t[ok], err[ok], 1)[0])
