"""Local reference: speed measured between consecutive frames, in car sizes (no global frame 0).

On zooming, panning footage the chain into frame 0 degenerates (solberg_crash: scale 6.7,
rotation -133 deg, shifts of 76,000 px), while each frame-to-frame registration stays accurate.
So the ground point is followed in each frame's own pixels instead:

  H_{t<-t-1} = H_{0<-t}^{-1} . H_{0<-t-1}     one sound registration step (from any chain)
  d_t        = g_t - H_{t<-t-1} g_{t-1}       displacement of the car in frame t's pixels

and divided by the car's apparent size s_t = sqrt(w h) of its box in frame t. Speeds come out in
car sizes per second: the zoom cancels, and the stop rule's ratios do not need a scale at all;
m/s follow from one per-shot car size in metres.

Car size. Boxes are noisy size measurements: a reviewer's box is right at its frame, CSRT's
box adapts its scale only loosely and lags a fast zoom, and an axis-aligned box changes with the
car's heading. The registration's zoom at the car, sigma_t = sqrt |det J| of H_{t<-t-1} at the
ground point, is accurate from one frame to the next but can be biased: on solberg_crash it
shrinks the car by ~1 % per frame over frames 40-148 (2.3x in 4.3 s) while the car's size in the
image stays put. One homography for an oblique, hilly scene follows the dominant plane, not the
slope the car is on. ``size_track`` combines both, with that bias as a slowly varying state that
the boxes (above all the reviewer's) estimate: Kalman filter + RTS on [log s, zoom bias].

Units for the filter: u = p / s_t (car sizes, in frame t's axes). A homography between frames in
these units is D_t^-1 H D_{t-1}, D = diag(s, s, 1); see ``in_car_sizes``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from aerialrace.registration.homography import apply, local_scale


def step_homographies(H_chain: np.ndarray) -> np.ndarray:
    """H_{t<-t-1} for every frame from a chain H_{0<-t} (n, 3, 3); NaN on frame 0 and wherever
    either end is undefined. The common reference cancels, so a degenerate chain still gives
    exact steps (checked against fresh registrations on solberg_crash)."""
    n = len(H_chain)
    out = np.full((n, 3, 3), np.nan)
    for i in range(1, n):
        a, b = H_chain[i], H_chain[i - 1]
        if np.all(np.isfinite(a)) and np.all(np.isfinite(b)):
            S = np.linalg.solve(a, b)  # inv(H_{0<-t}) . H_{0<-t-1}
            out[i] = S / S[2, 2]
    return out


def sound_steps(steps: np.ndarray, inlier_ratio: np.ndarray, min_ratio: float) -> np.ndarray:
    """``steps`` with NaN where the frame-to-frame fit is unsound (inlier ratio below
    ``min_ratio`` or missing). Its zoom / rotation quality flags are not used: a fast zoom is
    what this reference is for."""
    out = steps.copy()
    ok = np.isfinite(inlier_ratio) & (np.nan_to_num(inlier_ratio) >= min_ratio)
    out[~ok] = np.nan
    return out


def zoom_at(steps: np.ndarray, points: np.ndarray) -> np.ndarray:
    """log sigma_t: log zoom of each step H_{t<-t-1} at ``points[t-1]`` (frame t-1 px); NaN where
    the step or the point is missing."""
    out = np.full(len(steps), np.nan)
    for i in range(1, len(steps)):
        if np.all(np.isfinite(steps[i])) and np.all(np.isfinite(points[i - 1])):
            out[i] = math.log(local_scale(steps[i], points[i - 1]))
    return out


@dataclass
class SizeParams:
    zoom_std: float = 0.01  # log-size error of one registration step (process noise per frame)
    bias_std: float = 0.02  # prior std of the zoom's bias (log per frame)
    bias_drift_std: float = 0.0005  # random walk of that bias, per frame
    box_std: float = 0.25  # log-size error of a tracker box (lags the zoom, changes with heading)
    reinit_box_std: float = 0.05  # log-size error of a reviewer's (re-)init box
    gap_std: float = 0.5  # process noise of a frame without a sound step (size unknown)

    @classmethod
    def from_config(cls, cfg: dict | None) -> SizeParams:
        return cls(**{k: v for k, v in (cfg or {}).items() if k in cls.__dataclass_fields__})


def size_track(
    log_zoom: np.ndarray, size_obs: np.ndarray, obs_std: np.ndarray, p: SizeParams
) -> tuple[np.ndarray, np.ndarray]:
    """Car size per frame (px of that frame) and its log-std: Kalman filter + RTS smoother on
    [l = log s, b = bias of the registration's zoom].

    Process   l_t = l_{t-1} + log_zoom_t + b_{t-1} + w,  w ~ N(0, zoom_std^2)
              b_t = b_{t-1} + v,                          v ~ N(0, bias_drift_std^2)
              (a frame without a sound step: l_t = l_{t-1} + N(0, gap_std^2), b kept)
    Measure   log size_obs_t with std obs_std_t (NaN = no box on that frame)

    Starts at the first observed frame (NaN before it), b ~ N(0, bias_std^2), and carries the
    size through frames without a box (lost, hidden) on the bias-corrected zoom.
    """
    n = len(log_zoom)
    obs = np.flatnonzero(np.isfinite(size_obs) & (np.nan_to_num(size_obs) > 0))
    if not len(obs):
        return np.full(n, np.nan), np.full(n, np.nan)
    xf, Pf = np.full((n, 2), np.nan), np.full((n, 2, 2), np.nan)
    xp, Pp = np.full((n, 2), np.nan), np.full((n, 2, 2), np.nan)
    F = np.full((n, 2, 2), np.nan)
    k0 = int(obs[0])
    xf[k0] = (math.log(size_obs[k0]), 0.0)
    Pf[k0] = np.diag([obs_std[k0] ** 2, p.bias_std**2])
    Hm = np.array([1.0, 0.0])
    for k in range(k0 + 1, n):
        dz = log_zoom[k]
        if np.isfinite(dz):
            F[k] = ((1.0, 1.0), (0.0, 1.0))
            u, q = np.array([dz, 0.0]), np.diag([p.zoom_std**2, p.bias_drift_std**2])
        else:
            F[k] = np.eye(2)
            u, q = np.zeros(2), np.diag([p.gap_std**2, p.bias_drift_std**2])
        xp[k] = F[k] @ xf[k - 1] + u
        Pp[k] = F[k] @ Pf[k - 1] @ F[k].T + q
        xf[k], Pf[k] = xp[k], Pp[k]
        if np.isfinite(size_obs[k]) and size_obs[k] > 0:
            S = Pp[k][0, 0] + obs_std[k] ** 2
            K = Pp[k] @ Hm / S
            xf[k] = xp[k] + K * (math.log(size_obs[k]) - xp[k][0])
            Pf[k] = Pp[k] - np.outer(K, Hm @ Pp[k])
    xs, Ps = xf.copy(), Pf.copy()
    for k in range(n - 2, k0 - 1, -1):
        G = Pf[k] @ F[k + 1].T @ np.linalg.inv(Pp[k + 1])
        xs[k] = xf[k] + G @ (xs[k + 1] - xp[k + 1])
        Ps[k] = Pf[k] + G @ (Ps[k + 1] - Pp[k + 1]) @ G.T
    return np.exp(xs[:, 0]), np.sqrt(Ps[:, 0, 0])


def in_car_sizes(steps: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Steps H_{t<-t-1} in car-size units: D_t^-1 H D_{t-1}, D = diag(s, s, 1); NaN where a
    size is missing."""
    out = np.full_like(steps, np.nan)
    for i in range(1, len(steps)):
        if np.isfinite(size[i]) and np.isfinite(size[i - 1]):
            a, b = size[i - 1], 1.0 / size[i]
            out[i] = np.diag([b, b, 1.0]) @ steps[i] @ np.diag([a, a, 1.0])
    return out


def local_raw_speed(t: np.ndarray, g: np.ndarray, steps: np.ndarray, size: np.ndarray):
    """Unfiltered speed (car sizes / s) from consecutive frames, measured in frame t's pixels.

    Central difference (H_{t<-t+1} g_{t+1} - H_{t<-t-1} g_{t-1}) / (t_{t+1} - t_{t-1}) where both
    neighbours are measured and both steps sound, else the one-sided difference with g_t."""
    n = len(t)
    v = np.full(n, np.nan)
    ok = np.all(np.isfinite(g), axis=1)
    has = np.array([np.all(np.isfinite(s)) for s in steps])
    for i in range(n):
        if not np.isfinite(size[i]):
            continue
        prev = next_ = None
        if i > 0 and ok[i - 1] and has[i]:
            prev = (apply(steps[i], g[i - 1])[0], t[i - 1])
        if i + 1 < n and ok[i + 1] and has[i + 1]:
            next_ = (apply(np.linalg.inv(steps[i + 1]), g[i + 1])[0], t[i + 1])
        if prev and next_:
            d, dt = next_[0] - prev[0], next_[1] - prev[1]
        elif ok[i] and (prev or next_):
            a, b = (prev, (g[i], t[i])) if prev else ((g[i], t[i]), next_)
            d, dt = b[0] - a[0], b[1] - a[1]
        else:
            continue
        v[i] = float(np.linalg.norm(d)) / dt / size[i]
    return v
