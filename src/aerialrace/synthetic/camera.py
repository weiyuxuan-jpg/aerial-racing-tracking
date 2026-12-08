"""Programmed virtual-camera path over a planar track image (proposal 6.2).

The world is the background image itself (a plane, in background pixels). A pose is mapped to
G_t = H_{t<-W}, the homography from world to frame t:

    G = T(frame centre) . P(tilt) . S(zoom) . R(rotation) . T(-world centre)

so the true registration between any two frames is exact: H_{a<-b} = G_a . G_b^{-1}.
The path is a list of segments with constant rates (pan, zoom, rotation, tilt), smoothed so the
velocity changes gradually between segments, plus smoothed random jitter (vibration) on top.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

POSE_FIELDS = ("cx", "cy", "log_zoom", "rot_deg", "tilt_x", "tilt_y")


@dataclass
class Segment:
    duration_s: float
    pan_px_s: tuple[float, float] = (0.0, 0.0)  # world px / s
    zoom_per_s: float = 0.0  # d ln(zoom) / dt, e.g. 0.01 = +1 % per second
    rot_deg_s: float = 0.0
    tilt_per_s: tuple[float, float] = (0.0, 0.0)  # keystone change per second (dimensionless)

    def rates(self) -> np.ndarray:
        return np.array([*self.pan_px_s, self.zoom_per_s, self.rot_deg_s, *self.tilt_per_s])


class CameraPath:
    def __init__(
        self, cfg: dict, frame_size: tuple[int, int], fps: float, world_size=None, follow_fn=None
    ):
        """``cfg``: one scenario (``start``, ``segments``, ``jitter``, ``seed``); see the config.

        With ``cfg["follow"]`` and ``follow_fn`` (t -> world xy), the camera centre follows that
        target instead of integrating the pan rates (a follow shot); zoom, rotation and tilt still
        come from the segments.
        """
        self.frame_size, self.fps, self.world_size = frame_size, fps, world_size
        self.follow = cfg.get("follow")
        if self.follow is not None and follow_fn is None:
            raise ValueError("'follow' needs a target to follow (a scenario with a car)")
        self.follow_fn = follow_fn
        self.clamped_fraction = 0.0
        start = cfg.get("start", {})
        centre = start.get("centre") or [s / 2 for s in (world_size or frame_size)]
        self.p0 = np.array(
            [
                *centre,
                math.log(start.get("zoom", 1.0)),
                start.get("rotation_deg", 0.0),
                *start.get("tilt", [0.0, 0.0]),
            ],
            float,
        )
        self.segments = [Segment(**s) for s in cfg["segments"]]
        self.duration_s = sum(s.duration_s for s in self.segments)
        self.n_frames = int(round(self.duration_s * fps))
        self.rate_smoothing_s = cfg.get("rate_smoothing_s", 0.25)
        self._build_base_path()
        self._jitter = self._make_jitter(cfg.get("jitter", {}), cfg.get("seed", 0))
        self._jitter_spline = CubicSpline(np.arange(len(self._jitter)), self._jitter, axis=0)

    def _build_base_path(self, samples_per_frame: int = 20, pad_s: float = 1.0) -> None:
        """Integrate the segment rates on a fine time grid.

        Rates are Gaussian-smoothed (``rate_smoothing_s``, sigma in seconds) so velocity never
        jumps inside an exposure, and the grid extends ``pad_s`` beyond both ends so motion blur
        around the first and last frame stays symmetric. Midpoint integration is exact for
        unsmoothed piecewise-constant rates whose segment edges fall on the grid.
        """
        dt = 1.0 / (self.fps * samples_per_frame)
        n = int(round((self.duration_s + 2 * pad_s) / dt))
        tg = -pad_s + dt * np.arange(n + 1)
        edges = np.cumsum([0.0] + [s.duration_s for s in self.segments])
        mid = tg[:-1] + dt / 2
        k = np.clip(np.searchsorted(edges, mid, side="right") - 1, 0, len(self.segments) - 1)
        rates = np.array([s.rates() for s in self.segments])[k]
        if self.rate_smoothing_s > 0:
            rates = gaussian_filter1d(rates, self.rate_smoothing_s / dt, axis=0, mode="nearest")
        cum = np.vstack([np.zeros(6), np.cumsum(rates * dt, axis=0)])
        i0 = int(round(pad_s / dt))  # grid index of t = 0
        self._tg, self._pg = tg, self.p0 + cum - cum[i0]
        if self.follow is not None:
            self._pg[:, :2] = self._follow_centres(tg, dt)

    def _follow_centres(self, tg: np.ndarray, dt: float) -> np.ndarray:
        """Smoothed, lagged target position, kept where the frame stays inside the world."""
        f = self.follow
        c = self.follow_fn(tg - f.get("lag_s", 0.3)) + np.asarray(f.get("offset_px", [0.0, 0.0]))
        if f.get("smoothing_s", 0.5) > 0:
            c = gaussian_filter1d(c, f.get("smoothing_s", 0.5) / dt, axis=0, mode="nearest")
        if self.world_size is None:
            return c
        # half extent of the (rotated, zoomed) footprint in world px, plus a margin for jitter
        zoom, a = np.exp(self._pg[:, 2]), np.radians(self._pg[:, 3])
        hw, hh = self.frame_size[0] / 2 / zoom, self.frame_size[1] / 2 / zoom
        ex = hw * np.abs(np.cos(a)) + hh * np.abs(np.sin(a)) + 8
        ey = hw * np.abs(np.sin(a)) + hh * np.abs(np.cos(a)) + 8
        W, H = self.world_size
        clamped = np.stack([np.clip(c[:, 0], ex, W - ex), np.clip(c[:, 1], ey, H - ey)], axis=1)
        self.clamped_fraction = float(np.mean(np.any(clamped != c, axis=1)))
        if self.clamped_fraction > 0:  # no velocity jumps where the clamp engages
            clamped = gaussian_filter1d(clamped, 0.25 / dt, axis=0, mode="nearest")
        return clamped

    def _make_jitter(self, j: dict, seed: int) -> np.ndarray:
        """Zero-mean per-frame jitter (n_frames + 1, 6), smoothed, scaled to the given std."""
        rng = np.random.default_rng(seed)
        amp = np.array(
            [
                j.get("pos_px", 0.0),
                j.get("pos_px", 0.0),
                j.get("zoom", 0.0),
                j.get("rot_deg", 0.0),
                0.0,
                0.0,
            ]
        )
        n = self.n_frames + 1
        noise = rng.standard_normal((n, 6))
        if j.get("smooth_frames", 0) > 0:
            noise = gaussian_filter1d(noise, j["smooth_frames"], axis=0, mode="nearest")
        noise -= noise.mean(axis=0)
        noise /= noise.std(axis=0) + 1e-12
        return noise * amp

    def pose(self, t: float) -> np.ndarray:
        """Pose (cx, cy, log_zoom, rot_deg, tilt_x, tilt_y) at time ``t`` (seconds)."""
        base = np.array([np.interp(t, self._tg, self._pg[:, j]) for j in range(6)])
        return base + self._jitter_spline(t * self.fps)  # smooth jitter, no kinks at frames

    def homography(self, t: float) -> np.ndarray:
        """G_t = H_{t<-W}: world (background px) -> frame t."""
        cx, cy, log_zoom, rot_deg, tx, ty = self.pose(t)
        w, h = self.frame_size
        s, a = math.exp(log_zoom), math.radians(rot_deg)
        T_w = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
        SR = np.array(
            [
                [s * math.cos(a), -s * math.sin(a), 0],
                [s * math.sin(a), s * math.cos(a), 0],
                [0, 0, 1.0],
            ]
        )
        P = np.array([[1, 0, 0], [0, 1, 0], [tx / (w / 2), ty / (h / 2), 1.0]])
        T_f = np.array([[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1.0]])
        G = T_f @ P @ SR @ T_w
        return G / G[2, 2]
