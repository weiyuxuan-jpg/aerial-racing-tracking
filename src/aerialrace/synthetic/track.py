"""Car motion on the track: a smooth centre line, a programmed speed profile, stop ground truth, and
rival cars that drive the same line at a programmed gap.

Everything is in world coordinates (background pixels) and seconds. The speed profile is
piecewise linear in time, so the travelled distance has a closed form and positions are exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline


class CentreLine:
    """Smooth curve through hand-picked waypoints, parameterised by arc length (world px).

    Beyond either end the curve continues straight along the end tangent, so a car can be
    placed slightly before the start (needed for motion blur and camera lag around t = 0).
    """

    def __init__(self, waypoints, step_px: float = 0.5):
        P = np.asarray(waypoints, float)
        chord = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        spline = CubicSpline(chord, P, axis=0, bc_type="natural")
        u = np.linspace(0.0, chord[-1], int(chord[-1] / step_px) + 2)
        self.pts = spline(u)
        self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.pts, axis=0), axis=1))]
        self.length = float(self.s[-1])
        self._t0 = self._unit(self.pts[1] - self.pts[0])
        self._t1 = self._unit(self.pts[-1] - self.pts[-2])

    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        return v / np.linalg.norm(v)

    def point(self, s) -> np.ndarray:
        s = np.asarray(s, float)
        sc = np.clip(s, 0.0, self.length)
        p = np.stack(
            [np.interp(sc, self.s, self.pts[:, 0]), np.interp(sc, self.s, self.pts[:, 1])], -1
        )
        p = p + (np.minimum(s, 0.0))[..., None] * self._t0
        return p + (np.maximum(s - self.length, 0.0))[..., None] * self._t1

    def heading_deg(self, s, ds: float = 2.0) -> np.ndarray:
        """Direction of travel (degrees, image convention: x right, y down)."""
        d = self.point(np.asarray(s, float) + ds) - self.point(np.asarray(s, float) - ds)
        return np.degrees(np.arctan2(d[..., 1], d[..., 0]))

    def normal(self, s) -> np.ndarray:
        """Unit vector to the right of the direction of travel (x right, y down)."""
        h = np.radians(self.heading_deg(s))
        return np.stack([-np.sin(h), np.cos(h)], -1)


class SpeedProfile:
    """Speed v(t) linear between keyframes ``[[t, v], ...]`` (s, world px/s); constant outside."""

    def __init__(self, keyframes):
        k = np.asarray(keyframes, float)
        if k[0, 0] != 0 or np.any(np.diff(k[:, 0]) <= 0):
            raise ValueError("speed keyframes must start at t=0 with increasing times")
        if np.any(k[:, 1] < 0):
            raise ValueError("speeds must be >= 0")
        self.t, self.v = k[:, 0], k[:, 1]
        self.s_knots = np.r_[0.0, np.cumsum(0.5 * (self.v[1:] + self.v[:-1]) * np.diff(self.t))]

    def speed(self, t) -> np.ndarray:
        return np.interp(t, self.t, self.v)

    def distance(self, t) -> np.ndarray:
        """Distance travelled since t = 0 (closed form; negative before t = 0)."""
        t = np.asarray(t, float)
        k = np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 1)
        tau = t - self.t[k]
        nxt = np.minimum(k + 1, len(self.t) - 1)
        span = np.where(nxt > k, self.t[nxt] - self.t[k], 1.0)
        a = np.where((nxt > k) & (tau >= 0), (self.v[nxt] - self.v[k]) / span, 0.0)
        return self.s_knots[k] + self.v[k] * tau + 0.5 * a * tau**2

    def stops(self, alpha: float, lookback_s: float = 3.0, dt: float = 1e-3) -> list[dict]:
        """Ground-truth stops: every interval where the car is stationary.

        ``stopped`` is where v = 0. ``slow`` follows the stop definition of proposal 5.6: the
        longest interval around the stop where v <= alpha * v_before, with v_before the highest
        speed in the ``lookback_s`` before the car stopped. ``slow`` is the interval to match
        detections against (temporal IoU).
        """
        tg = np.arange(0.0, self.t[-1] + dt / 2, dt)
        v = self.speed(tg)
        still = v <= 1e-9
        out = []
        starts = np.flatnonzero(still & ~np.r_[False, still[:-1]])
        ends = np.flatnonzero(still & ~np.r_[still[1:], False])
        for i0, i1 in zip(starts, ends, strict=True):
            v_before = float(v[max(0, i0 - int(lookback_s / dt)) : i0 + 1].max())
            slow = v <= alpha * v_before
            j0, j1 = i0, i1
            while j0 > 0 and slow[j0 - 1]:
                j0 -= 1
            while j1 < len(tg) - 1 and slow[j1 + 1]:
                j1 += 1
            out.append({
                "stopped_s": [round(float(tg[i0]), 3), round(float(tg[i1]), 3)],
                "slow_s": [round(float(tg[j0]), 3), round(float(tg[j1]), 3)],
                "v_before_px_s": round(v_before, 3),
            })  # fmt: skip
        return out


@dataclass
class CarMotion:
    line: CentreLine
    profile: SpeedProfile
    start_s: float = 0.0  # arc length of the car at t = 0

    def arc_length(self, t) -> np.ndarray:
        return self.start_s + self.profile.distance(t)

    def position(self, t) -> np.ndarray:
        return self.line.point(self.arc_length(t))

    def heading_deg(self, t) -> np.ndarray:
        return self.line.heading_deg(self.arc_length(t))

    def speed(self, t) -> np.ndarray:
        return self.profile.speed(t)


class RivalMotion:
    """A second car on the target's centre line, ``gap`` px ahead of it and ``lateral_px`` aside.

    The gap follows keyframes ``[[t, gap_px], ...]`` with smoothstep easing between them (relative
    speed is continuous and zero at every keyframe) and is constant outside, so the rival can
    close in from behind, run alongside, pass and pull away. ``lateral_px`` > 0 is to the right
    of the direction of travel. Positions are exact; the rival may not drive backwards.
    """

    def __init__(self, target: CarMotion, gap_keyframes, lateral_px: float = 0.0):
        self.target, self.lateral = target, float(lateral_px)
        self.line = target.line
        k = np.asarray(gap_keyframes, float).reshape(-1, 2)
        if len(k) == 0 or np.any(np.diff(k[:, 0]) <= 0):
            raise ValueError("gap keyframes must be non-empty with increasing times")
        if len(k) == 1:  # constant gap
            k = np.vstack([k, k + [1.0, 0.0]])
        self.kt, self.kg = k[:, 0], k[:, 1]
        tg = np.linspace(-1.0, max(self.kt[-1], target.profile.t[-1]) + 1.0, 20001)
        if np.any(self.speed(tg) < -1e-9):
            raise ValueError("rival would drive backwards: gap shrinks faster than the target")

    def _segment(self, t) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Keyframe interval index, eased fraction u in [0, 1] and interval length at ``t``."""
        t = np.asarray(t, float)
        k = np.clip(np.searchsorted(self.kt, t, side="right") - 1, 0, len(self.kt) - 2)
        span = self.kt[k + 1] - self.kt[k]
        return k, np.clip((t - self.kt[k]) / span, 0.0, 1.0), span

    def gap(self, t) -> np.ndarray:
        k, u, _ = self._segment(t)
        return self.kg[k] + (self.kg[k + 1] - self.kg[k]) * u * u * (3 - 2 * u)

    def gap_rate(self, t) -> np.ndarray:
        k, u, span = self._segment(t)  # u(1 - u) = 0 outside the keyframes
        return (self.kg[k + 1] - self.kg[k]) * 6 * u * (1 - u) / span

    def arc_length(self, t) -> np.ndarray:
        return self.target.arc_length(t) + self.gap(t)

    def position(self, t) -> np.ndarray:
        s = self.arc_length(t)
        return self.line.point(s) + self.lateral * self.line.normal(s)

    def heading_deg(self, t) -> np.ndarray:
        return self.line.heading_deg(self.arc_length(t))

    def speed(self, t) -> np.ndarray:
        """Rate of change of arc length (the speed on the offset path differs by curvature)."""
        return self.target.speed(t) + self.gap_rate(t)


def rotation(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
