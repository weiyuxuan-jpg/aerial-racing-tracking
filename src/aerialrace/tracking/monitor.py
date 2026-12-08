"""Track-health monitor for real footage: suspicious tracker events without ground truth.

On synthetic shots the true box re-initialises CSRT whenever it drifts. Real footage has no
ground truth, so nothing can re-initialise itself: the pipeline watches the signals a reviewer
would act on, per frame, and reports them (or stops at the first one).

Motion is judged in local coordinates, not in frame 0 (whose registration chain degenerates under
fast zoom): the box centres of the last ``jump_window_s`` are carried into the current frame by
the background's frame-to-frame homography H_{t<-t-1}, and distances are divided by the car's
expected size, sqrt(w h) of the (re-)init box times the background's zoom at the box since then
(``zoom``: the larger singular value of the local Jacobian by default, see ``tracking.guided``).

  csrt_fail    CSRT reports failure; ``lost_after_s`` of failures in a row = the car is lost
  at_border    the box touches the frame edge: the car is leaving the view (the track ends)
  size_change  box width or height differs from the expected size by more than ``max_size_ratio``
  jump         the box centre is more than ``max_jump`` car sizes off a constant-velocity fit
               over the previous ``jump_window_s`` (local coordinates)
  gated        a causal Kalman filter (the back end's model) rejects the measurement
  appearance   the colour histogram of the box has drifted from the (re-)init box (car -> scenery)
  parked       the box moves with the background although the car was moving: over the last
               ``parked_window_s`` its speed relative to the background fell below
               ``parked_ratio`` x the car's speed before, faster than ``max_decel`` (a car cannot
               brake that hard). CSRT has latched onto scenery: the car is hidden or gone.
  occluded     the box colours differ from the recent appearance of the target (an average over
               ``recent_tau_s`` of unflagged frames) by more than ``max_recent_dist`` for
               ``occluded_hold_s``: something covers the car, or CSRT is on something else
  on_overlay   the box overlaps a static broadcast graphic by more than ``max_overlay_overlap``

``HARD`` events end the track in the guarded pipeline (no measurements until a re-init; CSRT
failure only after ``lost_after_s``); the others are logged only. A check whose threshold is None
is off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from aerialrace.reference.ground_point import box_centre
from aerialrace.registration.homography import apply
from aerialrace.tracking.guided import local_motion, overlap_fraction
from aerialrace.tracking.kalman import C, KalmanParams, cv_model

EVENT_KINDS = (
    "csrt_fail",
    "at_border",
    "size_change",
    "jump",
    "gated",
    "appearance",
    "parked",
    "occluded",
    "on_overlay",
)
HARD = ("csrt_fail", "at_border", "parked", "occluded", "on_overlay")
SIGNALS = (
    "size_ratio",
    "jump",
    "nis",
    "appearance",
    "appearance_recent",
    "rel_speed",
    "speed_drop",
    "car_px",
)


@dataclass
class MonitorParams:
    border_margin_px: float = 3.0
    lost_after_s: float = 0.5
    max_size_ratio: float = 1.5
    jump_window_s: float = 0.25
    max_jump: float = 0.5  # car sizes
    max_appearance_dist: float = 0.65
    moving_speed: float | None = 1.5  # car sizes/s relative to the background (None: no parked)
    moving_window_s: float = 0.5
    parked_window_s: float = 0.2
    parked_ratio: float = 0.25
    max_decel: float = 9.0  # car sizes/s^2
    max_recent_dist: float | None = 0.6  # None: no occluded check
    recent_tau_s: float = 1.0
    occluded_hold_s: float = 0.12
    max_overlay_overlap: float | None = 0.3  # None: no on_overlay check
    zoom: str = "max_sv"  # car size follows this local scale of H_{t<-t-1} (tracking.guided)

    @classmethod
    def from_config(cls, cfg: dict) -> MonitorParams:
        return cls(**{k: v for k, v in cfg.items() if k in cls.__dataclass_fields__})


def at_border(box, frame_size: tuple[int, int], margin: float) -> bool:
    """True when the box is within ``margin`` px of an edge of a (width, height) frame."""
    x, y, w, h = box
    fw, fh = frame_size
    return x <= margin or y <= margin or x + w >= fw - margin or y + h >= fh - margin


def size_ratio(box, ref) -> float:
    """Largest width or height ratio between two boxes, either way round (1 = same size)."""
    rw, rh = box[2] / ref[2], box[3] / ref[3]
    return float(max(rw, 1 / rw, rh, 1 / rh))


def cv_residual(t_hist, p_hist, t: float, p) -> float:
    """Distance of ``p`` (at time ``t``) from a constant-velocity least-squares fit to the
    history; NaN with fewer than two past points."""
    t_hist, p_hist = np.asarray(t_hist, float), np.asarray(p_hist, float).reshape(-1, 2)
    if len(t_hist) < 2:
        return math.nan
    A = np.stack([np.ones(len(t_hist)), t_hist - t], axis=1)
    coef, *_ = np.linalg.lstsq(A, p_hist, rcond=None)
    return float(np.linalg.norm(np.asarray(p, float) - coef[0]))  # intercept = position at t


def colour_hist(frame: np.ndarray, box, bins: int = 8) -> np.ndarray | None:
    """3-D BGR histogram of the box content (clipped to the frame); None if nothing is inside."""
    x, y, w, h = (int(round(v)) for v in box)
    fh, fw = frame.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, fw), min(y + h, fh)
    if x1 <= x0 or y1 <= y0:
        return None
    patch = np.ascontiguousarray(frame[y0:y1, x0:x1])
    return cv2.calcHist([patch], [0, 1, 2], None, [bins] * 3, [0, 256] * 3).flatten()


def hist_distance(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Bhattacharyya distance (0 = same colours, 1 = disjoint); NaN if either is missing."""
    if a is None or b is None:
        return math.nan
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


class OnlineGate:
    """Causal constant-velocity Kalman filter on one measurement stream, for the gate test.

    Same model, gate and restart rules as ``kalman.kalman_filter``: after
    ``max_consecutive_rejects`` rejections it restarts at the measurement, and a gap longer
    than ``max_gap_s`` ends the track (the next measurement starts a new one).
    """

    def __init__(self, p: KalmanParams):
        self.p = p
        self.reset()

    def reset(self) -> None:
        self.x = self.P = None
        self.t = self.last_meas = -math.inf
        self.rejects = 0

    def _start(self, t: float, z: np.ndarray, velocity: np.ndarray) -> None:
        p = self.p
        self.x = np.r_[z, velocity]
        self.P = np.diag([p.r, p.r, p.init_speed_std**2, p.init_speed_std**2])
        self.t = self.last_meas = t
        self.rejects = 0

    def update(self, t: float, z) -> float:
        """Advance to time ``t`` with measurement ``z`` (None/NaN = none); returns its NIS."""
        has = z is not None and bool(np.all(np.isfinite(z)))
        if self.x is None:
            if has:
                self._start(t, np.asarray(z, float), np.zeros(2))
            return math.nan
        A, Q = cv_model(t - self.t, self.p.q)
        self.x, self.P, self.t = A @ self.x, A @ self.P @ A.T + Q, t
        d2 = math.nan
        if has:
            z = np.asarray(z, float)
            R = self.p.r * np.eye(2)
            y = z - C @ self.x
            S = C @ self.P @ C.T + R
            d2 = float(y @ np.linalg.solve(S, y))
            if d2 <= self.p.gate_chi2:
                K = self.P @ C.T @ np.linalg.inv(S)
                self.x = self.x + K @ y
                IKC = np.eye(4) - K @ C
                self.P = IKC @ self.P @ IKC.T + K @ R @ K.T
                self.rejects, self.last_meas = 0, t
            else:
                self.rejects += 1
                if self.rejects >= self.p.max_consecutive_rejects:
                    self._start(t, z, self.x[2:])
                    return d2
        if t - self.last_meas > self.p.max_gap_s:
            self.x = None
        return d2


class TrackMonitor:
    """Per-frame checks on one target. ``reset`` at the (re-)init box, then ``check`` per frame.

    ``overlays``: static overlay boxes (x, y, w, h) for the ``on_overlay`` check. After a hard
    lock-on flag (``parked``, ``occluded``) ``onset`` is the time from which the box no longer
    showed the car (the start of the slow or changed stretch, extended back over jump frames).
    """

    def __init__(
        self, p: MonitorParams, gate: KalmanParams, frame_size: tuple[int, int], overlays=()
    ):
        self.p, self.frame_size = p, frame_size
        self.overlays = [tuple(float(v) for v in b) for b in overlays or ()]
        self.gate = OnlineGate(gate)
        self.reset_state()

    def reset_state(self) -> None:
        self.ref_box, self.ref_hist, self.recent = None, None, None
        self.scale = 1.0  # background scale at the box since the reference box
        self.t_hist, self.c_hist = [], []  # box centres, carried into the current frame
        self.speeds: list[tuple[float, float, bool]] = []  # (t, speed vs background, jumped)
        self.fail_since = self.changed_since = None
        self.onset = math.nan
        self.gate.reset()

    def reset(self, frame: np.ndarray, box, t: float, p_ref, speeds=()) -> None:
        """New reference at a (re-)init: box size, colours, and the start of the motion model.

        ``speeds``: [(t, car sizes/s against the background)] already measured on this target
        (an automatic resume's probe, in sizes of ``box``), so that the lock-on check can fire
        at once if the box stops moving with the car."""
        self.reset_state()
        self.ref_box, self.ref_hist = tuple(box), colour_hist(frame, box)
        self.recent = _unit(self.ref_hist)
        self.t_hist, self.c_hist = [t], [box_centre(box)]
        self.speeds = [(float(ts), float(v), False) for ts, v in speeds]
        self.gate.update(t, p_ref)

    def car_px(self) -> float:
        """Expected car size (px) in the current frame."""
        return math.sqrt(self.ref_box[2] * self.ref_box[3]) * self.scale

    def _carry(self, H_cur_prev: np.ndarray | None) -> None:
        """Move the history into the current frame (and accumulate the scale at the box)."""
        if not self.c_hist:
            return
        if H_cur_prev is None:  # unknown camera motion: start the local motion model afresh
            self.t_hist, self.c_hist = [], []
            return
        _, s, _ = local_motion(H_cur_prev, self.c_hist[-1], self.p.zoom)
        self.scale *= s
        self.c_hist = list(apply(H_cur_prev, np.array(self.c_hist)))

    def _push(self, t: float, c: np.ndarray) -> None:
        self.t_hist.append(t)
        self.c_hist.append(c)
        while self.t_hist and self.t_hist[0] < t - self.p.jump_window_s - 1e-9:
            self.t_hist.pop(0)
            self.c_hist.pop(0)

    def _parked(self, t: float) -> bool:
        p = self.p
        if p.moving_speed is None:
            return False
        now = [(ts, v) for ts, v, _ in self.speeds if ts > t - p.parked_window_s + 1e-9]
        before = [
            v
            for ts, v, _ in self.speeds
            if t - p.parked_window_s - p.moving_window_s + 1e-9 < ts <= t - p.parked_window_s + 1e-9
        ]
        if len(now) < 3 or len(before) < 3:
            return False
        v_now, v_before = float(np.median([v for _, v in now])), float(np.median(before))
        dt = (p.parked_window_s + p.moving_window_s) / 2
        self.drop = (v_before - v_now) / dt if v_before >= p.moving_speed else math.nan
        if not (
            v_before >= p.moving_speed
            and v_now <= p.parked_ratio * v_before
            and (v_before - v_now) / dt >= p.max_decel
        ):
            return False
        onset = next(ts for ts, v in now if v <= p.parked_ratio * v_before)
        earlier = [(ts, j) for ts, _, j in self.speeds if ts < onset]
        while earlier and earlier[-1][1]:  # CSRT jumped off the car just before it parked
            onset = earlier.pop()[0]
        self.onset = onset
        return True

    def check(
        self,
        t: float,
        frame: np.ndarray,
        ok: bool,
        box,
        p_ref,
        H_cur_prev: np.ndarray | None = None,
    ) -> tuple[dict, dict]:
        """Flags (``EVENT_KINDS`` -> bool, plus ``lost``) and signal values for this frame.

        ``box`` is CSRT's output, ``p_ref`` its ground point in reference coordinates (for the
        gate) and ``H_cur_prev`` the background motion H_{t<-t-1} (None = unknown). A box CSRT
        gave up on is judged only for failure: its position is not a measurement.
        """
        p = self.p
        flags = dict.fromkeys(EVENT_KINDS, False)
        vals = dict.fromkeys(SIGNALS, math.nan)
        self._carry(H_cur_prev)
        flags["csrt_fail"] = not ok
        if ok:
            self.fail_since = None
        elif self.fail_since is None:
            self.fail_since = t
        lost_fail = not ok and t - self.fail_since >= p.lost_after_s - 1e-9
        if ok:
            c, car = box_centre(box), self.car_px()
            vals["car_px"] = car
            flags["at_border"] = at_border(box, self.frame_size, p.border_margin_px)
            rw, rh = self.ref_box[2] * self.scale, self.ref_box[3] * self.scale
            vals["size_ratio"] = size_ratio(box, (0, 0, rw, rh))
            flags["size_change"] = vals["size_ratio"] > p.max_size_ratio
            vals["jump"] = cv_residual(self.t_hist, self.c_hist, t, c) / car
            flags["jump"] = vals["jump"] > p.max_jump
            if self.t_hist and t - self.t_hist[-1] <= p.jump_window_s + 1e-9:
                gap = t - self.t_hist[-1]
                vals["rel_speed"] = float(np.linalg.norm(c - self.c_hist[-1])) / gap / car
                self.speeds.append((t, vals["rel_speed"], bool(flags["jump"])))
            keep = p.parked_window_s + p.moving_window_s + 0.1
            self.speeds = [s for s in self.speeds if s[0] > t - keep]
            self.drop = math.nan
            flags["parked"] = self._parked(t)
            vals["speed_drop"] = self.drop
            h = colour_hist(frame, box)
            vals["appearance"] = hist_distance(h, self.ref_hist)
            flags["appearance"] = vals["appearance"] > p.max_appearance_dist
            vals["appearance_recent"] = hist_distance(h, self.recent)
            limit = p.max_recent_dist
            changed = limit is not None and vals["appearance_recent"] > limit
            if changed and self.changed_since is None:
                self.changed_since = t
            elif not changed:
                self.changed_since = None
            if changed and t - self.changed_since >= p.occluded_hold_s - 1e-9:
                flags["occluded"] = True
                self.onset = self.changed_since
            if p.max_overlay_overlap is not None and self.overlays:
                flags["on_overlay"] = overlap_fraction(box, self.overlays) > p.max_overlay_overlap
            if self.recent is None:
                self.recent = _unit(h)
            elif h is not None and not (changed or flags["parked"] or flags["on_overlay"]):
                a = min(1.0, 1.0 / (p.recent_tau_s * _rate(self.t_hist, t)))
                self.recent = (1 - a) * self.recent + a * _unit(h)
            self._push(t, c)
            vals["nis"] = self.gate.update(t, p_ref)
            flags["gated"] = vals["nis"] > self.gate.p.gate_chi2
        else:
            self.gate.update(t, None)
        hard = flags["at_border"] or flags["parked"] or flags["occluded"] or flags["on_overlay"]
        flags["lost"] = lost_fail or hard
        return flags, vals


def _unit(h: np.ndarray | None) -> np.ndarray | None:
    if h is None:
        return None
    s = float(h.sum())
    return (h / s).astype(np.float32) if s > 0 else h


def _rate(t_hist: list[float], t: float) -> float:
    """Frames per second from the recent history (24 if it is too short)."""
    if len(t_hist) >= 2 and t > t_hist[0]:
        return len(t_hist) / (t - t_hist[0])
    return 24.0


def episodes(t: np.ndarray, flags: dict[str, np.ndarray], max_gap: int = 1) -> list[dict]:
    """Group flagged frames (any kind) into episodes; gaps of up to ``max_gap`` frames merge.

    Returns [{start, end, start_s, end_s, frames, kinds: {kind: n frames}}], in frame order.
    """
    kinds = [k for k in flags if np.any(flags[k])]
    if not kinds:
        return []
    anyf = np.any([np.asarray(flags[k], bool) for k in kinds], axis=0)
    idx = np.flatnonzero(anyf)
    groups, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > max_gap + 1:
            groups.append((start, prev))
            start = i
        prev = i
    groups.append((start, prev))
    out = []
    for a, b in groups:
        sl = slice(a, b + 1)
        out.append(
            {
                "start": int(a),
                "end": int(b),
                "start_s": float(t[a]),
                "end_s": float(t[b]),
                "frames": int(anyf[sl].sum()),
                "kinds": {k: int(np.sum(flags[k][sl])) for k in kinds if np.any(flags[k][sl])},
            }
        )
    return out


def parse_boxes(raw: dict | None) -> dict[int, tuple[float, float, float, float]]:
    """Config ``{frame: [x, y, w, h]}`` (YAML keys may be int or str) -> {int: box}."""
    out = {}
    for k, v in (raw or {}).items():
        box = tuple(float(x) for x in v)
        if len(box) != 4 or box[2] <= 0 or box[3] <= 0:
            raise ValueError(f"box for frame {k} must be [x, y, w, h] with w, h > 0: {v}")
        out[int(k)] = box
    return out
