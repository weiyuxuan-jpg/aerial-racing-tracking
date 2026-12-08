"""Stop-candidate rule (proposal 5.6).

v_ref(t) is the median speed over [t - 3 s, t - 1 s], v_shot the median speed over the shot.
A candidate starts at t if
  (a) the car was moving:      v_ref(t) >= beta * v_shot
  (b) it then stays slow:      v(tau) <= alpha * v_ref(t) for all tau in [t, t + T_d]
  (c) the window is observed:  >= min_valid_fraction of its frames are valid (not prediction-only)
and runs until the speed first exceeds alpha * v_ref(t) again (or the shot ends). No candidate
starts on an invalid frame, inside an excluded time interval, or on a frame where the car is
inside a spatial exclusion zone (``in_zone``: pit lane, pit entry / exit, grid; task D-1).
Candidates separated by less than merge_gap_s are merged. score = (1 - v_min / v_ref) * q_v,
q_v = valid fraction of the window.

The rule only uses speed ratios, so it works in px_ref/s as well as in m/s.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class StopRuleParams:
    alpha: float = 0.1
    beta: float = 0.3
    dwell_s: float = 1.0
    ref_window_s: tuple[float, float] = (3.0, 1.0)  # v_ref over [t - a, t - b]
    min_valid_fraction: float = 0.8
    merge_gap_s: float = 2.0
    exclude_time_s: tuple = ()  # [(start, end), ...] e.g. start / formation phases

    @classmethod
    def from_config(cls, cfg: dict) -> StopRuleParams:
        keys = cls.__dataclass_fields__
        return cls(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items() if k in keys}
        )


@dataclass
class Candidate:
    start_s: float
    end_s: float
    peak_s: float  # time of minimum speed
    v_ref: float
    v_min: float
    q_v: float
    score: float
    start_idx: int
    end_idx: int

    def as_dict(self) -> dict:
        return asdict(self)


def reference_speed(t: np.ndarray, v: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    """v_ref(t): median of the finite speeds with t_j in [t - window[0], t - window[1]]."""
    out = np.full(len(t), np.nan)
    lo = np.searchsorted(t, t - window[0], side="left")
    hi = np.searchsorted(t, t - window[1], side="right")
    for k in range(len(t)):
        seg = v[lo[k] : hi[k]]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            out[k] = np.median(seg)
    return out


def detect_stops(
    t: np.ndarray,
    v: np.ndarray,
    valid: np.ndarray,
    p: StopRuleParams,
    in_zone: np.ndarray | None = None,
) -> list[Candidate]:
    """Candidates of one speed series; ``in_zone`` (per frame, optional): the car is inside a
    spatial exclusion zone there, so no candidate starts on that frame."""
    t, v, valid = np.asarray(t, float), np.asarray(v, float), np.asarray(valid, bool)
    usable = valid & np.isfinite(v)
    if not usable.any():
        return []
    v_shot = float(np.median(v[usable]))
    v_ref = reference_speed(t, np.where(usable, v, np.nan), p.ref_window_s)
    excluded = np.zeros(len(t), bool)
    for a, b in p.exclude_time_s:
        excluded |= (t >= a) & (t <= b)
    if in_zone is not None:
        excluded |= np.asarray(in_zone, bool)

    cands: list[Candidate] = []
    k, n = 0, len(t)
    while k < n:
        vr = v_ref[k]
        if not usable[k] or excluded[k] or not np.isfinite(vr) or vr < p.beta * v_shot:
            k += 1
            continue
        if t[k] + p.dwell_s > t[-1] + 1e-9:  # the shot ends inside the dwell window
            break
        # window [k, w_end) = [t, t + T_d]; the tolerance keeps the sample at t + T_d when
        # rounding puts it a hair later (timestamps are sums / ratios of the frame interval)
        w_end = int(np.searchsorted(t, t[k] + p.dwell_s + 1e-9, side="right"))
        window = slice(k, w_end)
        q_v = float(usable[window].mean())
        vw = v[window][usable[window]]
        if q_v < p.min_valid_fraction or np.any(vw > p.alpha * vr):
            k += 1
            continue
        # extend until the speed first exceeds alpha * v_ref again
        e = w_end
        while e < n and not (usable[e] and v[e] > p.alpha * vr):
            e += 1
        seg = np.arange(k, e)
        seg_ok = seg[usable[seg]]
        j = seg_ok[np.argmin(v[seg_ok])]
        v_min = float(v[j])
        cands.append(
            Candidate(
                float(t[k]),
                float(t[e - 1]),
                float(t[j]),
                float(vr),
                v_min,
                q_v,
                (1.0 - v_min / vr) * q_v,
                int(k),
                int(e - 1),
            )
        )
        k = e
    return merge_candidates(cands, p.merge_gap_s, t, v, usable)


def merge_candidates(cands, gap_s: float, t, v, usable) -> list[Candidate]:
    """Merge candidates closer than ``gap_s`` so that one stop yields one candidate."""
    out: list[Candidate] = []
    for c in sorted(cands, key=lambda c: c.start_s):
        if out and c.start_s - out[-1].end_s < gap_s:
            a = out[-1]
            seg = np.arange(a.start_idx, c.end_idx + 1)
            seg_ok = seg[usable[seg]]
            j = seg_ok[np.argmin(v[seg_ok])]
            v_min = float(v[j])
            out[-1] = Candidate(
                a.start_s,
                c.end_s,
                float(t[j]),
                a.v_ref,
                v_min,
                a.q_v,
                (1.0 - v_min / a.v_ref) * a.q_v,
                a.start_idx,
                c.end_idx,
            )
        else:
            out.append(c)
    return out
