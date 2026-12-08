"""Road-departure (off-track) candidate rule.

Input per frame: the signed distance d of the car's ground point to the drivable road region
(positive = outside, negative = inside), normalised by the car's apparent size so that one
tolerance works at any zoom, and a validity flag (tracking and road mapping reliable).

  enter   d > tol_out on a valid frame, and the valid frames of the next min_out_s all stay
          outside (d > -tol_back) with >= min_valid_fraction of them valid;
  leave   d < -tol_back (back inside the road by the margin) on valid frames for min_back_s.

The two thresholds form a hysteresis band around the edge, so a car driving along the edge with a
few pixels of jitter does not flicker in and out. Invalid frames never change the state: a car
that disappears off the road stays off until it is seen back on it. Candidates closer than
merge_gap_s are merged. The output says where the tracked ground point left the road region; it
says nothing about why (proposal: candidates for human review, not decisions).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class OfftrackParams:
    tol_out: float = 0.15  # car sizes outside the edge to enter
    tol_back: float = 0.15  # car sizes back inside the edge to leave
    min_out_s: float = 0.2
    min_back_s: float = 0.4
    min_valid_fraction: float = 0.8
    merge_gap_s: float = 0.0

    @classmethod
    def from_config(cls, cfg: dict) -> OfftrackParams:
        return cls(**{k: v for k, v in cfg.items() if k in cls.__dataclass_fields__})


@dataclass
class OfftrackCandidate:
    start_s: float
    end_s: float
    start_idx: int
    end_idx: int
    peak_s: float  # time of the largest distance outside
    peak_distance: float  # car sizes
    valid_fraction: float  # valid frames inside the candidate
    open_at_end: bool  # still off the road when the data ends

    def as_dict(self) -> dict:
        return asdict(self)


def signed_distance(point, polygons) -> float:
    """Distance (px) from ``point`` to the road made of ``polygons``: > 0 outside, < 0 inside."""
    if not polygons:
        return float("inf")
    p = (float(point[0]), float(point[1]))
    best = -np.inf
    for poly in polygons:
        q = np.asarray(poly, np.float32).reshape(-1, 1, 2)
        best = max(best, cv2.pointPolygonTest(q, p, True))  # > 0 inside
    return float(-best)


def detect_offtrack(
    t: np.ndarray, d: np.ndarray, valid: np.ndarray, p: OfftrackParams
) -> list[OfftrackCandidate]:
    t, d = np.asarray(t, float), np.asarray(d, float)
    ok = np.asarray(valid, bool) & np.isfinite(t) & ~np.isnan(d)
    n = len(t)
    cands: list[OfftrackCandidate] = []
    k = 0
    while k < n:
        if not (ok[k] and d[k] > p.tol_out):
            k += 1
            continue
        w_end = int(np.searchsorted(t, t[k] + p.min_out_s, side="right"))
        win = slice(k, max(w_end, k + 1))
        stays = d[win][ok[win]] > -p.tol_back
        if ok[win].mean() < p.min_valid_fraction or not stays.all():
            k += 1
            continue
        # off the road from k: find where it is back inside for min_back_s
        start, j, end = k, k, n - 1
        while j < n:
            if ok[j] and d[j] < -p.tol_back:
                b_end = int(np.searchsorted(t, t[j] + p.min_back_s, side="right"))
                back = slice(j, b_end)
                vb = ok[back]
                if b_end <= n and vb.any() and (d[back][vb] < -p.tol_back).all():
                    end = j - 1
                    break
            j += 1
        open_end = j >= n
        seg = np.arange(start, end + 1)
        seg_ok = seg[ok[seg]]
        peak = seg_ok[np.argmax(d[seg_ok])] if len(seg_ok) else start
        cands.append(
            OfftrackCandidate(
                float(t[start]),
                float(t[end]),
                int(start),
                int(end),
                float(t[peak]),
                float(d[peak]),
                float(ok[seg].mean()),
                bool(open_end),
            )
        )
        k = end + 1
    return merge_offtrack(cands, p.merge_gap_s, t, d, ok)


def merge_offtrack(cands, gap_s: float, t, d, ok) -> list[OfftrackCandidate]:
    out: list[OfftrackCandidate] = []
    for c in cands:
        if out and c.start_s - out[-1].end_s < gap_s:
            a = out[-1]
            seg = np.arange(a.start_idx, c.end_idx + 1)
            seg_ok = seg[ok[seg]]
            peak = seg_ok[np.argmax(d[seg_ok])] if len(seg_ok) else a.start_idx
            out[-1] = OfftrackCandidate(
                a.start_s,
                c.end_s,
                a.start_idx,
                c.end_idx,
                float(t[peak]),
                float(d[peak]),
                float(ok[seg].mean()),
                c.open_at_end,
            )
        else:
            out.append(c)
    return out
