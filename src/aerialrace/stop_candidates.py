"""Candidate real stops for a person to confirm (task 0-3; protocol section 8).

Input: car boxes on sampled frames of one shot (reviewed annotation boxes, or a detector) and
the camera motion between consecutive samples, H_{k+1<-k}. A car that stays at the same place
on the ground (its box centre carried by H lands on a box of similar size, and the two patches
look alike: in a dense pack another car often takes the same place one sample later) for at
least ``min_stop_s`` forms a stationary episode. At each end the episode says what the evidence
is:

- start: ``moved_in`` (a box was near the place just before, farther than the stationary
  radius: the car drove there), ``appeared`` (the place was in view and empty just before),
  ``entered_view`` (the place was outside the previous frame), ``from_first_sample``;
- end: ``moved_away``, ``vanished``, ``left_view``, ``to_last_sample``.

Episodes are candidates, not stops: a parked or crashed car, a car on the grid or in the pit
lane, a slow corner sampled twice at the same place, or a static false detection all look the
same here. A person decides (scripts/confirm_stops.py). Times are those of the samples (up to
one sample interval off); refine them before an RQ3 timing evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Box = tuple[float, float, float, float]  # x, y, w, h (full-resolution px)


@dataclass
class Sample:
    frame: int
    t: float
    size: tuple[int, int]  # (w, h)
    boxes: list[Box] = field(default_factory=list)


@dataclass
class Episode:
    first: int  # sample index
    last: int
    boxes: list[int | None]  # box index in each sample first..last (None: a bridged gap)
    start: str = ""
    end: str = ""
    speed_before: float | None = None  # car sizes / s of the nearby box just before
    speed_after: float | None = None


def centre(b: Box) -> np.ndarray:
    return np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])


def car_size(b: Box) -> float:
    return float(np.sqrt(max(b[2], 1.0) * max(b[3], 1.0)))


def carry(H: np.ndarray, p) -> np.ndarray:
    q = H @ np.array([p[0], p[1], 1.0])
    return q[:2] / q[2]


def _inside(p, size, margin: float = 0.0) -> bool:
    return margin <= p[0] < size[0] - margin and margin <= p[1] < size[1] - margin


def static_links(
    a: Sample,
    b: Sample,
    H_ba: np.ndarray | None,
    radius: float = 0.4,
    max_ratio: float = 1.8,
    accept=None,
) -> dict[int, int]:
    """Box i of ``a`` -> box j of ``b`` for cars that stayed put: i's centre carried by H_{b<-a}
    lands within ``radius`` car sizes of j's centre, their sizes differ less than ``max_ratio``
    and ``accept(i, j)`` (e.g. the patches look alike) holds; one-to-one, nearest pairs first."""
    if H_ba is None:
        return {}
    pairs = []
    for i, bi in enumerate(a.boxes):
        p, s = carry(H_ba, centre(bi)), car_size(bi)
        for j, bj in enumerate(b.boxes):
            sj = car_size(bj)
            if max(s, sj) / min(s, sj) > max_ratio:
                continue
            d = float(np.linalg.norm(p - centre(bj)))
            if d <= radius * max(s, sj) and (accept is None or accept(i, j)):
                pairs.append((d, i, j))
    out, used = {}, set()
    for _, i, j in sorted(pairs):
        if i not in out and j not in used:
            out[i] = j
            used.add(j)
    return out


def _nearest(boxes: list[Box], p, within: float) -> tuple[int | None, float]:
    best, dist = None, np.inf
    for j, b in enumerate(boxes):
        d = float(np.linalg.norm(centre(b) - p))
        if d < dist:
            best, dist = j, d
    return (best, dist) if dist <= within else (None, np.inf)


def episodes(
    samples: list[Sample],
    homs: list[np.ndarray | None],
    min_stop_s: float = 1.0,
    radius: float = 0.4,
    near: float = 10.0,
    same=None,
    max_gap: int = 1,
) -> list[Episode]:
    """Stationary episodes of at least ``min_stop_s``; ``homs[k]`` = H_{k+1<-k} (None: unknown,
    no link across it). ``near``: car sizes within which a box just before / after counts as the
    same car moving in / away (10: a race car covers several car lengths between samples).
    ``same(k, i, j)``: box i of sample k and box j of sample k+1 look like the same car (None:
    not checked). ``max_gap``: missed samples bridged inside one stop (``merge_gaps``)."""
    n = len(samples)
    links = [
        static_links(samples[k], samples[k + 1], homs[k], radius,
                     accept=None if same is None else (lambda i, j, k=k: same(k, i, j)))
        for k in range(n - 1)
    ]  # fmt: skip
    has_prev = [set() for _ in range(n)]
    for k, lk in enumerate(links):
        has_prev[k + 1].update(lk.values())
    out = []
    for k in range(n):
        for i in range(len(samples[k].boxes)):
            if i in has_prev[k]:
                continue  # not the start of a chain
            chain, kk, ii = [i], k, i
            while kk < n - 1 and ii in links[kk]:
                ii = links[kk][ii]
                chain.append(ii)
                kk += 1
            out.append(Episode(k, kk, chain))
    out = merge_gaps(out, samples, homs, radius, max_gap)
    out = [e for e in out if samples[e.last].t - samples[e.first].t + 1e-9 >= min_stop_s]
    for ep in out:
        _evidence(ep, samples, homs, near)
    return sorted(out, key=lambda e: (samples[e.first].t, e.boxes[0]))


def merge_gaps(eps: list[Episode], samples, homs, radius: float, max_gap: int) -> list[Episode]:
    """Join two stationary runs at the same place with at most ``max_gap`` samples between them
    (a box missed once must not split one stop into two). Only runs of two or more samples are
    joined: their links already passed the same-car test, while two single boxes at one place
    are often two cars of a pack."""
    single = [e for e in eps if e.last == e.first]
    eps = sorted((e for e in eps if e.last > e.first), key=lambda e: e.first)
    used, out = set(), []
    for a_i, a in enumerate(eps):
        if a_i in used:
            continue
        cur = a
        while True:
            nxt = None
            for b_i, b in enumerate(eps):
                gap = b.first - cur.last - 1
                if b_i in used or b is cur or not 0 < gap <= max_gap:
                    continue
                H = np.eye(3)
                for k in range(cur.last, b.first):
                    if homs[k] is None:
                        H = None
                        break
                    H = homs[k] @ H
                if H is None:
                    continue
                ba, bb = samples[cur.last].boxes[cur.boxes[-1]], samples[b.first].boxes[b.boxes[0]]
                d = float(np.linalg.norm(carry(H, centre(ba)) - centre(bb)))
                if d <= radius * max(car_size(ba), car_size(bb)):
                    nxt = b_i
                    break
            if nxt is None:
                break
            b = eps[nxt]
            used.add(nxt)
            cur = Episode(
                cur.first, b.last, cur.boxes + [None] * (b.first - cur.last - 1) + b.boxes
            )
        out.append(cur)
    return out + single


def _evidence(ep: Episode, samples: list[Sample], homs, near: float) -> None:
    first, last = samples[ep.first], samples[ep.last]
    b0, b1 = first.boxes[ep.boxes[0]], last.boxes[ep.boxes[-1]]
    if ep.first == 0:
        ep.start = "from_first_sample"
    elif homs[ep.first - 1] is None:
        ep.start = "unknown"
    else:
        prev = samples[ep.first - 1]
        p = carry(np.linalg.inv(homs[ep.first - 1]), centre(b0))  # the place, in the previous
        if not _inside(p, prev.size):
            ep.start = "entered_view"
        else:
            j, d = _nearest(prev.boxes, p, near * car_size(b0))
            ep.start = "moved_in" if j is not None else "appeared"
            if j is not None:
                ep.speed_before = round(d / car_size(b0) / max(first.t - prev.t, 1e-6), 2)
    if ep.last == len(samples) - 1:
        ep.end = "to_last_sample"
    elif homs[ep.last] is None:
        ep.end = "unknown"
    else:
        nxt = samples[ep.last + 1]
        p = carry(homs[ep.last], centre(b1))
        if not _inside(p, nxt.size):
            ep.end = "left_view"
        else:
            j, d = _nearest(nxt.boxes, p, near * car_size(b1))
            ep.end = "moved_away" if j is not None else "vanished"
            if j is not None:
                ep.speed_after = round(d / car_size(b1) / max(nxt.t - last.t, 1e-6), 2)


def rank(ep: Episode) -> int:
    """Order for review: a car seen arriving first, one stationary from the first sample last."""
    return {"moved_in": 0, "appeared": 1, "entered_view": 2, "unknown": 3,
            "from_first_sample": 4}.get(ep.start, 5)  # fmt: skip
