"""Simulated reviewer: how many manual interventions does a real-footage front end need?

On real footage a reviewer looks at the tracker's output (``review_sheet.jpg``, every 0.5 s) and
fixes the first thing that is wrong. A box that is not on the car gets a re-init box. A stretch in
which the car is hidden but CSRT still reports a box gets a hidden span. Then the shot runs again.
This module replays that loop against a reference: check frames that say whether the car is
visible and, where a reviewer could draw it, its box. Front ends can then be compared by the
interventions they need instead of by eye. The reference decides where a re-init is possible (the
next box frame) and what counts as wrong, so a sparse reference undercounts. Compare front ends
on the same reference, never across references.

Judgement per check frame (``judge``):
  wrong_box        measured, but the box centre is more than ``max_centre_err`` x max(w, h) of the
                   reference box away from it, or its size sqrt(w h) differs by more than
                   ``max_size_ratio`` either way
  missed           the car is visible and boxed, but the pipeline has lost it (no measurement until
                   a re-init: a reviewer must step in)
  measured_hidden  the car is not visible, yet a box is measured, and the pipeline does not end
                   the track by itself within ``grace_s`` (a flag needs a few frames to fire)
A frame on which CSRT itself failed while the track goes on is not an error.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

Box = tuple[float, float, float, float]
TRACKING = 1  # pipeline.real.TRACKING (not imported: no evaluation -> pipeline dependency)


@dataclass
class Reference:
    visible: dict[int, bool]  # check frames: is the car visible (a partly visible car counts)?
    boxes: dict[int, Box] = field(default_factory=dict)  # frames where its box can be drawn

    def check_frames(self) -> list[int]:
        return sorted(set(self.visible) | set(self.boxes))

    def is_visible(self, f: int) -> bool | None:
        if f in self.boxes:
            return True
        return self.visible.get(f)


@dataclass
class ReviewParams:
    max_centre_err: float = 0.5  # x max(w, h) of the reference box
    max_size_ratio: float = 3.0  # sqrt(w h), either way
    grace_s: float = 0.2  # a hidden car may still be measured this long before the track ends
    max_rounds: int = 40


@dataclass
class Finding:
    frame: int
    kind: str  # wrong_box | missed | measured_hidden


def box_error(box, ref: Box) -> tuple[float, float]:
    """(centre distance / max(ref w, h), size ratio sqrt(w h) / sqrt(ref w h))."""
    bx, by, bw, bh = box
    rx, ry, rw, rh = ref
    d = math.hypot(bx + bw / 2 - rx - rw / 2, by + bh / 2 - ry - rh / 2)
    return d / max(rw, rh), math.sqrt(max(bw * bh, 1e-9) / (rw * rh))


def judge(fe: dict, ref: Reference, p: ReviewParams) -> list[Finding]:
    """Errors at the reference's check frames, in frame order (see the module docstring)."""
    out = []
    n = len(fe["t"])
    grace = int(round(p.grace_s * fe["fps"]))
    for f in ref.check_frames():
        if f >= n or f < fe["init_frame"]:
            continue
        vis = ref.is_visible(f)
        box = fe["boxes"][f]
        measured = bool(np.all(np.isfinite(box)))
        if vis is False and measured:
            if np.all(fe["state"][f + 1 : f + 1 + grace] == TRACKING):
                out.append(Finding(f, "measured_hidden"))
        elif vis and measured and f in ref.boxes:
            err, size = box_error(box, ref.boxes[f])
            if err > p.max_centre_err or not 1 / p.max_size_ratio <= size <= p.max_size_ratio:
                out.append(Finding(f, "wrong_box"))
        elif vis and not measured and fe["state"][f] != TRACKING and f in ref.boxes:
            out.append(Finding(f, "missed"))
    return out


def simulate(
    run: Callable[[dict[int, Box], list[tuple[int, int]]], dict],
    ref: Reference,
    p: ReviewParams | None = None,
) -> dict:
    """The review loop: run, fix the first error, run again, until no check frame is wrong.

    ``run(reinit_boxes, hidden_spans) -> front end``. A wrong or lost box is fixed with a re-init
    from the reference box at that frame; a measured hidden car with a hidden span from the error
    to the frame before the next check frame on which the car is visible. An error the loop
    cannot fix (the fix is already in place) is given up and reported. Returns the
    interventions, the given-up frames, the per-round log and the first and last front ends
    (``fe_unreviewed``, ``fe``).
    """
    p = p or ReviewParams()
    reinit: dict[int, Box] = {}
    hidden: list[tuple[int, int]] = []
    given_up: dict[int, str] = {}
    log, first = [], None
    frames = ref.check_frames()
    fe, rounds = None, 0
    for k in range(p.max_rounds):
        fe, rounds = run(dict(reinit), list(hidden)), k + 1
        first = first if first is not None else fe
        todo = [x for x in judge(fe, ref, p) if x.frame not in given_up]
        if not todo:
            break
        x = todo[0]
        if x.kind == "measured_hidden":
            nxt = [f for f in frames if f > x.frame and ref.is_visible(f)]
            span = (x.frame, (nxt[0] - 1) if nxt else len(fe["t"]) - 1)
            if span in hidden:
                given_up[x.frame] = x.kind
            else:
                hidden.append(span)
                log.append({"round": k, "frame": x.frame, "kind": x.kind, "hidden": span})
            continue
        if x.frame in reinit:  # wrong right after the reviewer's own box: cannot be fixed
            given_up[x.frame] = x.kind
            continue
        reinit[x.frame] = ref.boxes[x.frame]  # wrong / missed are judged on box frames only
        log.append({"round": k, "frame": x.frame, "kind": x.kind, "reinit_at": x.frame})
    return {
        "reinit_boxes": reinit,
        "hidden_spans": sorted(hidden),
        "interventions": len(reinit) + len(hidden),
        "given_up": given_up,
        "rounds": rounds,
        "log": log,
        "fe_unreviewed": first,
        "fe": fe,
    }


def span_agreement(flagged: np.ndarray, truth: np.ndarray, labelled: np.ndarray) -> dict:
    """Per-frame agreement of automatic "car not visible" with a reference, on labelled frames.

    ``flagged``/``truth``/``labelled``: bool per frame. Returns TP/FP/FN/TN, precision, recall."""
    f, g = flagged[labelled], truth[labelled]
    tp, fp = int(np.sum(f & g)), int(np.sum(f & ~g))
    fn, tn = int(np.sum(~f & g)), int(np.sum(~f & ~g))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else math.nan,
        "recall": tp / (tp + fn) if tp + fn else math.nan,
    }


def spans_of(mask: np.ndarray) -> list[tuple[int, int]]:
    """[(first, last)] of the runs of True."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    br = np.flatnonzero(np.diff(idx) > 1)
    starts, ends = np.r_[idx[0], idx[br + 1]], np.r_[idx[br], idx[-1]]
    return [(int(a), int(b)) for a, b in zip(starts, ends, strict=True)]


def eliminate(
    run: Callable[[dict[int, Box], list[tuple[int, int]]], dict],
    ref: Reference,
    reinit: dict[int, Box],
    hidden: list[tuple[int, int]],
    p: ReviewParams | None = None,
) -> dict:
    """Which of a reviewer's own interventions does a front end still need?

    Starting from all of them, drop one at a time (hidden spans first, then re-inits in frame
    order) and keep it dropped if the run has no error that the full set did not have."""
    p = p or ReviewParams()

    def errors(r, h) -> set[tuple[int, str]]:
        return {(x.frame, x.kind) for x in judge(run(dict(r), list(h)), ref, p)}

    base = errors(reinit, hidden)
    keep_r, keep_h = dict(reinit), [tuple(s) for s in hidden]
    dropped = []
    for span in list(keep_h):
        trial = [s for s in keep_h if s != span]
        if errors(keep_r, trial) <= base:
            keep_h, dropped = trial, dropped + [("hidden", list(span))]
    for f in sorted(reinit):
        trial = {k: v for k, v in keep_r.items() if k != f}
        if errors(trial, keep_h) <= base:
            keep_r, dropped = trial, dropped + [("reinit", int(f))]
    return {
        "needed_reinits": sorted(keep_r),
        "needed_hidden": [list(s) for s in keep_h],
        "needed": len(keep_r) + len(keep_h),
        "of": len(reinit) + len(hidden),
        "dropped": dropped,
        "errors_with_all": sorted(base),
    }
