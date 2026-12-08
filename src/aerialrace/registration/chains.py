"""C1 / C2 / C3 composition of camera motion into reference keyframe r = frame 0 (proposal 5.3.4).

  C1  frame-to-frame chaining   H_{r<-t} = H_{r<-t-1} . H_{t-1<-t}
  C2  keyframe chaining         H_{r<-t} = H_{r<-k} . H_{k<-t},  H_{r<-k} = H_{r<-k-1} . H_{k-1<-k}
  C3  anchored registration     H_{r<-t} = H_{r<-k} . H_{k<-t},  H_{r<-k} registered directly to r

C2 and C3 share the direct frame -> keyframe registration H_{k<-t}; they differ only in how the
keyframe reaches the reference. A keyframe whose direct registration to r fails its quality checks
is unanchored, and C3 is undefined (None) until the next anchored keyframe.

Keyframes come every ``keyframe_interval_s``. Optionally (``keyframe_max_zoom``,
``keyframe_max_rotation_deg``, ``keyframe_min_overlap``; null = off) a frame also becomes the next
keyframe as soon as its motion from the current keyframe, H_{k<-t}, exceeds a zoom (|log| of the
local scale at the frame centre), a rotation, or leaves less than a fraction of the keyframe
covered: on a fast zoom or orbit the frame -> keyframe registration would otherwise fail long
before the interval is over.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .direct import DirectRegistrar, DirectResult
from .features import prepare_gray
from .frame2frame import FrameToFrameRegistrar, PairResult
from .homography import describe, local_scale

CONDITIONS = ("C1", "C2", "C3")


def _norm(H: np.ndarray) -> np.ndarray:
    return H / H[2, 2]


def keyframe_due(
    H_kt: np.ndarray,
    size: tuple[int, int],
    overlap: float,
    max_zoom: float | None = None,
    max_rotation_deg: float | None = None,
    min_overlap: float | None = None,
) -> str:
    """Why frame t should become a keyframe ("zoom", "rotation", "overlap"), or "" if it need not.

    ``H_kt`` = H_{k<-t} (full-res px), ``size`` = (w, h); ``overlap`` = the fraction of the
    keyframe covered by frame t (``DirectResult.overlap``). Zoom is |log local scale| at the
    frame centre; None disables a check."""
    centre = (size[0] / 2, size[1] / 2)
    if max_zoom is not None and abs(np.log(local_scale(H_kt, centre))) > np.log1p(max_zoom):
        return "zoom"
    rotation = abs(describe(H_kt, size)["rotation_deg"])
    if max_rotation_deg is not None and rotation > max_rotation_deg:
        return "rotation"
    if min_overlap is not None and overlap < min_overlap:
        return "overlap"
    return ""


@dataclass
class ChainStep:
    idx: int
    H: dict[str, np.ndarray | None]  # condition -> H_{r<-t}; None when C3 is unanchored
    keyframe: int  # index of the keyframe this frame is registered to
    is_keyframe: bool
    pair: PairResult | None  # frame-to-frame (C1); None on frame 0
    to_key: DirectResult | None  # frame -> keyframe (C2, C3); None on frame 0
    anchor: DirectResult | None  # keyframe -> reference (C3); only on new keyframes
    anchored: bool
    key_reason: str = ""  # why this frame became a keyframe: interval, zoom, rotation, overlap


class ChainedRegistrar:
    """Runs C1, C2 and C3 side by side in a single pass over a shot."""

    def __init__(self, reg_cfg: dict, fps: float):
        self.cfg = reg_cfg
        self.s = reg_cfg["work_scale"]
        self.key_every = max(1, round(reg_cfg["keyframe_interval_s"] * fps))
        self.adaptive = {
            "max_zoom": reg_cfg.get("keyframe_max_zoom"),
            "max_rotation_deg": reg_cfg.get("keyframe_max_rotation_deg"),
            "min_overlap": reg_cfg.get("keyframe_min_overlap"),
        }
        self.f2f = FrameToFrameRegistrar(reg_cfg)
        self.direct = DirectRegistrar(reg_cfg)

    def start(self, frame: np.ndarray, mask: np.ndarray | None = None) -> ChainStep:
        """``mask``: full-res uint8, nonzero = static background (excludes overlays, the car)."""
        self.f2f.start(frame, mask)
        self.ref_gray = self.key_gray = prepare_gray(frame, self.s)
        self.ref_mask = self.key_mask = mask
        self.idx = self.key_idx = 0
        eye = np.eye(3)
        self.H1, self.H_rk_C2, self.H_rk_C3, self.H_kt = eye, eye, eye, eye
        self.anchored = True
        H = {c: eye.copy() for c in CONDITIONS}
        return ChainStep(0, H, 0, True, None, None, None, True, "interval")

    def step(self, frame: np.ndarray, mask: np.ndarray | None = None) -> ChainStep:
        self.idx += 1
        gray = prepare_gray(frame, self.s)

        pair = self.f2f.step(frame, mask)
        self.H1 = _norm(self.H1 @ pair.H)

        # Frame -> current keyframe, predicted by extending the previous H_{k<-t-1} by one step.
        H_kt_pred = _norm(self.H_kt @ pair.H)
        to_key = self.direct.register(self.key_gray, gray, H_kt_pred, self.key_mask)
        self.H_kt = to_key.H if to_key.valid else H_kt_pred

        H2 = _norm(self.H_rk_C2 @ self.H_kt)
        H3 = _norm(self.H_rk_C3 @ self.H_kt) if self.anchored else None
        anchor = None
        # without the adaptive checks this is idx % key_every == 0 (keyframes on a fixed grid)
        reason = "interval" if self.idx - self.key_idx >= self.key_every else ""
        if not reason and any(v is not None for v in self.adaptive.values()):
            size = (frame.shape[1], frame.shape[0])
            reason = keyframe_due(self.H_kt, size, to_key.overlap, **self.adaptive)
        is_key = bool(reason)
        if is_key:
            # This frame becomes keyframe k': C2 keeps the chained H_{r<-k'} = H_{r<-k} . H_{k<-k'},
            # C3 re-registers k' directly to the reference (seeded by the best prediction we have).
            self.H_rk_C2 = H2
            anchor = self.direct.register(
                self.ref_gray, gray, H3 if H3 is not None else H2, self.ref_mask
            )
            self.anchored = anchor.valid
            self.H_rk_C3 = anchor.H if self.anchored else None
            H3 = self.H_rk_C3
            self.key_gray, self.key_mask, self.key_idx = gray, mask, self.idx
            self.H_kt = np.eye(3)

        H = {"C1": self.H1, "C2": H2, "C3": H3}
        return ChainStep(
            self.idx, H, self.key_idx, is_key, pair, to_key, anchor, H3 is not None, reason
        )
