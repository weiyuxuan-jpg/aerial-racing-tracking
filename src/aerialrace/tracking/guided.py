"""CSRT guided by the background's own motion, for real footage without ground truth.

CSRT learns the target at one scale and orientation and searches around its last box. Broadcast
helicopter cameras zoom and roll fast (solberg_crash: ~2.4x out, then ~6x in, within 13 s), and
broadcast graphics sit still while the scene moves under them. Stage A estimates the frame-to-frame
homography of the background H_{t<-t-1} anyway; its local scale and rotation at the box say how
the scene around the car changed:

  rescaling  the local scale and rotation of H_{t<-t-1} at the box are accumulated since CSRT's
             last start. Past ``max_scale_change`` (or ``max_rotation_deg``) CSRT restarts on its
             own box centre with the start size times the accumulated scale. These automatic
             re-inits are counted apart from a reviewer's. ``zoom="max_sv"`` takes the larger
             singular value of the local Jacobian: the area scale also shrinks when the ground
             foreshortens, and the car, a 3-D body, does not.
  refining   the background's scale is not the car's: in an oblique view a car that drives
             towards the camera grows against the ground it leaves (solberg_crash, frames
             30-130: area scale 0.25x, larger singular value 0.77x, the car about 1x). With
             ``refine_scale`` the restart size is the scale, between CSRT's own and the
             background's (widened by ``scale_margin``), at which the patch CSRT started from
             matches the frame best (normalised cross-correlation at equal patch size); below
             ``min_match_ncc`` the background's scale is kept.
  coasting   while CSRT reports failure (a fast camera swing blurs the car out of its search
             window), the box moves with the background plus the car's own last velocity, and
             CSRT restarts there every ``coast_restart_frames`` failures.
  overlays   static overlay boxes (logos, clocks) are painted flat in CSRT's input, so it cannot
             latch onto them (``TrackMonitor`` flags a box that still overlaps one).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from aerialrace.reference.ground_point import box_centre
from aerialrace.tracking.tracker import Box, CarTracker


@dataclass
class GuideParams:
    """Defaults = ``real.tracker`` in configs/default.yaml: rescaling, refinement and coasting
    off (they saved no intervention in scripts/eval_reinit.py), overlay painting on."""

    rescale: bool = False
    zoom: str = "max_sv"  # local scale of H_{t<-t-1}: "area" (sqrt det J) | "max_sv"
    max_scale_change: float = 0.15  # |accumulated scale - 1| since CSRT's last start
    max_rotation_deg: float | None = None  # accumulated roll since then (None = no trigger)
    fill_overlays: bool = True
    refine_scale: bool = False
    scale_margin: float = 1.25  # the scale search spans CSRT's and the background's, times this
    scale_steps: int = 9
    min_match_ncc: float = 0.4
    coast_restart_frames: int | None = None  # None: no restarts while CSRT fails
    coast_max_frames: int = 12

    @classmethod
    def from_config(cls, cfg: dict | None) -> GuideParams:
        cfg = cfg or {}
        return cls(**{k: v for k, v in cfg.items() if k in cls.__dataclass_fields__})


def local_affine(H: np.ndarray, p) -> tuple[np.ndarray, np.ndarray]:
    """Where ``H`` maps point ``p``, and the Jacobian (2 x 2) of the projective map there."""
    x, y = float(p[0]), float(p[1])
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    q = np.array([H[0, 0] * x + H[0, 1] * y + H[0, 2], H[1, 0] * x + H[1, 1] * y + H[1, 2]]) / w
    return q, (H[:2, :2] - np.outer(q, H[2, :2])) / w


def local_motion(H: np.ndarray, p, zoom: str = "area") -> tuple[np.ndarray, float, float]:
    """Where ``H`` maps point ``p``, and its local scale and rotation (deg) there.

    From the Jacobian J of the projective map at ``p``. ``zoom="area"``: scale = sqrt|det J|;
    ``"max_sv"``: its larger singular value, the stretch along the least foreshortened direction
    (a camera tilting towards the horizon compresses the ground one way only; the car, a 3-D
    body, does not shrink with it). Rotation = angle of J's rotation part (exact for a
    similarity, the mean rotation otherwise)."""
    q, J = local_affine(H, p)
    if zoom == "max_sv":
        scale = float(np.linalg.svd(J, compute_uv=False)[0])
    else:
        scale = math.sqrt(abs(float(np.linalg.det(J))))
    rot = math.degrees(math.atan2(J[1, 0] - J[0, 1], J[0, 0] + J[1, 1]))
    return q, scale, rot


def clip_box(box: Box, frame_size: tuple[int, int]) -> Box:
    """``box`` cut to a (width, height) frame (at least 2 x 2 px, inside it)."""
    x, y, w, h = box
    fw, fh = frame_size
    x0, y0 = min(max(x, 0.0), fw - 2.0), min(max(y, 0.0), fh - 2.0)
    x1, y1 = max(min(x + w, float(fw)), x0 + 2.0), max(min(y + h, float(fh)), y0 + 2.0)
    return (x0, y0, x1 - x0, y1 - y0)


def overlap_fraction(box: Box, others) -> float:
    """Largest fraction of ``box``'s area covered by one of ``others`` (0 if none)."""
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return 0.0
    best = 0.0
    for ox, oy, ow, oh in others:
        ix = max(0.0, min(x + w, ox + ow) - max(x, ox))
        iy = max(0.0, min(y + h, oy + oh) - max(y, oy))
        best = max(best, ix * iy / (w * h))
    return best


def fill_boxes(frame: np.ndarray, boxes) -> np.ndarray:
    """Copy of ``frame`` with each box painted in the median colour of a thin ring around it."""
    out = frame.copy()
    fh, fw = frame.shape[:2]
    for x, y, w, h in boxes:
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(fw, int(math.ceil(x + w))), min(fh, int(math.ceil(y + h)))
        if x1 <= x0 or y1 <= y0:
            continue
        r = 4
        ring = frame[max(0, y0 - r) : min(fh, y1 + r), max(0, x0 - r) : min(fw, x1 + r)]
        out[y0:y1, x0:x1] = np.median(ring.reshape(-1, frame.shape[2]), axis=0).astype(frame.dtype)
    return out


def grey_patch(frame: np.ndarray, box: Box, max_side: int = 64) -> tuple[np.ndarray, float]:
    """Grey patch of ``box``, at most ``max_side`` px on its longer side; and the shrink factor."""
    x, y, w, h = box
    k = min(1.0, max_side / max(w, h))
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    patch = cv2.getRectSubPix(
        gray, (max(int(round(w)), 2), max(int(round(h)), 2)), (x + w / 2, y + h / 2)
    )
    size = (max(int(round(w * k)), 4), max(int(round(h * k)), 4))
    return cv2.resize(patch, size, interpolation=cv2.INTER_AREA), k


def match_scale(
    gray: np.ndarray, template: np.ndarray, k: float, centre, scales, search: float = 0.5
) -> tuple[float, np.ndarray, float]:
    """Best scale of ``template`` (made at factor ``k`` of the image) around ``centre``.

    For each scale s the region (template size x s, plus ``search`` x that size on every side) is
    resized to the template's resolution and correlated with it, so every scale is scored on the
    same number of pixels. Returns (scale, matched centre in image px, NCC); NaN if none fits."""
    th, tw = template.shape[:2]
    best = (math.nan, np.asarray(centre, float), -math.inf)
    for s in scales:
        rw, rh = tw / k * s * (1 + 2 * search), th / k * s * (1 + 2 * search)
        if rw < 4 or rh < 4:
            continue
        region = cv2.getRectSubPix(
            gray, (int(round(rw)), int(round(rh))), tuple(map(float, centre))
        )
        f = k / s
        region = cv2.resize(region, (max(int(round(rw * f)), tw), max(int(round(rh * f)), th)))
        res = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score > best[2]:
            c = np.array(centre, float) - [rw / 2, rh / 2] + (np.array(loc) + [tw / 2, th / 2]) / f
            best = (float(s), c, float(score))
    return best


class GuidedTracker(CarTracker):
    """``CarTracker`` whose box follows the camera's zoom (and roll), with overlays painted out.

    Per frame: ``update`` (CSRT), then, once Stage A has H_{t<-t-1}, ``follow``. ``reinit``
    (a reviewer's box) and the automatic restarts both reset the accumulated motion; only the
    first counts in ``reinits``, the second in ``auto_reinits``.
    """

    def __init__(self, p: GuideParams | None = None, overlays=()):
        super().__init__()
        self.p = p or GuideParams()
        self.overlays = [tuple(float(v) for v in b) for b in overlays or ()]
        self.auto_reinits = 0
        self.centre: np.ndarray | None = None  # target centre in the latest frame
        self.scale, self.rot = 1.0, 0.0  # background scale / roll at the box since CSRT's start
        self.start_wh = (0.0, 0.0)
        self.velocity: np.ndarray | None = None  # the car's own motion, px per frame
        self.failed = 0  # CSRT failures in a row

    def _input(self, frame: np.ndarray) -> np.ndarray:
        if self.p.fill_overlays and self.overlays:
            return fill_boxes(frame, self.overlays)
        return frame

    def _start(self, frame: np.ndarray, box: Box) -> None:
        box = clip_box(box, (frame.shape[1], frame.shape[0]))
        super()._start(self._input(frame), box)
        self.start_wh = (box[2], box[3])
        self.scale, self.rot = 1.0, 0.0
        self.centre = box_centre(box)
        self.template, self.template_k = grey_patch(frame, box)

    def update(self, frame: np.ndarray) -> tuple[bool, Box]:
        return super().update(self._input(frame))

    def follow(
        self, frame: np.ndarray, H_cur_prev: np.ndarray | None, ok: bool, box: Box
    ) -> tuple[Box, bool]:
        """Account for the background motion H_{t<-t-1} (None = unknown) at frame t.

        ``ok``/``box``: this frame's CSRT output. Returns the box to use (rescaled when CSRT was
        restarted) and whether it was restarted. On failed frames the target centre coasts: it
        moves with the background plus the car's own last velocity, and every
        ``coast_restart_frames`` failures (up to ``coast_max_frames``) CSRT restarts there."""
        p = self.p
        moved = None
        if H_cur_prev is not None and self.centre is not None:
            moved, s, r = local_motion(H_cur_prev, self.centre, p.zoom)
            self.scale *= s
            self.rot += r
            if self.velocity is not None:
                a = math.radians(r)
                rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
                self.velocity = s * rot @ self.velocity
        if ok:
            c = box_centre(box)
            if moved is not None:
                v = c - moved  # the car's own motion this frame (px, against the background)
                fresh = self.velocity is None or self.failed
                self.velocity = v if fresh else 0.5 * self.velocity + 0.5 * v
            self.centre, self.failed = c, 0
        else:
            self.failed += 1
            if moved is not None:
                self.centre = moved + (self.velocity if self.velocity is not None else 0.0)
        coast = (
            not ok
            and p.coast_restart_frames
            and self.failed % p.coast_restart_frames == 0
            and self.failed <= p.coast_max_frames
            and moved is not None
        )
        rot_limit = p.max_rotation_deg
        rescale = (
            ok
            and p.rescale
            and (
                abs(math.log(self.scale)) > math.log1p(p.max_scale_change)
                or (rot_limit is not None and abs(self.rot) > rot_limit)
            )
        )
        if not (coast or rescale):
            return box, False
        scale = self._refined(frame, box) if rescale and p.refine_scale else self.scale
        w, h = self.start_wh[0] * scale, self.start_wh[1] * scale
        fh, fw = frame.shape[:2]
        if not (np.all(np.isfinite(self.centre)) and 2 <= w <= fw / 2 and 2 <= h <= fh / 2):
            return box, False  # implausible: keep CSRT as it is
        cx, cy = self.centre
        new = clip_box((cx - w / 2, cy - h / 2, w, h), (fw, fh))
        state = (self._tracker, self.start_wh, self.scale, self.rot, self.centre, self.failed)
        try:
            self._start(frame, new)
        except cv2.error:  # CSRT cannot start on this box (too close to the edge): carry on
            (self._tracker, self.start_wh, self.scale, self.rot, self.centre, self.failed) = state
            return box, False
        self.failed = state[-1]
        self.auto_reinits += 1
        return new, True

    def _refined(self, frame: np.ndarray, box: Box) -> float:
        """The scale since CSRT's start at which its start patch matches the frame best."""
        own = math.sqrt(box[2] * box[3] / (self.start_wh[0] * self.start_wh[1]))
        lo = min(own, self.scale) / self.p.scale_margin
        hi = max(own, self.scale) * self.p.scale_margin
        scales = np.exp(np.linspace(math.log(lo), math.log(hi), self.p.scale_steps))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        s, _, score = match_scale(gray, self.template, self.template_k, self.centre, scales)
        self.last_match = (s, score, own, self.scale)
        return s if math.isfinite(s) and score >= self.p.min_match_ncc else self.scale
