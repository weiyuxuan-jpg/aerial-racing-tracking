"""Automatic re-acquisition of the target after a hard loss, for real footage without ground truth.

A hard monitor flag (``monitor.HARD``: CSRT failing too long, a lock-on onto scenery, an
occlusion, a broadcast graphic) or a reviewer's hidden span ends the track in
``pipeline.real.run_real_front_end``; without this module only a reviewer's re-init box resumes
it. On solberg_crash three of the remaining re-inits are the car coming back by itself: after a
fast camera swing, behind vegetation and under a tree. While the track is lost, this module looks
for the car and resumes only once a candidate has moved like a car for a few frames.

Prior. The last good box before the loss onset (frames the monitor withdrew do not count) is
carried into each new frame by the background's homography H_{t<-t-1}, plus the car's own
velocity against the background just before the loss (a constant-velocity fit over
``velocity_window_s``, mapped through the local Jacobian of each step); its size follows the
background's zoom at the box (larger singular value, as in ``tracking.guided``). Candidates must
lie within ``radius`` + ``radius_growth`` x (seconds lost) expected car sizes of it (template
matches: ``template_radius_growth``). After a long gap the prior is poor (solberg_crash: 1.5 and
3.7 car sizes off after 1.7 s behind vegetation and 0.4 s under a tree), so the motion search
covers most of the frame.

Candidates, per lost frame (``sources``):
  template  the grey patch of the last good box, matched at ``template_scales`` x the expected
            size (normalised cross-correlation >= ``min_template_ncc``). Finds the car when it
            looks as it did before the loss (a camera swing, a short occlusion).
  motion    motion-compensated frame differencing: frame t against frames t-k and t-2k
            (k = ``diff_gap``), each warped into frame t by the background's homographies. The
            per-pixel minimum of the two Lab colour differences is high where something at t
            moved against the background (the minimum suppresses where it was at t-k and t-2k).
            Static overlays are masked in every frame. Pixels above ``diff_factor`` x the median
            difference (at least ``diff_min``) form blobs; a blob's box comes from the moments of
            its strong part (difference above ``core_factor`` x that threshold), so the shaken
            vegetation trailing a car counts less. Finds the car when it comes back looking
            different (larger, oblique, partly covered), as long as it moves.
Boxes from ``min_size`` to ``max_size`` x the expected car size count.

Confirmation. Each candidate gets a probe: its own CSRT (overlays painted out) started on the
candidate box, at most ``max_probes`` at a time, never on a box a probe just failed on. A probe
dies when CSRT fails, when its box reaches the frame edge or a static overlay, after
``max_probe_frames``, when its speed against the background is below ``min_speed`` car
sizes/s on more than one of ``confirm_frames`` updates (a box on static scenery moves with the
background, and one that sits still and then jumps is not a moving car; after two updates
already if both are below half of it), or when fewer than ``min_foreground`` of its pixels
have colours more typical of the target than of a ring around the box
(``foreground_fraction``, median over its updates): vegetation that hides a moving car shakes
like a car moves, but looks like the vegetation around it. A probe that passes resumes the
track, unless another probe that is still moving fast enough and looks right carries more
motion energy (difference above the strong threshold per box pixel, averaged over its updates):
the strongest moving object wins, not the first (leaves dragged along by the car move too), and
a tight box beats a loose one around the same car. The probe's boxes since its start become
measurements: the decision comes ``confirm_frames`` frames late, and the front end runs offline.
The probe's speeds go to the front end with the resume, so that the monitor's lock-on check
fires if the box stops moving right after the resume. A probe box smaller than the car would
read every speed and deceleration too high (the lock-on check would fire at a hard stop), so
candidates must be at least ``min_size`` x the expected size.

The target's colours (``appearance``, the monitor's recent appearance at the loss) are kept
across an automatic resume until the resumed track has lasted ``relearn_s``: a few resumed boxes
(loose, blurred) would otherwise teach it the colours of the scenery around the car.

Never re-acquired: a car that is stationary when it reappears, anything after ``max_lost_s``,
anything without a good box before the loss (no prior). Every resume is counted by the front
end (``reacquired``), apart from a reviewer's re-inits.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from aerialrace.reference.ground_point import box_centre
from aerialrace.registration.homography import apply
from aerialrace.tracking.guided import clip_box, fill_boxes, local_affine, overlap_fraction
from aerialrace.tracking.monitor import at_border
from aerialrace.tracking.tracker import Box, iou

SOURCES = ("template", "motion")


@dataclass
class ReacquireParams:
    """Defaults = ``real.reacquire`` in configs/default.yaml (on/off is the caller's choice)."""

    enabled: bool = True
    after: tuple[str, ...] = ("csrt_fail", "parked", "occluded", "on_overlay", "hidden")
    sources: tuple[str, ...] = SOURCES
    max_lost_s: float = 4.0  # search this long after the last good frame
    work_width: int = 960  # differencing / template matching at this frame width (px)
    velocity_window_s: float = 0.3
    radius: float = 2.0  # expected car sizes around the prior, at the loss
    radius_growth: float = 12.0  # + car sizes per second lost
    template_radius_growth: float = 4.0  # template matches: a tighter radius (same look)
    template_scales: tuple[float, float] = (0.6, 2.0)  # x the expected size
    template_steps: int = 7
    min_template_ncc: float = 0.6
    diff_gap: int = 3  # frames: differences against t-k and t-2k
    diff_factor: float = 4.0
    diff_min: float = 12.0  # Lab units (OpenCV 8-bit Lab)
    core_factor: float = 2.0
    min_size: float = 0.85  # candidate size sqrt(w h) vs the expected car size
    max_size: float = 3.5
    max_probes: int = 5
    confirm_frames: int = 4
    min_speed: float = 1.5  # car sizes/s against the background (= real.monitor.moving_speed)
    min_foreground: float | None = 0.2  # box share with target-like colours (None = no check)
    ring: float = 0.5  # surroundings: a ring this many box sizes wide around the box
    relearn_s: float = 1.0  # a resumed track's colours replace the target's only after this
    max_probe_frames: int = 12
    blacklist_s: float = 0.5  # no new probe on a failed probe's box for this long
    border_margin_px: float = 3.0
    max_overlay_overlap: float = 0.3

    @classmethod
    def from_config(cls, cfg: dict | None) -> ReacquireParams:
        cfg = {k: v for k, v in (cfg or {}).items() if k in cls.__dataclass_fields__}
        for k in ("after", "sources", "template_scales"):
            if k in cfg:
                cfg[k] = tuple(cfg[k])
        unknown = set(cfg.get("sources", ())) - set(SOURCES)
        if unknown:
            raise ValueError(f"reacquire sources must be among {SOURCES}, got {sorted(unknown)}")
        return cls(**cfg)


@dataclass
class Candidate:
    box: Box  # full-resolution px
    score: float  # motion energy, or NCC for a template match
    source: str


@dataclass
class Resume:
    """A confirmed probe: its boxes from its first frame to the frame of the decision, and its
    speeds against the background in car sizes of its last box (the size the track resumes
    with)."""

    frames: list[int]
    boxes: list[Box]
    source: str
    speeds: list[tuple[int, float]]  # (frame, car sizes/s against the background)


@dataclass
class _Good:
    i: int
    t: float
    centre: np.ndarray  # carried into the latest frame
    size: float  # sqrt(w h), times the background's zoom since
    wh: tuple[float, float]  # box size at its own frame
    patch: np.ndarray  # grey patch of the box at the work scale


@dataclass
class _Probe:
    tracker: cv2.Tracker
    source: str
    frames: list[int]
    boxes: list[Box]
    speeds: list[float] = field(default_factory=list)
    speed_frames: list[int] = field(default_factory=list)
    energies: list[float] = field(default_factory=list)
    fg: list[float] = field(default_factory=list)  # foreground fractions

    @property
    def box(self) -> Box:
        return self.boxes[-1]

    def mean_energy(self) -> float:
        return float(np.mean(self.energies)) if self.energies else 0.0

    def looks(self, p: ReacquireParams) -> bool:
        """Enough target-like colours so far (median over the last ``confirm_frames`` + 1)."""
        f = [x for x in self.fg[-p.confirm_frames - 1 :] if np.isfinite(x)]
        return p.min_foreground is None or not f or float(np.median(f)) >= p.min_foreground

    def moving(self, p: ReacquireParams) -> bool:
        """Fast enough so far: of the last ``confirm_frames`` speeds, at most one below
        ``min_speed`` (none while there are fewer than three). A box that sits still and then
        jumps is not a moving car."""
        s = self.speeds[-p.confirm_frames :]
        slow = sum(v < p.min_speed for v in s)
        return bool(s) and slow <= (1 if len(s) >= 3 else 0)


class Reacquirer:
    """Per frame ``observe`` (always), ``lose`` at a hard loss, ``step`` while lost; ``cancel``
    when a reviewer takes over. ``step`` returns a ``Resume`` once a probe is confirmed."""

    def __init__(self, p: ReacquireParams, frame_size: tuple[int, int], fps: float, overlays=()):
        self.p, self.fps = p, fps
        self.size = (int(frame_size[0]), int(frame_size[1]))
        self.overlays = [tuple(float(v) for v in b) for b in overlays or ()]
        self.f = min(1.0, p.work_width / self.size[0])
        self.work = (
            max(int(round(self.size[0] * self.f)), 8),
            max(int(round(self.size[1] * self.f)), 8),
        )
        self.S = np.diag([self.f, self.f, 1.0])  # full -> work px
        self.valid = np.full(self.work[::-1], 255, np.uint8)  # static overlays masked
        for x, y, w, h in self.overlays:
            x0, y0 = max(0, int(x * self.f)), max(0, int(y * self.f))
            x1, y1 = int(math.ceil((x + w) * self.f)), int(math.ceil((y + h) * self.f))
            self.valid[y0:y1, x0:x1] = 0
        k = p.diff_gap
        self.frames: deque[np.ndarray] = deque(maxlen=2 * k + 1)  # work-scale BGR
        self.steps: deque[np.ndarray] = deque(maxlen=2 * k)  # work-scale H_{t<-t-1}
        self.good: deque[_Good] = deque()
        self.searching = False
        self.probes: list[_Probe] = []
        self.blacklist: list[tuple[Box, int]] = []  # (box carried into the latest frame, until)
        self.log: list[dict] = []  # per lost frame: candidates and probes (diagnostics)
        self.prior: np.ndarray | None = None
        self.velocity = np.zeros(2)  # car's own motion, px per frame
        self.expected = math.nan  # car size sqrt(w h), px
        self.template: _Good | None = None
        self.t_good = math.nan
        self.appearance: np.ndarray | None = None
        self.t_resumed = -math.inf  # time of the last automatic resume

    # ------------------------------------------------------------ every frame

    def observe(self, i: int, t: float, frame: np.ndarray, H_cur_prev, box: Box | None) -> None:
        """Frame ``i`` (after Stage A): buffer it, carry the history, prior, probes' blacklist
        by H_{t<-t-1} (None = unknown: the history restarts), and remember ``box`` if it is a
        good measurement of the target."""
        small = cv2.resize(frame, self.work, interpolation=cv2.INTER_AREA)
        if H_cur_prev is None:
            self.frames.clear()
            self.steps.clear()
            self.good.clear()
            self.blacklist = []
            if self.searching:  # the prior cannot be carried: give up this search
                self.cancel()
        else:
            if self.frames:
                self.steps.append(self.S @ H_cur_prev @ np.linalg.inv(self.S))
            for g in self.good:
                g.centre, s = _carry(H_cur_prev, g.centre)
                g.size *= s
            if self.searching:
                q, J = local_affine(H_cur_prev, self.prior)
                self.velocity = J @ self.velocity
                self.prior = q + self.velocity
                self.expected *= _max_sv(J)
            self.blacklist = [
                (_carry_box(H_cur_prev, b), until) for b, until in self.blacklist if until >= i
            ]
        self.frames.append(small)
        if box is not None and np.all(np.isfinite(box)):
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            x, y, w, h = box
            patch = cv2.getRectSubPix(
                gray,
                (max(int(round(w * self.f)), 4), max(int(round(h * self.f)), 4)),
                ((x + w / 2) * self.f, (y + h / 2) * self.f),
            )
            self.good.append(_Good(i, t, box_centre(box), math.sqrt(w * h), (w, h), patch))
        while self.good and self.good[0].t < t - 2.0:
            self.good.popleft()

    # ------------------------------------------------------------ search

    def lose(self, i: int, t: float, onset: int, appearance: np.ndarray | None = None) -> bool:
        """Start searching at frame ``i``: the track was good up to frame ``onset`` - 1.
        ``appearance``: the target's recent colour histogram (``TrackMonitor.recent``). It
        replaces the one from before the last automatic resume only if the track lasted
        ``relearn_s`` since: the colours of a few resumed boxes are not yet the car's.
        Returns whether a search started (it needs a good box before the onset)."""
        keep = [g for g in self.good if g.i < onset]
        self.cancel()
        if not keep:
            return False
        last = keep[-1]
        recent = [g for g in keep if g.t >= last.t - self.p.velocity_window_s - 1e-9]
        v = np.zeros(2)
        if len(recent) >= 2:
            ts = np.array([g.t for g in recent]) - last.t
            A = np.stack([np.ones(len(ts)), ts], axis=1)
            coef, *_ = np.linalg.lstsq(A, np.array([g.centre for g in recent]), rcond=None)
            v = coef[1]  # px/s in the latest frame's axes
        self.velocity = v / self.fps
        self.prior = last.centre + v * (t - last.t)
        self.expected = last.size
        self.template, self.t_good = last, last.t
        if self.appearance is None or last.t - self.t_resumed >= self.p.relearn_s:
            self.appearance = appearance
        self.searching = True
        return True

    def cancel(self, reviewer: bool = False) -> None:
        """Stop searching (``reviewer``: a reviewer's box restarts the track: its colours count)."""
        self.searching = False
        self.probes = []
        self.blacklist = []
        if reviewer:
            self.t_resumed = -math.inf

    def drop_probes(self) -> None:
        """Pause: forget the probes (the search, its prior and its clock go on)."""
        self.probes = []

    def radius_px(self, t: float, growth: float | None = None) -> float:
        p = self.p
        g = p.radius_growth if growth is None else growth
        return (p.radius + g * max(t - self.t_good, 0.0)) * self.expected

    def step(self, i: int, t: float, frame: np.ndarray, H_cur_prev) -> Resume | None:
        """One lost frame (after ``observe``): update the probes, maybe resume, start new ones."""
        p = self.p
        if not self.searching:
            return None
        if t - self.t_good > p.max_lost_s or not np.isfinite(self.expected):
            self.cancel()
            return None
        m, thr = self.motion_map() if "motion" in p.sources else (None, math.nan)
        csrt_in = fill_boxes(frame, self.overlays) if self.overlays else frame
        entry = {"frame": i, "candidates": [], "probes": []}
        for pr in list(self.probes):
            why = self._update(pr, i, frame, csrt_in, H_cur_prev, m, thr)
            entry["probes"].append(
                {
                    "start": pr.frames[0],
                    "box": _r(pr.box),
                    "speed": _r(pr.speeds[-1:]),
                    "energy": round(pr.mean_energy(), 2),
                    "foreground": _r(pr.fg[-1:]),
                    "died": why,
                }
            )
            if why:
                self.probes.remove(pr)
                self.blacklist.append((pr.box, i + int(round(p.blacklist_s * self.fps))))
        won = self._winner()
        if won is not None:
            self.log.append(entry | {"resumed": won.frames[0]})
            self.cancel()
            self.t_resumed = t
            size = math.sqrt(won.box[2] * won.box[3])
            sizes = {f: math.sqrt(b[2] * b[3]) for f, b in zip(won.frames, won.boxes, strict=True)}
            speeds = [
                (f, v * sizes[f] / size) for f, v in zip(won.speed_frames, won.speeds, strict=True)
            ]
            return Resume(list(won.frames), list(won.boxes), won.source, speeds)
        cands = self.candidates(t, m, thr)
        entry["candidates"] = [
            {"box": _r(c.box), "score": round(c.score, 2), "source": c.source} for c in cands[:5]
        ]
        for c in cands:
            if len(self.probes) >= p.max_probes:
                break
            if any(iou(c.box, pr.box) >= 0.4 for pr in self.probes):
                continue
            if any(iou(c.box, b) >= 0.5 for b, _ in self.blacklist):
                continue
            tracker = cv2.TrackerCSRT.create()
            x, y, w, h = (int(round(v)) for v in c.box)
            try:
                tracker.init(csrt_in, (x, y, max(w, 2), max(h, 2)))
            except cv2.error:
                continue
            pr = _Probe(tracker, c.source, [i], [c.box])
            pr.energies.append(self.energy(c.box, m, thr))
            pr.fg.append(self.foreground(frame, c.box))
            self.probes.append(pr)
        self.log.append(entry)
        return None

    def _update(self, pr: _Probe, i: int, frame, csrt_in, H_cur_prev, m, thr) -> str | None:
        """Advance one probe; returns why it died (None = alive)."""
        p = self.p
        ok, raw = pr.tracker.update(csrt_in)
        box = tuple(float(v) for v in raw)
        if not ok or box[2] < 2 or box[3] < 2:
            return "csrt_fail"
        if at_border(box, self.size, p.border_margin_px):
            return "at_border"
        if self.overlays and overlap_fraction(box, self.overlays) > p.max_overlay_overlap:
            return "on_overlay"
        if H_cur_prev is not None:
            moved = apply(H_cur_prev, box_centre(pr.box).reshape(1, 2))[0]
            d = float(np.linalg.norm(box_centre(box) - moved))
            pr.speeds.append(d * self.fps / math.sqrt(box[2] * box[3]))
            pr.speed_frames.append(i)
        pr.frames.append(i)
        pr.boxes.append(box)
        pr.energies.append(self.energy(box, m, thr))
        pr.fg.append(self.foreground(frame, box))
        if len(pr.speeds) >= p.confirm_frames and not pr.moving(p):
            return "static"
        if len(pr.speeds) >= 2 and max(pr.speeds[:2]) < p.min_speed / 2:  # clearly static
            return "static"
        if len(pr.fg) > p.confirm_frames and not pr.looks(p):
            return "colours"
        if len(pr.frames) > p.max_probe_frames:
            return "too_long"
        return None

    def _winner(self) -> _Probe | None:
        """The confirmed probe with the most motion energy, if no probe still moving fast
        enough (confirmed or not) carries more."""
        p = self.p
        done = [pr for pr in self.probes if len(pr.speeds) >= p.confirm_frames and pr.moving(p)]
        if not done:
            return None
        best = max(done, key=_Probe.mean_energy)
        rivals = [
            pr
            for pr in self.probes
            if pr is not best and pr.speeds and pr.moving(p) and pr.looks(p)
        ]
        if any(pr.mean_energy() > best.mean_energy() for pr in rivals):
            return None
        return best

    # ------------------------------------------------------------ candidates

    def motion_map(self) -> tuple[np.ndarray | None, float]:
        """Per-pixel minimum colour difference of the latest frame against frames t-k and t-2k
        (warped into it), at the work scale, and the blob threshold; (None, NaN) until 2k + 1
        frames with known motion are buffered."""
        p, k = self.p, self.p.diff_gap
        if len(self.frames) < 2 * k + 1:
            return None, math.nan
        steps = list(self.steps)
        cur = _lab(self.frames[-1])
        valid = self.valid > 0
        out = None
        for gap in (k, 2 * k):
            H = np.eye(3)
            for S in steps[len(steps) - gap :]:
                H = S @ H
            prev = cv2.warpPerspective(self.frames[-1 - gap], H, self.work, flags=cv2.INTER_LINEAR)
            inside = cv2.warpPerspective(self.valid, H, self.work, flags=cv2.INTER_NEAREST)
            valid &= inside > 0
            d = np.linalg.norm(cur - _lab(prev), axis=2)
            out = d if out is None else np.minimum(out, d)
        out[~valid] = 0.0
        if not valid.any():
            return None, math.nan
        thr = max(p.diff_min, p.diff_factor * float(np.median(out[valid])))
        return out, thr

    def foreground(self, frame: np.ndarray, box: Box) -> float:
        """``foreground_fraction`` against the target's appearance (NaN without one)."""
        if self.appearance is None:
            return math.nan
        return foreground_fraction(frame, box, self.appearance, self.p.ring)

    def energy(self, box: Box, m: np.ndarray | None, thr: float) -> float:
        """Strong difference (above ``core_factor`` x the threshold) per pixel of ``box``: a
        loose box around a car (motion blur, grass) scores less than a tight one."""
        if m is None:
            return 0.0
        x, y, w, h = (v * self.f for v in box)
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(m.shape[1], int(math.ceil(x + w))), min(m.shape[0], int(math.ceil(y + h)))
        if x1 <= x0 or y1 <= y0:
            return 0.0
        return float(np.maximum(m[y0:y1, x0:x1] - self.p.core_factor * thr, 0).mean())

    def candidates(self, t: float, m, thr) -> list[Candidate]:
        """Template matches first (best NCC), then motion blobs (strongest first), all inside
        the search radius and of a plausible size."""
        p = self.p
        R = self.radius_px(t)
        out = []
        if "template" in p.sources and self.template is not None:
            c = self._template_match(self.radius_px(t, p.template_radius_growth))
            if c is not None:
                out.append(c)
        if m is not None:
            out += sorted(self._blobs(m, thr), key=lambda c: -c.score)
        keep = []
        for c in out:
            size = math.sqrt(c.box[2] * c.box[3])
            if not p.min_size <= size / self.expected <= p.max_size:
                continue
            if np.linalg.norm(box_centre(c.box) - self.prior) > R:
                continue
            box = clip_box(c.box, self.size)
            if box[2] >= 4 and box[3] >= 4:
                keep.append(Candidate(box, c.score, c.source))
        return keep

    def _blobs(self, m: np.ndarray, thr: float) -> list[Candidate]:
        p, f = self.p, self.f
        exp_w = self.expected * f
        b = (m > thr).astype(np.uint8)
        ks = max(3, int(round(exp_w / 4)) | 1)
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((ks, ks), np.uint8))
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(b)
        hi = p.core_factor * thr
        out = []
        for j in range(1, n):
            x, y, w, h, _ = stats[j]
            if math.sqrt(w * h) < 0.5 * p.min_size * exp_w:
                continue
            sub = np.where(lbl[y : y + h, x : x + w] == j, m[y : y + h, x : x + w] - hi, 0.0)
            wgt = np.maximum(sub, 0.0)
            e = float(wgt.sum())
            if e <= 0:
                continue
            ys, xs = np.mgrid[0:h, 0:w]
            cx, cy = float((wgt * xs).sum() / e), float((wgt * ys).sum() / e)
            sx = math.sqrt(float((wgt * (xs - cx) ** 2).sum() / e))
            sy = math.sqrt(float((wgt * (ys - cy) ** 2).sum() / e))
            bw, bh = max(2 * math.sqrt(3) * sx, 2.0), max(2 * math.sqrt(3) * sy, 2.0)  # uniform
            box = ((x + cx - bw / 2) / f, (y + cy - bh / 2) / f, bw / f, bh / f)
            out.append(Candidate(box, e, "motion"))
        return out

    def _template_match(self, R: float) -> Candidate | None:
        """Best multi-scale match of the last good patch within ``R`` (px) of the prior."""
        p, f, g = self.p, self.f, self.template
        tpl = g.patch
        th, tw = tpl.shape[:2]
        if min(tw, th) < 4 or float(tpl.std()) < 1.0:
            return None
        gray = cv2.cvtColor(self.frames[-1], cv2.COLOR_BGR2GRAY)
        cx0, cy0 = (float(v) * f for v in self.prior)
        Rw = R * f
        zoom = self.expected / g.size  # background zoom since the last good frame
        lo, hi = p.template_scales
        best = None
        for s in zoom * np.geomspace(lo, hi, p.template_steps):
            hw, hh = tw * s / 2 + Rw, th * s / 2 + Rw  # search region, cut to the frame
            x0, y0 = max(0, int(cx0 - hw)), max(0, int(cy0 - hh))
            x1, y1 = min(self.work[0], math.ceil(cx0 + hw)), min(self.work[1], math.ceil(cy0 + hh))
            dst = (int(round((x1 - x0) / s)), int(round((y1 - y0) / s)))
            if dst[0] < tw or dst[1] < th:
                continue
            region = cv2.resize(gray[y0:y1, x0:x1], dst)
            res = cv2.matchTemplate(region, tpl, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            if best is None or score > best[0]:
                sx, sy = (x1 - x0) / dst[0], (y1 - y0) / dst[1]
                cx, cy = x0 + (loc[0] + tw / 2) * sx, y0 + (loc[1] + th / 2) * sy
                best = (float(score), cx / f, cy / f, s)
        if best is None or best[0] < p.min_template_ncc:
            return None
        score, cx, cy, s = best
        w, h = g.wh[0] * s, g.wh[1] * s
        return Candidate((cx - w / 2, cy - h / 2, w, h), score, "template")


def foreground_fraction(frame: np.ndarray, box: Box, target: np.ndarray, ring: float) -> float:
    """Share of the box's pixels whose colour is more frequent in ``target`` than around the box.

    ``target``: a normalised 8 x 8 x 8 BGR histogram (``monitor.colour_hist`` layout); around =
    a ring ``ring`` box sizes wide on each side (cut to the frame). A visible car is a set of
    colours the scenery around it lacks; vegetation that hides a car looks like the vegetation
    around it. NaN if the box or the ring has no pixels."""
    x, y, w, h = box
    fh, fw = frame.shape[:2]
    x0, y0 = max(int(round(x)), 0), max(int(round(y)), 0)
    x1, y1 = min(int(round(x + w)), fw), min(int(round(y + h)), fh)
    X0, Y0 = max(int(round(x - ring * w)), 0), max(int(round(y - ring * h)), 0)
    X1, Y1 = min(int(round(x + w + ring * w)), fw), min(int(round(y + h + ring * h)), fh)
    if x1 <= x0 or y1 <= y0:
        return math.nan
    q = frame[Y0:Y1, X0:X1].astype(np.int32) // 32
    idx = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    inner = np.zeros(idx.shape, bool)
    inner[y0 - Y0 : y1 - Y0, x0 - X0 : x1 - X0] = True
    around = np.bincount(idx[~inner], minlength=512).astype(np.float64)
    if around.sum() <= 0:
        return math.nan
    around /= around.sum()
    px = idx[inner]
    return float(np.mean(np.asarray(target, np.float64)[px] > around[px]))


def _lab(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 1.0)


def _max_sv(J: np.ndarray) -> float:
    return float(np.linalg.svd(J, compute_uv=False)[0])


def _carry(H: np.ndarray, p) -> tuple[np.ndarray, float]:
    """Where ``H`` maps point ``p``, and its local zoom there (larger singular value)."""
    q, J = local_affine(H, p)
    return q, _max_sv(J)


def _carry_box(H: np.ndarray, box: Box) -> Box:
    q, s = _carry(H, box_centre(box))
    w, h = box[2] * s, box[3] * s
    return (q[0] - w / 2, q[1] - h / 2, w, h)


def _r(x):
    """Rounded for the log (boxes, speed lists)."""
    if isinstance(x, list | tuple):
        return [round(float(v), 1) for v in x]
    return round(float(x), 1)
