"""Several cars at once: tracks with IDs from per-frame boxes, and explicit identity doubt.

Association follows ByteTrack (Zhang et al., ECCV 2022; reference code MIT): first match tracks to
high-score boxes, then the remaining confirmed tracks to low-score boxes, so a car whose score
dips (blur, partial occlusion) keeps its track. This is our own implementation with scipy's
Hungarian solver; no tracking package is added. Two changes for a moving aerial camera:

* **Camera motion first.** Before matching, every track is carried into the new frame by the
  background's frame-to-frame homography H_{t<-t-1} (``tracking.guided.local_motion``: position,
  scale and roll at the box), then by the car's own velocity against the background. Without this,
  a pan would move every box by more than a car length per frame.
* **Small boxes.** IoU is often 0 for a fast 40 px car; the similarity is the larger of IoU and
  1 - (centre distance / (``match_dist`` x box size)).

**Identity is never forced.** A track's identity is marked *uncertain* (with the reason) when:
  ambiguous     another box (or another track) is almost as good a match as the chosen one
  overlap       two tracks' boxes overlap (cars crossing or merging into one box)
  resumed       a track is matched again after more than ``resume_frames`` frames unmatched
  no_motion     the camera motion is unknown for this frame (registration failed)
A resume whose colours differ from the track's (``appearance_max_dist``) is refused: the box
starts a new track instead. At a cut (``cut=True``) every track ends; IDs do not cross cuts.

Tracks are not events. Stopping, leaving the road or vanishing need the event logic
(``events/``) and a person; nothing here says what happened to a car.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from aerialrace.tracking.guided import local_motion
from aerialrace.tracking.monitor import colour_hist, hist_distance

Box = tuple[float, float, float, float]


@dataclass
class MultiTrackParams:
    high: float = 0.5  # boxes at or above: first association round, may start tracks
    low: float = 0.1  # boxes in [low, high): second round only (confirmed tracks)
    new_track: float = 0.6  # a new track needs at least this score
    match_sim: float = 0.2  # minimum similarity for a match (round 1)
    match_sim_low: float = 0.4  # round 2 (low-score boxes) is stricter
    match_dist: float = 1.0  # box sizes: centre distance at which the distance term reaches 0
    min_hits: int = 3  # matched frames to confirm a track
    max_lost: int = 30  # frames unmatched before a track is removed (1.2 s at 25 fps)
    resume_frames: int = 5  # a match after a longer gap marks the identity uncertain
    ambiguity_margin: float = 0.15  # best - second-best similarity below this: ambiguous
    overlap_iou: float = 0.3  # two tracks overlapping more: both uncertain
    appearance_max_dist: float | None = 0.6  # colour distance refusing a resume (None: off)
    velocity_alpha: float = 0.5  # weight of the newest velocity measurement

    @classmethod
    def from_config(cls, cfg: dict | None) -> MultiTrackParams:
        return cls(**{k: v for k, v in (cfg or {}).items() if k in cls.__dataclass_fields__})


@dataclass
class Box2:
    """One detection or candidate handed to the tracker."""

    box: Box
    score: float
    source: str = ""
    label: str = ""


@dataclass
class Track:
    id: int
    box: np.ndarray  # x, y, w, h in the current frame
    velocity: np.ndarray  # own motion against the background, px / frame (current frame axes)
    score: float
    source: str
    hits: int = 1
    lost: int = 0
    state: str = "tentative"  # tentative | confirmed | lost | removed
    end_reason: str = ""
    hist: np.ndarray | None = None
    first_frame: int = 0
    last_frame: int = 0
    uncertain: list[str] = field(default_factory=list)  # reasons at the current frame


def _centre(b) -> np.ndarray:
    return np.array([b[0] + b[2] / 2, b[1] + b[3] / 2], float)


def _iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def similarity(a, b, match_dist: float) -> float:
    """max(IoU, 1 - centre distance / (match_dist x size of a)), in [0, 1]."""
    size = math.sqrt(max(a[2] * a[3], 1e-9))
    d = float(np.linalg.norm(_centre(a) - _centre(b)))
    return max(_iou(a, b), 1.0 - d / (match_dist * size), 0.0)


class MultiTracker:
    """Frame-by-frame association; ``step`` returns the rows for this frame."""

    def __init__(self, p: MultiTrackParams | None = None):
        self.p = p or MultiTrackParams()
        self.tracks: list[Track] = []
        self.ended: list[Track] = []
        self.events: list[dict] = []
        self._next = 1

    def active(self) -> list[Track]:
        return [t for t in self.tracks if t.state != "removed"]

    # ------------------------------------------------------------ prediction

    def _predict(self, t: Track, H) -> None:
        c = _centre(t.box)
        if H is not None:
            q, s, r = local_motion(H, c, "max_sv")
            a = math.radians(r)
            rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            t.velocity = s * rot @ t.velocity
            w, h = t.box[2] * s, t.box[3] * s
        else:
            q, w, h = c, t.box[2], t.box[3]
            t.uncertain.append("no_motion")
        q = q + t.velocity
        t.box = np.array([q[0] - w / 2, q[1] - h / 2, w, h])

    # ------------------------------------------------------------ matching

    def _sim_matrix(self, tracks, boxes) -> np.ndarray:
        S = np.zeros((len(tracks), len(boxes)))
        for i, t in enumerate(tracks):
            for j, b in enumerate(boxes):
                S[i, j] = similarity(t.box, b.box, self.p.match_dist)
        return S

    def _match(self, tracks, boxes, min_sim, frame_idx):
        if not tracks or not boxes:
            return [], list(range(len(tracks))), list(range(len(boxes)))
        S = self._sim_matrix(tracks, boxes)
        cost = np.where(S >= min_sim, 1.0 - S, 1e6)
        rows, cols = linear_sum_assignment(cost)
        pairs, used_r, used_c = [], set(), set()
        for i, j in zip(rows, cols, strict=True):
            if cost[i, j] >= 1e6:
                continue
            pairs.append((i, j))
            used_r.add(i)
            used_c.add(j)
            others_t = np.delete(S[:, j], i)
            others_b = np.delete(S[i, :], j)
            rival = max(others_t.max(initial=0.0), others_b.max(initial=0.0))
            if rival >= min_sim and S[i, j] - rival < self.p.ambiguity_margin:
                tracks[i].uncertain.append("ambiguous")
                self.events.append(
                    {
                        "frame": frame_idx,
                        "track": tracks[i].id,
                        "reason": "ambiguous",
                        "detail": f"best {S[i, j]:.2f} vs rival {rival:.2f}",
                    }
                )
        un_t = [i for i in range(len(tracks)) if i not in used_r]
        un_b = [j for j in range(len(boxes)) if j not in used_c]
        return pairs, un_t, un_b

    def _update(self, t: Track, b: Box2, frame_idx: int, frame) -> None:
        new = np.asarray(b.box, float)
        v = _centre(new) - _centre(t.box) + t.velocity  # predicted centre already includes v
        a = self.p.velocity_alpha if t.hits > 1 else 1.0
        t.velocity = a * v + (1 - a) * t.velocity
        if t.lost > self.p.resume_frames:
            t.uncertain.append("resumed")
            self.events.append(
                {
                    "frame": frame_idx,
                    "track": t.id,
                    "reason": "resumed",
                    "detail": f"after {t.lost} frames unmatched",
                }
            )
        t.box, t.score, t.source = new, b.score, b.source
        t.hits += 1
        t.lost = 0
        t.last_frame = frame_idx
        if t.state in ("tentative",) and t.hits >= self.p.min_hits:
            t.state = "confirmed"
        elif t.state == "lost":
            t.state = "confirmed"
        if frame is not None:
            h = colour_hist(frame, tuple(new))
            if h is not None:
                t.hist = h if t.hist is None else 0.8 * t.hist + 0.2 * h

    def _appearance_refuses(self, t: Track, b: Box2, frame) -> bool:
        p = self.p
        if p.appearance_max_dist is None or frame is None or t.hist is None:
            return False
        if t.lost <= p.resume_frames:
            return False
        d = hist_distance(colour_hist(frame, tuple(b.box)), t.hist)
        return d > p.appearance_max_dist

    # ------------------------------------------------------------ step

    def end_all(self, frame_idx: int, reason: str) -> None:
        for t in self.active():
            t.state, t.end_reason = "removed", reason
            self.ended.append(t)
            self.events.append(
                {"frame": frame_idx, "track": t.id, "reason": "ended", "detail": reason}
            )
        self.tracks = []

    def step(
        self,
        frame_idx: int,
        boxes: list[Box2],
        H_cur_prev=None,
        frame=None,
        cut: bool = False,
        observed: bool = True,
    ) -> list[dict]:
        """Associate this frame's boxes. ``H_cur_prev``: H_{t<-t-1} (None = unknown motion);
        ``frame``: BGR image for the appearance check (optional); ``cut``: end every track;
        ``observed=False``: no detector ran on this frame, so tracks are only carried forward
        (no frame counts as a miss)."""
        p = self.p
        if cut:
            self.end_all(frame_idx, "cut")
        live = self.active()
        for t in live:
            t.uncertain = []
            self._predict(t, H_cur_prev)
        if not observed:
            return self._rows(frame_idx)
        high = [b for b in boxes if b.score >= p.high]
        low = [b for b in boxes if p.low <= b.score < p.high]

        pairs, un_t, un_b = self._match(live, high, p.match_sim, frame_idx)
        refused = []
        for i, j in pairs:
            if self._appearance_refuses(live[i], high[j], frame):
                un_t.append(i)
                refused.append(j)
                self.events.append(
                    {
                        "frame": frame_idx,
                        "track": live[i].id,
                        "reason": "resume_refused",
                        "detail": "colours differ",
                    }
                )
                continue
            self._update(live[i], high[j], frame_idx, frame)
        rest = [live[i] for i in sorted(set(un_t)) if live[i].state in ("confirmed", "lost")]
        pairs2, un_t2, _ = self._match(rest, low, p.match_sim_low, frame_idx)
        for i, j in pairs2:
            self._update(rest[i], low[j], frame_idx, frame)
        matched2 = {id(rest[i]) for i, _ in pairs2}
        for i in sorted(set(un_t)):
            t = live[i]
            if id(t) in matched2:
                continue
            t.lost += 1
            if t.state == "tentative":
                t.state, t.end_reason = "removed", "not confirmed"
            elif t.lost > p.max_lost:
                t.state, t.end_reason = "removed", f"unmatched for {t.lost} frames"
                self.events.append(
                    {"frame": frame_idx, "track": t.id, "reason": "ended", "detail": t.end_reason}
                )
            else:
                t.state = "lost"
        for j in sorted(set(un_b) | set(refused)):
            b = high[j]
            if b.score < p.new_track:
                continue
            t = Track(
                self._next,
                np.asarray(b.box, float),
                np.zeros(2),
                b.score,
                b.source,
                first_frame=frame_idx,
                last_frame=frame_idx,
            )
            if frame is not None:
                t.hist = colour_hist(frame, tuple(b.box))
            self._next += 1
            self.tracks.append(t)
        for t in [t for t in self.tracks if t.state == "removed"]:
            self.ended.append(t)
        self.tracks = [t for t in self.tracks if t.state != "removed"]
        shown = [t for t in self.tracks if t.state in ("confirmed", "lost")]
        for a in range(len(shown)):
            for b_ in range(a + 1, len(shown)):
                if _iou(shown[a].box, shown[b_].box) > p.overlap_iou:
                    for t, o in ((shown[a], shown[b_]), (shown[b_], shown[a])):
                        t.uncertain.append(f"overlap:{o.id}")
                    self.events.append(
                        {
                            "frame": frame_idx,
                            "track": shown[a].id,
                            "reason": "overlap",
                            "detail": f"with track {shown[b_].id}",
                        }
                    )
        return self._rows(frame_idx)

    def _rows(self, frame_idx: int) -> list[dict]:
        shown = [t for t in self.tracks if t.state in ("confirmed", "lost")]
        return [
            {
                "frame": frame_idx,
                "track_id": t.id,
                "x": round(float(t.box[0]), 1),
                "y": round(float(t.box[1]), 1),
                "w": round(float(t.box[2]), 1),
                "h": round(float(t.box[3]), 1),
                "score": round(float(t.score), 3),
                "source": t.source,
                "state": t.state,
                "matched": t.last_frame == frame_idx,
                "identity_uncertain": bool(t.uncertain),
                "reasons": ";".join(sorted(set(t.uncertain))),
            }
            for t in shown
        ]
