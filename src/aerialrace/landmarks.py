"""Landmark and tyre-contact annotations: the real-footage ground truth (proposal 6.3).

Per shot, under ``data/annotations/<shot>/`` (rules: docs/annotation_protocol.md):

  landmarks_R.csv      registry: id, description, x_R, y_R, annotator. x_R, y_R = the position
                       in the reference R (the shot's first keyframe); empty when the landmark is
                       not visible there
  landmarks.csv        frame, t_s, id, x, y, split, annotator: positions on the other keyframes;
                       split = est / eval, fixed per keyframe by ``split_landmarks``
  tyres.csv            frame, t_s, tyre (fl / fr / rl / rr), x, y, estimated, annotator
  landmarks_meta.json  video, fps, size, reference frame, keyframes and their timestamps, split
                       seed, review state per keyframe, history
  blind_check.csv      frame, id, draft and blind-clicked positions, distance (``blind_sample``)
  draft_review.csv     frame, id, decision (correct / moved / deleted) of each AI-drafted point a
                       person judged against the same landmark on R, the shift when moved
  landmark_frames/     keyframe images; landmark_previews/: review images (footage: git-ignored)

Coordinates are full-resolution pixels of the video (origin top-left), frame numbers count from
0 in decoding order, as in the pipeline. Only ``approve`` (a named reviewer) marks a keyframe
reviewed; it stores a digest of that keyframe's rows, and any later change voids the review.
A point whose annotator is ``DRAFT`` was placed by scripts/draft_landmarks.py and not touched by
a person since; a person's click replaces the annotator with their name.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

TYRES = ("fl", "fr", "rl", "rr")  # front / rear, left / right in the car's own heading
MIN_LANDMARKS = 8  # fewer cannot give >= MIN_EST estimation + >= MIN_EVAL evaluation points
MIN_EST, MIN_EVAL = 5, 3
MIN_SHARED = 4  # landmarks two keyframes need in common to be linked by a homography

NOT_STARTED = "not_started"
IN_PROGRESS = "human_in_progress"
REVIEWED = "reviewed"
STATUS_ZH = {NOT_STARTED: "未开始", IN_PROGRESS: "标注中，未审核", REVIEWED: "已审核"}

REGISTRY, POINTS, TYRE_FILE, META, BLIND = (
    "landmarks_R.csv",
    "landmarks.csv",
    "tyres.csv",
    "landmarks_meta.json",
    "blind_check.csv",
)
DRAFT = "AI-draft"  # annotator of points placed by scripts/draft_landmarks.py
BLIND_COLUMNS = ["frame", "id", "draft_x", "draft_y", "x", "y", "distance_px", "found",
                 "checker", "time", "seen_before"]  # fmt: skip
DRAFT_REVIEW = "draft_review.csv"
REVIEW_COLUMNS = ["frame", "id", "decision", "draft_x", "draft_y", "x", "y", "shift_px",
                  "reviewer", "time"]  # fmt: skip
CORRECT, MOVED, DELETED = "correct", "moved", "deleted"


class LandmarkError(RuntimeError):
    pass


@dataclass(frozen=True)
class Issue:
    level: str  # "error" | "warning"
    frame: int | None
    message: str


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def keyframe_indices(
    n_frames: int, fps: float, interval_s: float, start: int = 0, end: int | None = None
) -> list[int]:
    """Frames start + round(k * interval_s * fps) up to ``end`` (inclusive; default last)."""
    end = n_frames - 1 if end is None else min(end, n_frames - 1)
    out, k = [], 0
    while (f := start + round(k * interval_s * fps)) <= end:
        if not out or f != out[-1]:
            out.append(f)
        k += 1
    return out


def split_landmarks(ids, frame: int, seed: int) -> dict[int, str]:
    """est / eval per landmark id on one keyframe, at random but reproducibly (seed, frame).

    max(MIN_EVAL, n // 3) points go to evaluation and the rest to estimation, so 8 points give
    5 + 3. With fewer than MIN_LANDMARKS points no split is possible: every id gets ""."""
    ids = sorted(int(i) for i in ids)
    if len(ids) < MIN_LANDMARKS:
        return dict.fromkeys(ids, "")
    order = np.random.default_rng([int(seed), int(frame)]).permutation(len(ids))
    n_eval = max(MIN_EVAL, len(ids) // 3)
    evals = {ids[j] for j in order[:n_eval]}
    return {i: "eval" if i in evals else "est" for i in ids}


def fit_link(src: dict, dst: dict, ransac_px: float = 3.0):
    """Homography dst <- src from the landmark ids both have (>= MIN_SHARED), and the transfer
    residual of every shared id (px). Returns (None, {}) with too few shared points."""
    shared = sorted(set(src) & set(dst))
    if len(shared) < MIN_SHARED:
        return None, {}
    a = np.array([src[i][:2] for i in shared], np.float64)
    b = np.array([dst[i][:2] for i in shared], np.float64)
    method = cv2.RANSAC if len(shared) > MIN_SHARED else 0
    H, _ = cv2.findHomography(a, b, method, ransac_px)
    if H is None:
        return None, {}
    moved = cv2.perspectiveTransform(a.reshape(-1, 1, 2), H).reshape(-1, 2)
    return H, {i: float(np.linalg.norm(m - p)) for i, m, p in zip(shared, moved, b, strict=True)}


@dataclass
class LandmarkSet:
    """All landmark and tyre annotations of one shot (in memory; ``save`` writes the files)."""

    dir: Path
    meta: dict
    registry: dict[int, dict] = field(default_factory=dict)  # id -> description, x_R, y_R, who
    points: dict[int, dict[int, list]] = field(default_factory=dict)  # frame -> id -> [x, y, who]
    tyres: dict[int, dict[str, list]] = field(
        default_factory=dict
    )  # frame -> tyre -> [x, y, est, who]

    # ------------------------------------------------------------------ create / load / save

    @classmethod
    def create(
        cls,
        directory: str | Path,
        shot: str,
        video: str,
        size: tuple[int, int],
        fps: float,
        frame_count: int,
        keyframes: list[int],
        t_s: dict[int, float],
        interval_s: float,
        seed: int = 0,
        pair_offset_s: float | None = None,
        pairs: dict[int, int] | None = None,
    ) -> LandmarkSet:
        meta = {
            "shot": shot,
            "video": video,
            "width": int(size[0]),
            "height": int(size[1]),
            "fps": float(fps),
            "frame_count": int(frame_count),
            "reference_frame": int(keyframes[0]),
            "keyframe_interval_s": float(interval_s),
            "pair_offset_s": pair_offset_s,
            "keyframes": [int(f) for f in keyframes],
            "pairs": {str(k): int(v) for k, v in (pairs or {}).items()},  # pair frame -> keyframe
            "t_s": {str(int(f)): round(float(t), 4) for f, t in t_s.items()},
            "split_seed": int(seed),
            "protocol": "docs/annotation_protocol.md",
            "frames": {str(int(f)): {"status": NOT_STARTED} for f in keyframes},
            "history": [{"time": now(), "who": "", "what": f"created: {len(keyframes)} keyframes"}],
        }
        return cls(Path(directory), meta)

    @classmethod
    def load(cls, directory: str | Path) -> LandmarkSet:
        d = Path(directory)
        from aerialrace.runinfo import note_input

        for f in (META, REGISTRY, POINTS, TYRE_FILE):
            if (d / f).exists():
                note_input(d / f)
        if not (d / META).exists():
            raise LandmarkError(
                f"no {META} in {d}: create it first (annotate_landmarks.py --video)"
            )
        ls = cls(d, json.loads((d / META).read_text(encoding="utf-8")))
        for r in _read_csv(d / REGISTRY):
            ls.registry[int(r["id"])] = {
                "description": r["description"],
                "x_R": _num(r["x_R"]),
                "y_R": _num(r["y_R"]),
                "annotator": r.get("annotator", ""),
            }
        for r in _read_csv(d / POINTS):
            ls.points.setdefault(int(r["frame"]), {})[int(r["id"])] = [
                float(r["x"]),
                float(r["y"]),
                r["annotator"],
            ]
        for r in _read_csv(d / TYRE_FILE):
            ls.tyres.setdefault(int(r["frame"]), {})[r["tyre"]] = [
                float(r["x"]),
                float(r["y"]),
                int(r["estimated"]),
                r["annotator"],
            ]
        return ls

    def save(self, who: str = "", what: str = "") -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        _write_csv(
            self.dir / REGISTRY,
            ["id", "description", "x_R", "y_R", "annotator"],
            [
                [i, r["description"], _fmt(r["x_R"]), _fmt(r["y_R"]), r.get("annotator", "")]
                for i, r in sorted(self.registry.items())
            ],
        )
        rows = []
        for f in sorted(self.points):
            split = split_landmarks(self.points[f], f, self.meta["split_seed"])
            for i, (x, y, by) in sorted(self.points[f].items()):
                rows.append([f, self.t(f), i, _fmt(x), _fmt(y), split[i], by])
        _write_csv(self.dir / POINTS, ["frame", "t_s", "id", "x", "y", "split", "annotator"], rows)
        _write_csv(
            self.dir / TYRE_FILE,
            ["frame", "t_s", "tyre", "x", "y", "estimated", "annotator"],
            [
                [f, self.t(f), k, _fmt(v[0]), _fmt(v[1]), int(v[2]), v[3]]
                for f in sorted(self.tyres)
                for k, v in sorted(self.tyres[f].items(), key=lambda kv: TYRES.index(kv[0]))
            ],
        )
        if what:
            self.meta["history"].append({"time": now(), "who": who, "what": what})
        (self.dir / META).write_text(
            json.dumps(self.meta, indent=1, ensure_ascii=False), encoding="utf-8"
        )

    # ------------------------------------------------------------------ queries

    @property
    def reference(self) -> int:
        return int(self.meta["reference_frame"])

    @property
    def keyframes(self) -> list[int]:
        return [int(f) for f in self.meta["keyframes"]]

    def t(self, frame: int) -> float:
        return float(self.meta["t_s"][str(int(frame))])

    def frame_state(self, frame: int) -> dict:
        return self.meta["frames"].setdefault(str(int(frame)), {"status": NOT_STARTED})

    def status(self, frame: int) -> str:
        return self.frame_state(frame)["status"]

    def landmarks_on(self, frame: int) -> dict[int, tuple[float, float]]:
        """id -> (x, y) on ``frame`` (the registry's R positions on the reference frame)."""
        if frame == self.reference:
            return {
                i: (r["x_R"], r["y_R"]) for i, r in self.registry.items() if r["x_R"] is not None
            }
        return {i: (p[0], p[1]) for i, p in self.points.get(frame, {}).items()}

    def annotator_of(self, frame: int, i: int) -> str:
        if frame == self.reference:
            return self.registry.get(i, {}).get("annotator", "")
        return self.points.get(frame, {}).get(i, [None, None, ""])[2]

    def provenance(self) -> dict[str, int]:
        """Landmark points by origin: AI drafts untouched since, and points placed by a person."""
        out = {"ai_draft": 0, "person": 0}
        for f in self.keyframes:
            for i in self.landmarks_on(f):
                out["ai_draft" if self.annotator_of(f, i) == DRAFT else "person"] += 1
        return out

    def remove_draft_landmarks(self) -> list[int]:
        """Delete the ids only AI drafts ever placed: no point touched by a person, none on a
        reviewed keyframe. Their numbers stay used (``next_id``)."""
        self.meta["max_id"] = max(int(self.meta.get("max_id", 0)), max(self.registry, default=0))
        gone = []
        for i, r in list(self.registry.items()):
            frames = [f for f in self.keyframes if i in self.landmarks_on(f)]
            if r.get("annotator") != DRAFT or any(
                self.annotator_of(f, i) != DRAFT or self.status(f) == REVIEWED for f in frames
            ):
                continue
            del self.registry[i]
            for f in frames:
                self.points.get(f, {}).pop(i, None)
            gone.append(i)
        return gone

    def drop_drafts(self) -> int:
        """Remove every untouched AI draft outside the reference keyframe and outside reviewed
        keyframes, and draft-only ids left unused; returns the number of points removed."""
        n = 0
        for f in list(self.points):
            if self.status(f) == REVIEWED:  # a review vouches for these points as they are
                continue
            for i in [i for i, p in self.points[f].items() if p[2] == DRAFT]:
                del self.points[f][i]
                n += 1
        used = {i for pts in self.points.values() for i in pts}
        for i, r in list(self.registry.items()):
            if r["x_R"] is None and r.get("annotator") == DRAFT and i not in used:
                del self.registry[i]
        return n

    def split_on(self, frame: int) -> dict[int, str]:
        if frame == self.reference:
            return dict.fromkeys(self.landmarks_on(frame), "reference")
        return split_landmarks(self.landmarks_on(frame), frame, self.meta["split_seed"])

    def next_id(self) -> int:
        """A number never used in this shot (removed ids are not reused)."""
        return max(max(self.registry, default=0), int(self.meta.get("max_id", 0))) + 1

    def digest(self, frame: int) -> str:
        """SHA-256 of the keyframe's landmark and tyre rows (what a review vouches for)."""
        pts = sorted(
            (i, round(x, 1), round(y, 1)) for i, (x, y) in self.landmarks_on(frame).items()
        )
        tyr = sorted(
            (k, round(v[0], 1), round(v[1], 1), int(v[2]))
            for k, v in self.tyres.get(frame, {}).items()
        )
        return hashlib.sha256(json.dumps([pts, tyr]).encode()).hexdigest()

    def usable_frames(self) -> list[int]:
        """Keyframes reviewed and unchanged since: the only ones evaluation may use."""
        return [
            f
            for f in self.keyframes
            if self.status(f) == REVIEWED and self.frame_state(f).get("sha256") == self.digest(f)
        ]

    def best_link(self, frame: int) -> tuple[int | None, int]:
        """The keyframe sharing most landmarks with ``frame`` (ties: R, then the nearest, earlier
        first). Most shared points, not R first: a homography fitted to barely more than four
        points cannot tell which one is off, and over a long baseline the ground's departures
        from a plane add up (shot01: 5 points shared with R 20 s apart looked 60 px off)."""
        here = set(self.landmarks_on(frame))
        best, n_best = None, -1
        order = sorted(
            self.keyframes, key=lambda g: (g != self.reference, abs(g - frame), g > frame)
        )
        for f in order:
            if f == frame:
                continue
            n = len(here & set(self.landmarks_on(f)))
            if n > n_best:
                best, n_best = f, n
        return best, max(n_best, 0)

    # ------------------------------------------------------------------ review

    def mark_edited(self, frame: int, who: str) -> None:
        if self.status(frame) == REVIEWED:
            raise LandmarkError(
                f"keyframe {frame} is reviewed: reopen it (--reopen) before editing"
            )
        self.frame_state(frame).update(status=IN_PROGRESS, annotator=who, updated_at=now())

    def approve(self, frame: int, reviewer: str, reviewed_on: str = "", note: str = "") -> None:
        if not reviewer.strip():
            raise LandmarkError("a reviewer name is required to approve a keyframe")
        if not self.landmarks_on(frame):
            raise LandmarkError(f"keyframe {frame} has no landmarks: nothing to approve")
        errors = [i for i in self.validate([frame]) if i.level == "error"]
        if errors:
            raise LandmarkError(f"keyframe {frame}: {errors[0].message}")
        t = now()
        self.frame_state(frame).update(
            status=REVIEWED, reviewer=reviewer.strip(), reviewed_at=reviewed_on or t,
            sha256=self.digest(frame),
        )  # fmt: skip
        what = f"keyframe {frame} approved by {reviewer.strip()} on {reviewed_on or t}"
        self.meta["history"].append(
            {"time": t, "who": reviewer.strip(), "what": f"{what}; {note}" if note else what}
        )

    def reopen(self, frame: int, who: str, why: str = "") -> None:
        st = self.frame_state(frame)
        st.update(status=IN_PROGRESS, reviewer="", reviewed_at="", sha256="")
        self.meta["history"].append(
            {"time": now(), "who": who, "what": f"keyframe {frame} reopened {why}".strip()}
        )

    # ------------------------------------------------------------------ checks

    def validate(self, frames: list[int] | None = None) -> list[Issue]:
        """Problems per keyframe: errors block approval, warnings make a keyframe unusable for
        scoring or hard to link to R (docs/annotation_protocol.md sections 4-6)."""
        out: list[Issue] = []
        w, h = self.meta["width"], self.meta["height"]
        ref = set(self.landmarks_on(self.reference))
        for f in self.keyframes if frames is None else frames:
            pts = self.landmarks_on(f)
            for i, (x, y) in pts.items():
                if i not in self.registry:
                    out.append(Issue("error", f, f"landmark {i} is not in {REGISTRY}"))
                if not (0 <= x < w and 0 <= y < h):
                    out.append(
                        Issue("error", f, f"landmark {i} at ({x}, {y}) is outside the image")
                    )
            for k, v in self.tyres.get(f, {}).items():
                if k not in TYRES:
                    out.append(Issue("error", f, f"unknown tyre {k!r}"))
                if not (0 <= v[0] < w and 0 <= v[1] < h):
                    out.append(Issue("error", f, f"tyre {k} is outside the image"))
            n = len(pts)
            if 0 < n < MIN_LANDMARKS:
                out.append(Issue("warning", f, f"{n} landmarks: needs >= {MIN_LANDMARKS} for a "
                                               f"{MIN_EST} + {MIN_EVAL} split"))  # fmt: skip
            if n and f != self.reference:
                link, shared = self.best_link(f)
                if len(set(pts) & ref) < MIN_SHARED and shared < MIN_SHARED:
                    out.append(Issue("warning", f, f"only {shared} landmarks shared with any other "
                                                   "keyframe: cannot be linked to R"))  # fmt: skip
                H, res = fit_link(self.landmarks_on(link), pts) if link is not None else (None, {})
                bad = {i: r for i, r in res.items() if r > 5.0}
                if bad:
                    worst = ", ".join(f"{i} ({r:.1f} px)" for i, r in sorted(bad.items()))
                    out.append(Issue("warning", f, f"landmarks off the homography from keyframe "
                                                   f"{link} by > 5 px: {worst}"))  # fmt: skip
            nt = len(self.tyres.get(f, {}))
            if nt not in (0, len(TYRES)):
                out.append(Issue("warning", f, f"{nt} of 4 tyre points: mark all four or none"))
        return out


# ---------------------------------------------------------------------- blind check


def blind_sample(ls: LandmarkSet, fraction: float = 0.1, seed: int = 0) -> list[tuple[int, int]]:
    """(frame, id) of AI-drafted points a person re-clicks without seeing the draft: on every
    drafted keyframe max(1, round(fraction * n)) of its n drafted points, at random (seeded)."""
    out = []
    for f in ls.keyframes:
        if f == ls.reference:
            continue
        ids = sorted(i for i in ls.landmarks_on(f) if ls.annotator_of(f, i) == DRAFT)
        if not ids:
            continue
        k = max(1, round(fraction * len(ids)))
        pick = np.random.default_rng([int(seed), int(f), 7]).choice(ids, size=k, replace=False)
        out += [(f, int(i)) for i in sorted(pick)]
    return out


def load_blind(directory: str | Path) -> list[dict]:
    return _read_csv(Path(directory) / BLIND)


def append_blind(directory: str | Path, row: dict) -> None:
    path = Path(directory) / BLIND
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, BLIND_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in BLIND_COLUMNS})


def blind_summary(rows: list[dict], limit_px: float = 2.0) -> dict:
    """Distance between AI drafts and a person's blind clicks: the error of the drafts."""
    d = np.array([float(r["distance_px"]) for r in rows if str(r["found"]) == "1"], float)
    out = {"checked": len(rows), "found": int(d.size), "not_found": len(rows) - int(d.size)}
    if d.size:
        out["median_px"] = round(float(np.median(d)), 2)
        out["p95_px"] = round(float(np.percentile(d, 95)), 2)
        out["max_px"] = round(float(d.max()), 2)
        out["over_limit"] = int((d > limit_px).sum())
        out["limit_px"] = limit_px
    return out


def blind_missing(ls: LandmarkSet) -> list[int]:
    """Keyframes with AI drafts but no blind-check result yet: judging drafts by eye first
    would no longer be blind (the person has seen where the drafts are)."""
    done = {int(r["frame"]) for r in load_blind(ls.dir)}
    drafted = [
        f
        for f in ls.keyframes
        if f != ls.reference and any(ls.annotator_of(f, i) == DRAFT for i in ls.landmarks_on(f))
    ]
    return [f for f in drafted if f not in done]


# ---------------------------------------------------------------------- draft review


def load_draft_review(directory: str | Path) -> list[dict]:
    return _read_csv(Path(directory) / DRAFT_REVIEW)


def write_draft_review(directory: str | Path, rows: list[dict]) -> None:
    path = Path(directory) / DRAFT_REVIEW
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, REVIEW_COLUMNS)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in REVIEW_COLUMNS})


def draft_review_summary(rows: list[dict]) -> dict:
    """How many AI drafts a person kept, moved or deleted; how far the moved ones were off."""
    out = {d: sum(r["decision"] == d for r in rows) for d in (CORRECT, MOVED, DELETED)}
    shift = np.array([float(r["shift_px"]) for r in rows if r["decision"] == MOVED], float)
    if shift.size:
        out["moved_median_px"] = round(float(np.median(shift)), 2)
        out["moved_max_px"] = round(float(shift.max()), 2)
    return out


# ---------------------------------------------------------------------- csv helpers


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _num(s: str) -> float | None:
    return None if s in ("", None) else float(s)


def _fmt(v: float | None) -> str:
    return "" if v is None else f"{float(v):.1f}"
