"""Target-car boxes on real footage (protocol section 7): what the tracker is scored against.

Per shot, under ``data/annotations/<shot>/`` (rules: docs/annotation_protocol.md):

  target_boxes.csv        frame, t_s, x, y, w, h, visibility, annotator, checked_by, notes: one
                          row per box frame (every ``STEP`` frames, plus the landmark keyframes);
                          x, y, w, h in full-resolution px (top-left corner, size), empty when the
                          car is not visible; visibility ``full`` / ``partial`` / ``not_visible``
                          (empty on an AI draft nobody has judged)
  target_boxes_meta.json  where the drafts came from, every frame's draft box, what a person did
                          to it (accepted / redrawn / not visible), approvals (reviewer, date,
                          digest of the row) and history

A row whose annotator is ``DRAFT`` is a CSRT pre-track box (scripts/annotate_target_boxes.py)
nobody has touched; a person's decision replaces the annotator with their name, and drafting
again never changes such a row. Only ``approve`` (a named reviewer) marks a row reviewed: it
stores a digest of the row's box and visibility, and any later change voids the review. Only
rows judged by a person count as truth (``truth``): a draft is the tracker's own output.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FILE, META = "target_boxes.csv", "target_boxes_meta.json"
COLUMNS = ["frame", "t_s", "x", "y", "w", "h", "visibility", "annotator", "checked_by", "notes"]
DRAFT = "AI-draft (CSRT pre-track)"
STEP = 10  # protocol section 7: one box every 10 frames
FULL, PARTIAL, NOT_VISIBLE = "full", "partial", "not_visible"
VISIBILITY = (FULL, PARTIAL, NOT_VISIBLE)
ACCEPTED, REDRAWN = "accepted", "redrawn"  # meta edits[frame]["action"], with NOT_VISIBLE
NOTE_SHADOW = "draft: CSRT shadow box after the track was lost"
NOTE_NO_BOX = "draft: no CSRT box"
SAME_PX = 0.05  # a box within this of the draft counts as the draft accepted


class BoxError(RuntimeError):
    pass


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def box_frames(first: int, last: int, step: int = STEP, extra=()) -> list[int]:
    """Multiples of ``step`` in [first, last], plus the ``extra`` frames in that range."""
    if last < first:
        return []
    start = -(-first // step) * step
    out = set(range(start, last + 1, step))
    out |= {int(f) for f in extra if first <= int(f) <= last}
    return sorted(out)


def _num(s: str) -> float | None:
    s = (s or "").strip()
    return None if s == "" else float(s)


def _r1(v: float) -> float:
    return round(float(v), 1)


@dataclass
class BoxRow:
    frame: int
    t_s: float
    box: tuple[float, float, float, float] | None
    visibility: str = ""
    annotator: str = DRAFT
    checked_by: str = ""
    notes: str = ""

    @property
    def is_draft(self) -> bool:
        return self.annotator == DRAFT

    def as_csv(self) -> dict:
        x, y, w, h = ("", "", "", "") if self.box is None else (_r1(v) for v in self.box)
        return {
            "frame": self.frame,
            "t_s": f"{self.t_s:.3f}",
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "visibility": self.visibility,
            "annotator": self.annotator,
            "checked_by": self.checked_by,
            "notes": self.notes,
        }

    @classmethod
    def from_csv(cls, r: dict) -> BoxRow:
        vals = [_num(r.get(k, "")) for k in "xywh"]
        box = None if any(v is None for v in vals) else tuple(vals)
        return cls(
            frame=int(r["frame"]),
            t_s=float(r.get("t_s") or 0.0),
            box=box,
            visibility=(r.get("visibility") or "").strip(),
            annotator=(r.get("annotator") or "").strip(),
            checked_by=(r.get("checked_by") or "").strip(),
            notes=(r.get("notes") or "").strip(),
        )


def digest(row: BoxRow) -> str:
    """SHA-256 of what a review vouches for: the frame, the box (0.1 px) and the visibility."""
    box = None if row.box is None else [_r1(v) for v in row.box]
    return hashlib.sha256(json.dumps([row.frame, box, row.visibility]).encode()).hexdigest()


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return bool(np.all(np.abs(np.asarray(a, float) - np.asarray(b, float)) <= SAME_PX))


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class TargetBoxes:
    """The box table of one shot and its meta file."""

    def __init__(self, shot_dir: Path, rows: dict[int, BoxRow], meta: dict):
        self.dir, self.rows, self.meta = Path(shot_dir), rows, meta

    # ------------------------------------------------------------------ files

    @classmethod
    def load(cls, shot_dir: Path) -> TargetBoxes:
        shot_dir = Path(shot_dir)
        rows: dict[int, BoxRow] = {}
        if (shot_dir / FILE).exists():
            with (shot_dir / FILE).open(newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    row = BoxRow.from_csv(r)
                    rows[row.frame] = row
        meta = {}
        if (shot_dir / META).exists():
            meta = json.loads((shot_dir / META).read_text(encoding="utf-8"))
        for k in ("drafts", "edits", "reviews"):
            meta.setdefault(k, {})
        meta.setdefault("history", [])
        meta.setdefault("shot", shot_dir.name)
        return cls(shot_dir, rows, meta)

    @classmethod
    def exists(cls, shot_dir: Path) -> bool:
        return (Path(shot_dir) / FILE).exists()

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        for f in sorted(self.rows):
            w.writerow(self.rows[f].as_csv())
        _atomic_write(self.dir / FILE, buf.getvalue())
        _atomic_write(self.dir / META, json.dumps(self.meta, indent=2, ensure_ascii=False) + "\n")

    def log(self, who: str, what: str) -> None:
        self.meta["history"].append({"time": now(), "who": who, "what": what})

    # ------------------------------------------------------------------ drafts

    def draft(
        self,
        t: np.ndarray,
        csrt: np.ndarray,
        guarded: np.ndarray,
        frames: list[int],
        source: dict | None = None,
        redraft: bool = False,
    ) -> dict:
        """AI-draft rows from the CSRT pre-track at ``frames``. A frame without a row gets one;
        with ``redraft`` an untouched draft row is replaced by the current box too (and draft
        rows of frames no longer listed are dropped). Rows a person touched never change."""
        n = {"added": 0, "replaced": 0, "kept_human": 0, "unchanged": 0, "dropped": 0}
        listed = set(frames)
        for f in frames:
            row = self.rows.get(f)
            if row is not None and not row.is_draft:
                n["kept_human"] += 1
                continue
            if row is not None and not redraft:
                n["unchanged"] += 1
                continue
            box = None
            if f < len(csrt) and np.all(np.isfinite(csrt[f])):
                box = tuple(_r1(v) for v in csrt[f])
            lost = box is not None and not (f < len(guarded) and np.all(np.isfinite(guarded[f])))
            note = NOTE_NO_BOX if box is None else (NOTE_SHADOW if lost else "")
            n["replaced" if row is not None else "added"] += 1
            self.rows[f] = BoxRow(f, float(t[f]) if f < len(t) else 0.0, box, "", DRAFT, "", note)
            self.meta["drafts"][str(f)] = None if box is None else list(box)
        if redraft:
            for f in [f for f, r in self.rows.items() if r.is_draft and f not in listed]:
                del self.rows[f]
                self.meta["drafts"].pop(str(f), None)
                n["dropped"] += 1
        if source and (n["added"] or n["replaced"] or "draft_source" not in self.meta):
            self.meta["draft_source"] = source | {"at": now()}
        elif source:  # nothing drafted from it: keep the old source, only fill in missing keys
            self.meta["draft_source"] = source | self.meta["draft_source"]
        return n

    def draft_box(self, frame: int):
        b = self.meta["drafts"].get(str(frame))
        return None if b is None else tuple(b)

    # ------------------------------------------------------------------ a person's decisions

    def is_reviewed(self, frame: int) -> bool:
        row = self.rows.get(frame)
        rv = self.meta["reviews"].get(str(frame))
        return bool(
            row is not None
            and not row.is_draft
            and row.checked_by
            and rv is not None
            and rv.get("sha256") == digest(row)
        )

    def decide(
        self,
        frame: int,
        who: str,
        box=None,
        visibility: str = FULL,
        note: str | None = None,
    ) -> BoxRow:
        """A person's judgement of one frame: ``box`` (None = keep the row's current box) with
        ``visibility`` full / partial, or ``visibility = not_visible`` (no box)."""
        who = who.strip()
        if not who or who.startswith("AI"):
            raise BoxError("a person's name is required to annotate (--annotator)")
        if visibility not in VISIBILITY:
            raise BoxError(f"visibility must be one of {VISIBILITY}, not {visibility!r}")
        row = self.rows.get(frame)
        if row is None:
            raise BoxError(f"frame {frame} has no row: draft it first")
        if self.is_reviewed(frame):
            raise BoxError(f"frame {frame} is reviewed: reopen it (--reopen) before editing")
        if visibility == NOT_VISIBLE:
            new_box = None
        else:
            new_box = row.box if box is None else tuple(_r1(v) for v in box)
            if new_box is None:
                raise BoxError(f"frame {frame} has no box: draw one, or mark it not visible")
            if new_box[2] <= 0 or new_box[3] <= 0:
                raise BoxError(f"frame {frame}: a box needs a positive width and height")
        notes = row.notes
        if notes.startswith("draft:"):
            notes = ""
        if note is not None:
            notes = note.strip()
        self.rows[frame] = BoxRow(frame, row.t_s, new_box, visibility, who, "", notes)
        self.meta["reviews"].pop(str(frame), None)
        draft = self.draft_box(frame)
        if visibility == NOT_VISIBLE:
            action = NOT_VISIBLE
        else:
            action = ACCEPTED if draft is not None and _same(new_box, draft) else REDRAWN
        self.meta["edits"][str(frame)] = {"action": action, "by": who, "at": now()}
        return self.rows[frame]

    def set_note(self, frame: int, who: str, note: str) -> None:
        row = self.rows[frame]
        if row.is_draft:
            raise BoxError(f"frame {frame} is still an AI draft: judge it before adding a note")
        row.notes = note.strip()  # notes are not part of the reviewed digest

    def accepted_frames(self) -> set[int]:
        """Frames whose box is the CSRT draft, accepted unchanged by a person."""
        judged = {f for f, r in self.rows.items() if not r.is_draft}
        edits = self.meta["edits"].items()
        return {int(f) for f, e in edits if e.get("action") == ACCEPTED} & judged

    # ------------------------------------------------------------------ review

    def approve(
        self, frames, reviewer: str, reviewed_on: str = "", note: str = ""
    ) -> tuple[list[int], list[int]]:
        """Mark the person-judged rows among ``frames`` reviewed by ``reviewer``. AI drafts are
        never approved (a person has to accept, redraw or mark them first): they are returned
        as the second list."""
        reviewer = reviewer.strip()
        if not reviewer or reviewer.startswith("AI"):
            raise BoxError("a reviewer's name is required to approve boxes (--reviewer)")
        missing = [f for f in frames if f not in self.rows]
        if missing:
            raise BoxError(f"no row for frames {missing}")
        done, drafts = [], []
        t = now()
        for f in frames:
            row = self.rows[f]
            if row.is_draft:
                drafts.append(f)
                continue
            row.checked_by = reviewer
            self.meta["reviews"][str(f)] = {
                "reviewer": reviewer,
                "reviewed_at": reviewed_on or t,
                "sha256": digest(row),
            }
            done.append(f)
        if done:
            what = f"{len(done)} boxes approved by {reviewer} on {reviewed_on or t}"
            self.log(reviewer, f"{what}; {note}" if note else what)
        return done, drafts

    def reopen(self, frames, who: str, why: str = "") -> list[int]:
        if not who.strip():
            raise BoxError("--reopen needs --who")
        out = []
        for f in frames:
            if f in self.rows and (self.rows[f].checked_by or str(f) in self.meta["reviews"]):
                self.rows[f].checked_by = ""
                self.meta["reviews"].pop(str(f), None)
                out.append(f)
        if out:
            self.log(who.strip(), f"boxes {out} reopened {why}".strip())
        return out

    # ------------------------------------------------------------------ evaluation and status

    def truth(self, reviewed_only: bool = True) -> dict[int, BoxRow]:
        """Rows a person judged (reviewed ones only, unless ``reviewed_only`` is False): the
        ground truth of the tracker. AI drafts never count."""
        return {
            f: r
            for f, r in sorted(self.rows.items())
            if not r.is_draft
            and r.visibility in VISIBILITY
            and (not reviewed_only or self.is_reviewed(f))
        }

    def status(self) -> dict:
        rows = list(self.rows.values())
        drafts = [r for r in rows if r.is_draft]
        human = [r for r in rows if not r.is_draft]
        edits = self.meta["edits"]

        def action(r):
            return edits.get(str(r.frame), {}).get("action", "edited by hand")

        reviewed = [r.frame for r in human if self.is_reviewed(r.frame)]
        stale = [
            r.frame
            for r in human
            if str(r.frame) in self.meta["reviews"] and not self.is_reviewed(r.frame)
        ]
        unrecorded = [
            r.frame for r in human if r.checked_by and str(r.frame) not in self.meta["reviews"]
        ]
        counts: dict[str, int] = {}
        for r in human:
            counts[action(r)] = counts.get(action(r), 0) + 1
        return {
            "rows": len(rows),
            "drafts": len(drafts),
            "draft_frames": sorted(r.frame for r in drafts),
            "drafts_no_box": sum(r.box is None for r in drafts),
            "drafts_shadow": sum(r.notes == NOTE_SHADOW for r in drafts),
            "human": len(human),
            "actions": counts,
            "partial": sum(r.visibility == PARTIAL for r in human),
            "reviewed": len(reviewed),
            "stale_reviews": stale,
            "checked_by_without_approval": unrecorded,
        }
