"""Candidate packages for review (task D-2; proposal 5.6, "Candidate package").

Every stop candidate of the configuration a reviewer receives gets its own folder
``<root>/<candidate_id>/``:

- ``candidate.json``: shot ID, start / peak / end time, score, v_ref and v_min, and quality marks:
  the share of the candidate's frames whose registration is invalid, the monitor events raised
  inside it, the background-check verdict, and the share of its frames with the car inside a
  stop-exclusion zone (each None where the pipeline has no such signal);
- ``thumb.jpg``: the peak frame, drawn by the caller's ``render(i, frame)`` (box, trajectory and
  speed curve);
- ``clip.mp4``: from ``context_s`` before the start to ``context_s`` after the end, drawn the same
  way.

``<root>/candidates.csv`` lists them all. Reviewer labels are not part of a package: a person adds
them with scripts/review_candidates.py, into ``<root>/review_labels.csv``, which a rebuilt package
leaves alone. Frames come from one forward pass over the video (``video.read_frames``), so the
frame numbers match the pipeline's.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from aerialrace.video import H264Writer, read_frames

CSV_COLUMNS = [
    "candidate_id", "shot", "configuration", "start_s", "peak_s", "end_s", "score", "v_ref",
    "v_min", "speed_unit", "quality_valid_fraction", "registration_invalid_fraction",
    "monitor_events", "background_check", "in_zone_fraction", "clip_start_s", "clip_end_s",
]  # fmt: skip
MARKER = "candidate.json"


@dataclass
class Item:
    """One candidate: its id, the fields of candidate.json and its frame span."""

    cid: str
    record: dict
    start: int
    peak: int
    end: int


def candidate_id(shot: str, k: int) -> str:
    return f"{shot}_c{k:03d}"


def frame_of(t: np.ndarray, s: float) -> int:
    """The frame whose timestamp is nearest to ``s``."""
    return int(np.clip(np.searchsorted(t, s - 1e-9), 0, len(t) - 1))


def quality_marks(
    start: int,
    end: int,
    invalid: np.ndarray | None = None,
    flags: Mapping[str, np.ndarray] | None = None,
    verdict: str | None = None,
    in_zone: np.ndarray | None = None,
) -> dict:
    """The candidate's quality marks over frames start..end (inclusive)."""
    sl = slice(start, end + 1)

    def share(x):
        return None if x is None else round(float(np.mean(np.asarray(x, bool)[sl])), 3)

    events = None if flags is None else sorted(k for k, f in flags.items() if np.any(f[sl]))
    return {
        "registration_invalid_fraction": share(invalid),
        "monitor_events": events,
        "background_check": verdict,
        "in_zone_fraction": share(in_zone),
    }


def make_items(
    shot: str,
    configuration: str,
    cands: list[dict],
    t: np.ndarray,
    unit: str,
    invalid=None,
    flags=None,
    in_zone=None,
) -> list[Item]:
    """Items for candidate dicts with start_s, peak_s, end_s, score, v_ref, v_min,
    quality_valid_fraction (as Candidate.as_dict or stops.json rows) and optionally
    background_check: {verdict, ...}."""
    items = []
    for k, x in enumerate(sorted(cands, key=lambda x: x["start_s"])):
        a, p, b = (frame_of(t, x[key]) for key in ("start_s", "peak_s", "end_s"))
        verdict = (x.get("background_check") or {}).get("verdict")
        rec = {
            "candidate_id": candidate_id(shot, k),
            "shot": shot,
            "configuration": configuration,
            **{key: round(float(x[key]), 3) for key in ("start_s", "peak_s", "end_s", "score")},
            "v_ref": _first(x, "v_ref", "v_ref_px_s", "v_ref_cs_s", digits=3),
            "v_min": _first(x, "v_min", "v_min_px_s", "v_min_cs_s", digits=4),
            "speed_unit": unit,
            "quality_valid_fraction": _first(x, "q_v", "quality_valid_fraction", digits=3),
            **quality_marks(a, b, invalid, flags, verdict, in_zone),
        }
        items.append(Item(rec["candidate_id"], rec, a, p, b))
    return items


def make_package(
    root: Path,
    items: list[Item],
    video: str | Path,
    fps: float,
    render: Callable[[int, np.ndarray], np.ndarray],
    n_frames: int,
    context_s: float = 3.0,
    clips: bool = True,
    batch: int = 8,
) -> pd.DataFrame:
    """Write one folder per item and ``candidates.csv``; return that table. Folders of earlier
    packages (with a candidate.json) that are not in ``items`` are removed; review_labels.csv
    stays."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    keep = {it.cid for it in items}
    for d in root.iterdir():
        if d.is_dir() and (d / MARKER).exists() and d.name not in keep:
            shutil.rmtree(d)
    ctx = int(round(context_s * fps))
    span = {it.cid: (max(0, it.start - ctx), min(n_frames - 1, it.end + ctx)) for it in items}
    rows = []
    for b0 in range(0, len(items), batch):  # one pass over the video per batch of candidates
        group = items[b0 : b0 + batch]
        want = sorted({i for it in group for i in range(span[it.cid][0], span[it.cid][1] + 1)})
        writers = {}
        for it in group:
            (root / it.cid).mkdir(exist_ok=True)
            if clips:
                writers[it.cid] = H264Writer(root / it.cid / "clip.mp4", fps)
            else:  # a clip of an earlier package would no longer match
                (root / it.cid / "clip.mp4").unlink(missing_ok=True)
        times = {}
        for i, ts, frame in read_frames(video, want):
            drawn = None
            for it in group:
                a, b = span[it.cid]
                if not a <= i <= b:
                    continue
                if drawn is None:
                    drawn = render(i, frame)
                if clips:
                    writers[it.cid].write(drawn)
                if i == it.peak:
                    thumb = str(root / it.cid / "thumb.jpg")
                    cv2.imwrite(thumb, drawn, [cv2.IMWRITE_JPEG_QUALITY, 90])
                times.setdefault(it.cid, []).append(ts)
        for w in writers.values():
            w.close()
        for it in group:
            ts = times.get(it.cid, [np.nan])
            rec = it.record | {
                "clip_frames": list(span[it.cid]),
                "clip_start_s": round(float(ts[0]), 3),
                "clip_end_s": round(float(ts[-1]), 3),
                "thumb": "thumb.jpg",
                "clip": "clip.mp4" if clips else None,
                "reviewer_label": None,  # added by a person: scripts/review_candidates.py
            }
            (root / it.cid / MARKER).write_text(json.dumps(rec, indent=2))
            rows.append({c: _cell(rec.get(c)) for c in CSV_COLUMNS})
    table = pd.DataFrame(rows, columns=CSV_COLUMNS)
    table.to_csv(root / "candidates.csv", index=False)
    return table


def _first(x: dict, *keys: str, digits: int):
    """The first of ``keys`` that ``x`` has, rounded (candidate rows name it differently)."""
    v = next((x[k] for k in keys if x.get(k) is not None), None)
    return None if v is None else round(float(v), digits)


def _cell(v):
    return ";".join(v) if isinstance(v, list) else v


def simple_render(
    t: np.ndarray,
    speed: np.ndarray,
    spans: list[tuple[float, float]],
    boxes: np.ndarray | None = None,
    trail: Callable[[int], np.ndarray | None] | None = None,
    unit: str = "px_ref/s",
    title: str = "",
    width: int = 1280,
) -> Callable[[int, np.ndarray], np.ndarray]:
    """A drawing for shots without the real pipeline's review renderer (synthetic Stage D):
    the measured box, the recent trajectory (``trail(i)``: points in frame i's pixels), and a
    speed strip with the candidates shaded and the current time marked."""
    vmax = float(np.nanmax(speed)) if np.isfinite(speed).any() else 1.0
    vmax = max(vmax, 1e-6) * 1.1

    def render(i: int, frame: np.ndarray) -> np.ndarray:
        s = width / frame.shape[1]
        img = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if trail is not None:
            pts = trail(i)
            if pts is not None and len(pts) > 1:
                ok = np.all(np.isfinite(pts), axis=1)
                if ok.sum() > 1:
                    q = np.round(pts[ok] * s).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(img, [q], False, (0, 200, 255), 2, cv2.LINE_AA)
        if boxes is not None and i < len(boxes) and np.all(np.isfinite(boxes[i])):
            x, y, w, h = (boxes[i] * s).astype(int)
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 220, 0), 2, cv2.LINE_AA)
        strip_h, w = 120, img.shape[1]
        strip = np.full((strip_h, w, 3), 245, np.uint8)
        for a, b in spans:
            cv2.rectangle(strip, (_x(a, t, w), 0), (_x(b, t, w), strip_h - 1), (210, 210, 255), -1)
        ok = np.isfinite(speed)
        if ok.sum() > 1:
            xs = [_x(v, t, w) for v in t[ok]]
            pts = np.c_[xs, strip_h - 8 - (speed[ok] / vmax * (strip_h - 20))].astype(np.int32)
            cv2.polylines(strip, [pts.reshape(-1, 1, 2)], False, (90, 60, 30), 2)
        cv2.line(strip, (_x(t[i], t, w), 0), (_x(t[i], t, w), strip_h - 1), (0, 0, 200), 2)
        v = speed[i]
        now = f"speed {v:.0f} {unit}" if np.isfinite(v) else "no estimate"
        label = f"{title}  t={t[i]:.2f} s  {now}"
        cv2.putText(strip, label, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1,
                    cv2.LINE_AA)  # fmt: skip
        return np.vstack([img, strip])

    return render


def _x(tt: float, t: np.ndarray, width: int) -> int:
    """Column of time ``tt`` on a speed strip spanning the shot."""
    span = max(float(t[-1] - t[0]), 1e-6)
    return int(round((tt - t[0]) / span * (width - 1)))
