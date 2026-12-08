"""Candidate real stops of race cars, per shot, for a person to confirm (task 0-3).

    python scripts/stop_candidates.py                     # every shot of configs/splits.yaml
    python scripts/stop_candidates.py --shots shot01 hua2
    # then:  python scripts/confirm_stops.py --shot shot01 --annotator "Name"

Boxes: the shot's car-box table under 人工标注/赛车标注/<key>/ (reviewed boxes of race cars on
sampled frames; AI drafts for a few shots, said in the output) or, for shots without one, a
local detector on frames every --step-s (default: the multi-view YOLOX-S fine-tune, which never
saw bend_race or karting). Camera motion between samples: ORB features. A car that stays at one
place on the ground for >= 1 s (protocol section 8, T_d) is a candidate
(aerialrace.stop_candidates).
The place's region class comes from the nearest reviewed region mask, carried by ORB features.

Writes, per shot, under data/annotations/<shot>/:
  stop_candidates.csv     one row per candidate (decision columns empty until confirmed)
  stop_candidates/<id>.jpg  evidence: the frame with the place circled, and crops before,
                          during and after (images: git-ignored)
  stops.csv               created with its header if missing (confirmed stops go here)
Times are in the time base of the video the boxes belong to (column time_base): for screen
recordings that is the original recording, not the analysis copy.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from aerialrace import landmark_draft as LD
from aerialrace import regions as R
from aerialrace import stop_candidates as SC
from aerialrace.config import resolve
from aerialrace.detection import DetectorSpec, load_detector, tiled_detect
from aerialrace.region_store import VideoDir
from aerialrace.shots import load_shots
from aerialrace.video import probe, read_frames

BOXES = "人工标注/赛车标注"
EVENTS = "人工标注/专项事件标注"  # event annotations; their "stopped..." events become candidates
REGIONS = "人工标注/区域标注"
OUT = "data/annotations"
CACHE = "outputs/stop_candidates"
DETECTOR = "人工标注/training_runs/20261017_multiview_s/runs/final/model.onnx"
# registry shot -> folder name under BOXES / REGIONS (the newer clips kept their Chinese names)
KEYS = {"topdown": "航拍俯视赛道赛车", "woodland": "航拍林地赛道赛车",
        "track_parking": "航拍赛道与停车场赛车"}  # fmt: skip
CAND_COLUMNS = ["cand_id", "start_frame", "end_frame", "start_s", "end_s", "duration_s",
                "x", "y", "w", "h", "start_evidence", "end_evidence", "speed_before_cs",
                "speed_after_cs", "region", "box_source", "time_base", "decision", "context",
                "in_pit_or_grid", "decided_by", "decided_on", "notes"]  # fmt: skip
STOP_COLUMNS = ["stop_id", "start_s", "end_s", "context", "in_pit_or_grid", "annotator",
                "checked_by", "notes"]  # fmt: skip
REGION_NAMES = {c.id: c.name for c in R.CLASSES}


# ---------------------------------------------------------------------- samples


def table_samples(key: str) -> tuple[list[SC.Sample], dict, str, str]:
    """Samples from a car-box table: every sampled frame (frames/), boxes from the table."""
    d = resolve(BOXES) / key
    tables = sorted((d / "annotations").glob("*box*.csv"))
    if not tables:
        raise FileNotFoundError(f"no car-box table under {d}/annotations")
    with tables[0].open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    video = rows[0]["video"] if rows else ""
    fps = probe(resolve(video)).fps if video else 0.0
    status = sorted({r.get("annotation_status") or r.get("review_status") or "" for r in rows})
    frames = sorted(int(p.stem) for p in (d / "frames").glob("*.jpg"))
    by_frame: dict[int, list] = {}
    times: dict[int, float] = {}
    for r in rows:
        f = int(r["frame"])
        by_frame.setdefault(f, []).append(tuple(float(r[k]) for k in ("x", "y", "w", "h")))
        if r.get("time_s"):
            times[f] = float(r["time_s"])
    images = {f: d / "frames" / f"{f:06d}.jpg" for f in frames}
    out = []
    for f in frames:
        h, w = cv2.imread(str(images[f])).shape[:2]
        t = times.get(f, f / fps if fps else float(f))
        out.append(SC.Sample(f, round(t, 3), (w, h), by_frame.get(f, [])))
    src = f"{os.path.relpath(tables[0], resolve('.'))} ({'; '.join(status)})"
    return out, images, src, video


def detector_samples(shot, step_s: float, weights: str, score: float):
    """Samples from a detector on frames every ``step_s`` of the shot's video (cached)."""
    video = resolve(shot.video)
    info = probe(video)
    step = max(1, round(step_s * info.fps))
    cache = resolve(CACHE) / shot.name
    (cache / "frames").mkdir(parents=True, exist_ok=True)
    det_file = cache / "detections.json"
    wanted = list(range(0, info.frame_count, step))
    dets = json.loads(det_file.read_text()) if det_file.exists() else {}
    spec = DetectorSpec(
        weights=str(resolve(weights)), score_threshold=score, name=Path(weights).parent.name
    )
    detector = None
    images, out = {}, []
    for idx, t, img in read_frames(video, wanted):
        path = cache / "frames" / f"{idx:06d}.jpg"
        if not path.exists():
            cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        images[idx] = path
        if str(idx) not in dets:
            detector = detector or load_detector(spec)
            res = tiled_detect(detector, img, spec)
            dets[str(idx)] = [[*d.box, d.score] for d in res.detections]
            det_file.write_text(json.dumps(dets))
        boxes = [tuple(b[:4]) for b in dets[str(idx)] if b[4] >= score]
        out.append(SC.Sample(idx, round(t, 3), (info.width, info.height), boxes))
    src = f"detector {weights} (car, score >= {score}), every {step_s} s"
    return out, images, src, shot.video


# ---------------------------------------------------------------------- same car?


def box_patch(img: np.ndarray, centre, half: float, size: int = 32) -> np.ndarray:
    """The square around ``centre`` (half side ``half``), resampled to ``size`` x ``size``."""
    cx, cy = centre
    src = np.float32([[cx - half, cy - half], [cx + half, cy - half],
                      [cx + half, cy + half], [cx - half, cy + half]])  # fmt: skip
    dst = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (size, size)).astype(np.float32)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


def same_car_check(samples, imgs, homs, min_ncc: float):
    """``same(k, i, j)`` for aerialrace.stop_candidates.episodes: the patch of box i in sample k
    and the patch at the same ground place in sample k+1 correlate >= ``min_ncc``."""

    def same(k, i, j):
        bi = samples[k].boxes[i]  # the place of i carried into k+1, not j's centre
        half = 0.6 * max(bi[2], bi[3])
        here = box_patch(imgs[k], SC.centre(bi), half)
        there = box_patch(imgs[k + 1], SC.carry(homs[k], SC.centre(bi)), half)
        return ncc(here, there) >= min_ncc

    return same


# ---------------------------------------------------------------------- regions


class Regions:
    """Region class at a point, from the reviewed region mask nearest in time."""

    def __init__(self, key: str | None):
        self.vd = VideoDir(resolve(REGIONS), key) if key else None
        self.masks = []
        if self.vd is not None and self.vd.dir.is_dir():
            for m in self.vd.frames():
                if self.vd.mask_path(m).exists() and R.usable_for_training(
                    self.vd.record(m), R.load_mask(self.vd.mask_path(m))
                ):
                    self.masks.append(m)

    def at(self, frame: int, img: np.ndarray, p) -> str:
        if not self.masks:
            return "unknown (no reviewed region mask)"
        m = min(self.masks, key=lambda g: abs(g - frame))
        labels = R.load_mask(self.vd.mask_path(m))
        src = cv2.imread(str(self.vd.frame_path(m)))
        H = None if src is None else LD.feature_homography(img, src)  # sample -> mask frame
        if H is None:
            return "unknown (mask not carried)"
        q = SC.carry(H, p)
        if not (0 <= q[0] < labels.shape[1] and 0 <= q[1] < labels.shape[0]):
            return "unknown (outside the mask)"
        k = int(labels[int(q[1]), int(q[0])])
        return REGION_NAMES.get(k, "unlabelled")


# ---------------------------------------------------------------------- evidence images


def evidence(samples, images, homs, ep: SC.Episode, path: Path) -> None:
    """Frame thumbnail with the place circled, and crops around it from two samples before to
    two after, each carried into its sample through the camera motion."""
    k0, k1 = ep.first, ep.last
    b0 = samples[k0].boxes[ep.boxes[0]]
    s = SC.car_size(b0)
    place = {k0: SC.centre(b0)}
    for k in range(k0, min(len(samples) - 1, k1 + 2)):
        if homs[k] is None or k not in place:
            break
        place[k + 1] = SC.carry(homs[k], place[k])
    for k in range(k0, max(0, k0 - 2), -1):
        if homs[k - 1] is None or k not in place:
            break
        place[k - 1] = SC.carry(np.linalg.inv(homs[k - 1]), place[k])
    half = int(max(80, 3 * s))
    tiles = []
    for k in sorted(place):
        img = cv2.imread(str(images[samples[k].frame]))
        c = place[k]
        crop, x0, y0 = _crop(img, c, half)
        if k0 <= k <= k1 and ep.boxes[k - k0] is not None:
            b = samples[k].boxes[ep.boxes[k - k0]]
            p0 = (int(b[0] - x0), int(b[1] - y0))
            p1 = (int(b[0] + b[2] - x0), int(b[1] + b[3] - y0))
            cv2.rectangle(crop, p0, p1, (0, 230, 255), 2)
        crop = cv2.resize(crop, (240, 240), interpolation=cv2.INTER_AREA)
        tag = "STOPPED" if k0 <= k <= k1 else ("before" if k < k0 else "after")
        _text(crop, f"{samples[k].t:.1f}s {tag}", (6, 20))
        tiles.append(crop)
    row = np.hstack(tiles)
    full = cv2.imread(str(images[samples[k0].frame]))
    sc = row.shape[1] / full.shape[1]
    thumb = cv2.resize(full, (row.shape[1], int(full.shape[0] * sc)), interpolation=cv2.INTER_AREA)
    cv2.circle(thumb, (int(place[k0][0] * sc), int(place[k0][1] * sc)), max(12, int(2 * s * sc)),
               (0, 230, 255), 2)  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack([thumb, row]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def _crop(img, c, half):
    x0, y0 = int(round(c[0])) - half, int(round(c[1])) - half
    pad = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    x0c = int(np.clip(x0 + half, 0, pad.shape[1] - 2 * half))
    y0c = int(np.clip(y0 + half, 0, pad.shape[0] - 2 * half))
    return pad[y0c : y0c + 2 * half, x0c : x0c + 2 * half].copy(), x0c - half, y0c - half


def _text(img, text, org):
    (w, h), b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    img[max(0, org[1] - h - 4) : org[1] + b + 2, max(0, org[0] - 3) : org[0] + w + 3] //= 3
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------- event annotations


def event_candidates(shot, out: Path) -> list[dict]:
    """Stopped events of the shot's event annotation (e.g. Solberg's E5) as candidates: a
    person still confirms them, since the annotation may be a draft and the place may be off
    the road. Evidence: six frames of the registry video from 1 s before to the end."""
    path = resolve(EVENTS) / shot.name / "events.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        events = [r for r in csv.DictReader(fh) if r["type"].startswith("stopped")]
    video = resolve(shot.video)
    fps = probe(video).fps
    rows = []
    for n, e in enumerate(events, 1):
        a, b = int(e["start_frame"]), int(e["end_frame"])
        frames = np.linspace(max(0, a - round(fps)), b, 6).round().astype(int)
        tiles = []
        for idx, t, img in read_frames(video, frames):
            tile = cv2.resize(img, (480, int(480 * img.shape[0] / img.shape[1])))
            _text(tile, f"{t:.2f}s{'  STOPPED?' if idx >= a else '  before'}", (6, 22))
            tiles.append(tile)
        grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])]) if len(tiles) == 6 else None
        cid = f"e{n:02d}"
        if grid is not None:
            cv2.imwrite(
                str(out / "stop_candidates" / f"{cid}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88]
            )
        rows.append({
            "cand_id": cid, "start_frame": a, "end_frame": b, "start_s": e["start_s"],
            "end_s": e["end_s"], "duration_s": round(float(e["end_s"]) - float(e["start_s"]), 2),
            "start_evidence": f"event annotation {e['event_id']} ({e['type']})",
            "end_evidence": e.get("notes", "")[:120], "region": "see the event notes",
            "box_source": os.path.relpath(path, resolve(".")), "time_base": shot.video,
        })  # fmt: skip
    return rows


# ---------------------------------------------------------------------- per shot


def run(shot, args) -> dict:
    out = resolve(OUT) / shot.name
    path = out / "stop_candidates.csv"
    if path.exists() and any(r.get("decision") for r in _read(path)):
        # checked before anything is drawn: the evidence images the decisions rest on stay as
        # they were
        print(f"{shot.name}: {path} already has decisions; nothing rewritten (move it to redo)")
        return {"shot": shot.name, "kept": True}
    key = KEYS.get(shot.name, shot.name)
    if (resolve(BOXES) / key / "annotations").is_dir():
        samples, images, source, base = table_samples(key)
    else:
        samples, images, source, base = detector_samples(
            shot, args.step_s, args.weights, args.score
        )
    imgs = [cv2.imread(str(images[s.frame])) for s in samples]
    homs = [LD.feature_homography(a, b) for a, b in zip(imgs[:-1], imgs[1:], strict=True)]
    same = same_car_check(samples, imgs, homs, args.min_ncc)
    eps = SC.episodes(samples, homs, args.min_stop_s, same=same)
    regions = Regions(key)
    (out / "stop_candidates").mkdir(parents=True, exist_ok=True)
    rows = []
    for n, ep in enumerate(sorted(eps, key=lambda e: (SC.rank(e), samples[e.first].t)), 1):
        b = samples[ep.first].boxes[ep.boxes[0]]
        img = cv2.imread(str(images[samples[ep.first].frame]))
        foot = (b[0] + b[2] / 2, b[1] + b[3])
        cid = f"c{n:02d}"
        rows.append({
            "cand_id": cid, "start_frame": samples[ep.first].frame,
            "end_frame": samples[ep.last].frame, "start_s": samples[ep.first].t,
            "end_s": samples[ep.last].t,
            "duration_s": round(samples[ep.last].t - samples[ep.first].t, 2),
            **{k: round(v, 1) for k, v in zip("xywh", b, strict=True)},
            "start_evidence": ep.start, "end_evidence": ep.end,
            "speed_before_cs": ep.speed_before, "speed_after_cs": ep.speed_after,
            "region": regions.at(samples[ep.first].frame, img, foot),
            "box_source": source, "time_base": base,
        })  # fmt: skip
        evidence(samples, images, homs, ep, out / "stop_candidates" / f"{cid}.jpg")
    rows += event_candidates(shot, out)
    _write(path, CAND_COLUMNS, rows)
    stops = out / "stops.csv"
    if not stops.exists():
        _write(stops, STOP_COLUMNS, [])
    gaps = sum(h is None for h in homs)
    print(f"{shot.name:15s} {len(samples):3d} samples ({gaps} without camera motion), "
          f"{len(rows):2d} candidates -> {path}")  # fmt: skip
    return {"shot": shot.name, "samples": len(samples), "motion_gaps": gaps,
            "candidates": len(rows), "source": source}  # fmt: skip


def _read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write(path: Path, cols: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows({c: r.get(c, "") for c in cols} for r in rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shots", nargs="+", default=None, help="default: every registered shot")
    ap.add_argument("--min-stop-s", type=float, default=1.0, help="protocol section 8: T_d")
    ap.add_argument("--step-s", type=float, default=0.5, help="detector shots: sample spacing")
    ap.add_argument("--weights", default=DETECTOR)
    ap.add_argument("--score", type=float, default=0.4)
    ap.add_argument("--min-ncc", type=float, default=0.6, help="same car between two samples")
    args = ap.parse_args()
    reg = load_shots()
    names = args.shots or list(reg.shots)
    report = [run(reg.shots[n], args) for n in names]
    print(f"{sum(r.get('candidates', 0) for r in report)} candidates in {len(report)} shots")
    return 0


if __name__ == "__main__":
    sys.exit(main())
