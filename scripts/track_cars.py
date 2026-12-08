"""Track every car in a video: per-frame boxes -> track IDs, with identity doubt marked.

    python scripts/track_cars.py VIDEO --shot NAME --source detector --detector-weights M.onnx
           [--detector-format yolox|yolov8] [--detector-classes car,truck] [--tile 640]
    python scripts/track_cars.py VIDEO --shot NAME --source motion
    python scripts/track_cars.py --config configs/generated/<shot>.yaml --shot <shot>
           (reads ``multi_shots.<shot>``, written by scripts/prepare_video.py)
    python scripts/track_cars.py ... --export ID    (after a run: one track -> real_shots draft)

Sources, never mixed:
  detector  a local ONNX detection model (aerialrace.detection), tiled for small cars. The
            project ships no model: without weights this stops with the reason.
  motion    moving-object candidates (motion-compensated frame differencing). **These are not
            car detections**: the outputs say "moving-object tracks". Useful to look at
            association on a video before a detector exists, not to count cars.

Each frame: the background's frame-to-frame registration (``registration`` config, with the
entry's own ``registration`` overrides as in run_real_shot.py) gives H_{t<-t-1}. A failed fit,
or an inlier ratio below 0.3, is treated as a possible cut: every track ends (no ID crosses it).
Then the boxes go to ``tracking.multi.MultiTracker``, which marks identities as uncertain
(ambiguous match, overlap, resumed after a gap, unknown motion).

Outputs (outputs/multi/<shot>/; an earlier run needs --force):
  tracks.csv            per frame and track: box, score, source, state, identity_uncertain, reasons
  identity_events.csv   ambiguous / overlap / resumed / resume_refused / ended, with frame and track
  detections.csv        the per-frame boxes given to the tracker, with their source
  summary.json, report.md
  tracks_sheet.jpg      frames every --sheet-every-s seconds with the track IDs
  tracks.mp4            (--video-out) the whole run with IDs, 1280 px wide
  race_area_events.csv  (--race-area) "left the race area" candidates: track, last frame inside,
                        first frame outside, zone, position; previews in race_area_events/.
                        With --race-area, tracks.csv and detections.csv get a ``zone`` column;
                        no row is removed.

Tracks are not events: stops, leaving the road and vanishing need the event logic and a person.
No ground truth exists for these videos, so tracking quality is not measured here.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from aerialrace import runinfo
from aerialrace.config import DEFAULT_CONFIG, PROJECT_ROOT, deep_merge, load_config, resolve
from aerialrace.detection import DetectorSpec, DetectorUnavailable, load_detector, tiled_detect
from aerialrace.prepare import blobs, motion_map, overlay_mask
from aerialrace.race_area import RaceAreaError, left_area_events, load_race_area
from aerialrace.race_area import draw as draw_area
from aerialrace.registration.frame2frame import FrameToFrameRegistrar
from aerialrace.tracking.multi import Box2, MultiTracker, MultiTrackParams
from aerialrace.video import H264Writer, iter_frames, probe

GAP = 3
CUT_INLIER_RATIO = 0.3
COLOURS = {"certain": (80, 220, 80), "uncertain": (0, 165, 255), "lost": (170, 170, 170)}


class MotionSource:
    """Moving-object candidates per frame from a rolling buffer (aerialrace.prepare)."""

    def __init__(self, width: int, overlays, frame_shape, work_width: int = 1280):
        self.scale = min(1.0, work_width / width)
        self.small: deque = deque(maxlen=2 * GAP + 1)
        self.steps: deque = deque(maxlen=2 * GAP + 1)
        padded = [(x - 0.25 * w, y - 0.25 * h, 1.5 * w, 1.5 * h) for x, y, w, h in overlays]
        m = overlay_mask(frame_shape[:2], padded)
        self.blocked = None
        if m is not None:
            sw = int(round(frame_shape[1] * self.scale))
            sh = int(round(frame_shape[0] * self.scale))
            self.blocked = cv2.resize(m, (sw, sh), interpolation=cv2.INTER_NEAREST)
        self.min_size = max(8.0, 0.004 * width)

    def reset(self) -> None:
        self.small.clear()
        self.steps.clear()

    def boxes(self, frame, step_H) -> list[Box2]:
        self.small.append(
            cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        )
        self.steps.append(step_H)
        if len(self.small) < 2 * GAP + 1:
            return []
        small, steps = list(self.small), [None, *list(self.steps)[1:]]
        m, thr, valid = motion_map(small, steps, len(small) - 1, GAP, self.scale)
        if m is None:
            return []
        out = []
        for box, motion in blobs(m, thr, valid, self.scale, self.blocked, 12.0, 0.05):
            if np.sqrt(box[2] * box[3]) < self.min_size:
                continue
            out.append(
                Box2(
                    tuple(float(v) for v in box),
                    float(1 - 1 / max(motion, 1.0)),
                    "motion",
                    "moving object",
                )
            )
        return out


def detector_spec(args, entry: dict) -> DetectorSpec | None:
    cfg = dict(entry.get("detector") or {})
    if args.detector_weights:
        cfg["weights"] = args.detector_weights
    for key, val in (
        ("format", args.detector_format),
        ("input_size", args.detector_input),
        ("score_threshold", args.detector_score),
        ("tile", args.tile),
        ("names_file", args.detector_names),
    ):
        if val is not None:
            cfg[key] = val
    if args.detector_classes:
        cfg["classes"] = [c.strip() for c in args.detector_classes.split(",") if c.strip()]
    if args.no_full_frame:
        cfg["full_frame"] = False
    return DetectorSpec.from_config(cfg)


def draw(frame, rows, scale, title):
    img = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for r in rows:
        key = (
            "lost"
            if r["state"] == "lost"
            else ("uncertain" if r["identity_uncertain"] else "certain")
        )
        col = COLOURS[key]
        x, y, w, h = (r[k] * scale for k in ("x", "y", "w", "h"))
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), col, 2)
        txt = f"#{r['track_id']}" + ("?" if r["identity_uncertain"] else "")
        cv2.putText(
            img, txt, (int(x), max(12, int(y) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4
        )
        cv2.putText(img, txt, (int(x), max(12, int(y) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


def track_summary(tracks: pd.DataFrame, events: pd.DataFrame, fps: float) -> list[dict]:
    out = []
    for tid, g in tracks.groupby("track_id"):
        ev = events[events.track == tid] if len(events) else events
        out.append(
            {
                "track_id": int(tid),
                "first_frame": int(g.frame.min()),
                "last_frame": int(g.frame.max()),
                "matched_frames": int(g.matched.sum()),
                "duration_s": round((g.frame.max() - g.frame.min() + 1) / fps, 2),
                "uncertain_frames": int(g.identity_uncertain.sum()),
                "uncertain_reasons": sorted(
                    {r.split(":")[0] for rs in g.reasons if rs for r in rs.split(";")}
                ),
                "ended": (
                    ev[ev.reason == "ended"].detail.iloc[-1]
                    if len(ev) and (ev.reason == "ended").any()
                    else "video end"
                ),
            }
        )
    return out


def write_report(path: Path, s: dict) -> None:
    src = s["source"]
    what = (
        "**car tracks from the detector** `" + s["detector"]["name"] + "`"
        if src == "detector"
        else "**moving-object tracks** (motion candidates, NOT car detections)"
    )
    L = [
        f"# Multi-object tracks: `{s['shot']}`",
        "",
        f"Generated {s['generated_at']} by `scripts/track_cars.py` from `{s['video']}`, frames "
        f"{s['frames'][0]}-{s['frames'][1]} ({s['fps']:.2f} fps). These are {what}.",
        "",
        "**Not measured:** no ground truth exists for this video, so detection and tracking "
        "quality "
        "are not quantified (未定量验证). Tracks are not events: a stop, a departure from the road "
        "or a vanishing car needs the event logic and a person.",
        "",
    ]
    if src == "detector":
        d = s["detector"]
        L += [
            "## Detector",
            "",
            f"- weights `{d['weights']}` (sha256 `{d['sha256'][:16]}...`), "
            f"format {d['format']}, input {d['input_size']}, classes {d['classes']}, score >= "
            f"{d['score_threshold']}, tiles {d['tile']} px (overlap {d['tile_overlap']}), whole "
            f"frame too: {d['full_frame']}",
            "- licence and origin of the weights: as recorded by the user (`data/SOURCES.md`); "
            "this tool cannot check them.",
            "",
        ]
    L += [
        "## Run",
        "",
        f"- boxes per frame: median {s['boxes_per_frame_median']}, max {s['boxes_per_frame_max']}",
        f"- possible cuts (registration failed or inlier ratio < {CUT_INLIER_RATIO}; every track "
        f"ends there): {s['cuts'] or 'none'}",
        f"- tracks confirmed: {len(s['tracks'])}; identity events: {s['event_counts']}",
        "",
        "## Tracks",
        "",
        "| track | frames | matched | duration s | uncertain frames | reasons | ended |",
        "|---|---|---|---|---|---|---|",
    ]
    L += [
        f"| {t['track_id']} | {t['first_frame']}-{t['last_frame']} | {t['matched_frames']} | "
        f"{t['duration_s']} | {t['uncertain_frames']} | "
        f"{', '.join(t['uncertain_reasons']) or '-'} | "
        f"{t['ended']} |"
        for t in s["tracks"]
    ]
    L += [
        "",
        "## Reading the identity flags",
        "",
        "- `ambiguous`: another box or track was almost as good a match: the ID may have jumped.",
        "- `overlap`: two tracks overlap (crossing cars, or one box covering two cars).",
        "- `resumed`: matched again after a gap: the same car is likely, not certain.",
        "- `resume_refused`: colours differed after a gap, so a new ID was started instead.",
        "- `no_motion`: camera motion unknown for the frame.",
        "",
        "From the first uncertain frame on, treat a track's identity as unconfirmed until a person "
        "checks it (`tracks_sheet.jpg`, `tracks.mp4`).",
        "",
        "## Next",
        "",
        "To follow one car with the full single-target pipeline (monitor, re-acquisition, stop "
        "candidates):",
        "",
        "```bash",
        f"python scripts/track_cars.py {s['cli_hint']} --export <track id>",
        f"python scripts/pick_box.py --config configs/generated/{s['shot']}_track<id>.yaml "
        f"--shot {s['shot']}_track<id> --write",
        f"python scripts/run_real_shot.py --config configs/generated/{s['shot']}_track<id>.yaml "
        f"--shot {s['shot']}_track<id>",
        "```",
    ]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def export_track(out_dir: Path, shot: str, tid: int, base: Path, force: bool) -> Path:
    tr = pd.read_csv(out_dir / "tracks.csv")
    summ = json.loads((out_dir / "summary.json").read_text())
    g = tr[(tr.track_id == tid) & tr.matched]
    if g.empty:
        raise SystemExit(f"track {tid} has no matched frame in {out_dir / 'tracks.csv'}")
    first = g.sort_values("frame").iloc[0]
    reasons = sorted(
        {
            r.split(":")[0]
            for rs in tr[tr.track_id == tid].reasons.dropna()
            for r in str(rs).split(";")
            if r
        }
    )
    name = f"{shot}_track{tid}"
    path = PROJECT_ROOT / "configs" / "generated" / f"{name}.yaml"
    if path.exists() and not force:
        raise SystemExit(f"{path} exists (use --force to replace this draft)")
    base_cfg = load_config(base)
    taken = base_cfg.get("real_shots", {})
    entry = (base_cfg.get("multi_shots") or {}).get(shot) or {}
    if name in taken:
        raise SystemExit(f"real_shots.{name} already exists in the base config")
    rel_base = os.path.relpath(base.resolve(), path.parent.resolve())
    kind = (
        "car track from detector"
        if summ["source"] == "detector"
        else "MOVING-OBJECT track (not a car detection)"
    )
    box = [int(round(first[k])) for k in ("x", "y", "w", "h")]
    out_txt = Path(os.path.relpath(out_dir.resolve(), PROJECT_ROOT)).as_posix()
    over = json.dumps([[int(round(v)) for v in b] for b in summ["overlay_boxes"]])
    lines = [
        f"# GENERATED DRAFT by scripts/track_cars.py --export {tid}, "
        f"{dt.datetime.now():%Y-%m-%d %H:%M}. NOT reviewed by a person.",
        f"# Track {tid} of {out_txt}/ ({kind}); identity flags on this track: "
        f"{', '.join(reasons) or 'none'}. Check the box before running:",
        f"#   python scripts/pick_box.py --config <this file> --shot {name} --write",
        f"extends: {rel_base}",
        "",
        "real_shots:",
        f"  {name}:",
        f"    video: {summ['video']}   # measured: the input file",
        f"    init_frame: {int(first.frame)}   # suggestion: first matched frame of the track",
        f"    init_box: [{', '.join(map(str, box))}]   # suggestion from the track; redraw",
        "    reinit_boxes: {}   # reviewer input: none yet",
        "    end_frame: null   # null = to the end of the video",
        f"    overlay_boxes: {over}   # as used for tracking",
        "    hidden_spans: []   # reviewer input",
        f"    car_length_px: {int(round(max(box[2], box[3])))}   # estimate: longer box side",
        "    approx_px_per_m: null   # unknown scale: no km/h",
        "    car_size_m: null   # unknown: local speeds stay in car sizes/s",
        "    # reference: not set (frame0); set local for a zooming / orbiting camera",
    ]
    if entry.get("registration"):  # the multi_shots entry's overrides, as used for tracking
        reg = yaml.safe_dump({"registration": entry["registration"]}, default_flow_style=None)
        lines += [f"    {ln}" for ln in reg.splitlines()]
    text = "\n".join([*lines, ""])
    path.write_text(text, encoding="utf-8")
    load_config(path)
    return path


def tag_zones(area, df: pd.DataFrame) -> list[str]:
    """Zone of each row's box centre; "unknown" where the area cannot be placed on that frame."""
    out = ["unknown"] * len(df)
    pos = {i: k for k, i in enumerate(df.index)}
    for f, g in df.groupby("frame"):
        try:
            zs = area.zone_of(int(f), list(zip(g.x + g.w / 2, g.y + g.h / 2, strict=True)))
        except RaceAreaError:
            continue
        for i, z in zip(g.index, zs, strict=True):
            out[pos[i]] = z or "in_area"
    return out


def area_previews(video, area, tracks: pd.DataFrame, left: list[dict], out: Path) -> None:
    """One image per candidate: the last frame inside and the first frame outside, side by side."""
    if not left:
        return
    out.mkdir(parents=True, exist_ok=True)
    want = {e["last_inside_frame"] for e in left} | {e["first_outside_frame"] for e in left}
    frames = {i: img for i, _, img in iter_frames(video, start=min(want), stop=max(want) + 1)
              if i in want}  # fmt: skip
    for e in left:
        tiles = []
        for f in (e["last_inside_frame"], e["first_outside_frame"]):
            img = frames[f].copy()
            s = min(1.0, 1280 / img.shape[1])
            vis = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            try:
                vis = draw_area(vis, area, f, s)
            except RaceAreaError:
                pass
            r = tracks[(tracks.track_id == e["track_id"]) & (tracks.frame == f)].iloc[0]
            x, y, w, h = (int(round(v * s)) for v in (r.x, r.y, r.w, r.h))
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.putText(vis, f"track {e['track_id']} frame {f} {r.zone}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)  # fmt: skip
            tiles.append(vis)
        h = min(t.shape[0] for t in tiles)
        cv2.imwrite(
            str(out / f"track{e['track_id']}_frame{e['first_outside_frame']}.jpg"),
            np.hstack([t[:h] for t in tiles]),
            [cv2.IMWRITE_JPEG_QUALITY, 88],
        )


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video", nargs="?", help="video path (or take it from --config / multi_shots)")
    ap.add_argument("--shot", required=True, help="name; output folder outputs/multi/<shot>")
    ap.add_argument(
        "--config", default=None, help="config with multi_shots.<shot> (a prepare_video draft)"
    )
    ap.add_argument("--source", choices=("detector", "motion"), default=None)
    ap.add_argument("--detector-weights", default=None)
    ap.add_argument("--detector-format", choices=("yolox", "yolov8"), default=None)
    ap.add_argument("--detector-classes", default=None, help="comma-separated, e.g. car,truck")
    ap.add_argument("--detector-names", default=None, help="class names file (default COCO-80)")
    ap.add_argument("--detector-input", type=int, default=None)
    ap.add_argument("--detector-score", type=float, default=None)
    ap.add_argument("--tile", type=int, default=None, help="tile side in px (0 = whole frame only)")
    ap.add_argument("--no-full-frame", action="store_true")
    ap.add_argument("--detect-every", type=int, default=1, help="run the detector every N frames")
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--end", type=int, default=None, help="last frame (inclusive)")
    ap.add_argument("--sheet-every-s", type=float, default=2.0)
    ap.add_argument("--video-out", action="store_true", help="also write tracks.mp4")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument(
        "--export", type=int, default=None, help="write a real_shots draft for this track"
    )
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--race-area",
        default=None,
        help="optional race-area YAML: every track row and detection gets a zone (nothing is "
        "removed) and 'left the race area' candidates are written",
    )
    ap.add_argument("--area-min-frames", type=int, default=3)
    args = ap.parse_args()

    base = resolve(args.config) if args.config else DEFAULT_CONFIG
    cfg = load_config(base)
    runinfo.configure(
        cfg, config_path=base, args=args, roots=[resolve(args.out_dir)] if args.out_dir else None
    )
    entry = dict((cfg.get("multi_shots") or {}).get(args.shot) or {})
    out_dir = (
        resolve(args.out_dir)
        if args.out_dir
        else resolve(cfg["paths"]["outputs"]) / "multi" / args.shot
    )
    if args.export is not None:
        print("draft:", export_track(out_dir, args.shot, args.export, base, args.force))
        return 0

    video = args.video or entry.get("video")
    if not video:
        ap.error("give a video path, or a --config with multi_shots.<shot>.video")
    video = (
        resolve(video)
        if not Path(video).is_absolute() and not Path(video).exists()
        else Path(video)
    )
    source = args.source or entry.get("source")
    if source not in ("detector", "motion"):
        ap.error(
            "choose --source detector (needs local weights) or --source motion (moving objects)"
        )
    if (out_dir / "tracks.csv").exists() and not args.force:
        ap.error(f"{out_dir} has an earlier run (use --force to replace it)")

    try:
        area = load_race_area(args.race_area)
    except RaceAreaError as e:
        print(f"RACE AREA UNUSABLE: {e}\nNothing was tracked.")
        return 2
    info = probe(video)
    start = args.start if args.start is not None else int(entry.get("start_frame") or 0)
    detector = spec = None
    if source == "detector":
        spec = detector_spec(args, entry)
        if spec and spec.tile == 0:
            spec.tile = None
        try:
            detector = load_detector(spec)
            detector.detect(next(iter_frames(video, start=start, stop=start + 1))[2])  # smoke test
        except DetectorUnavailable as e:
            print(
                f"NO DETECTOR: {e}\nNothing was tracked. Without a model, use --source motion for "
                "moving-object tracks (not car detections), or draw targets with "
                "scripts/pick_box.py."
            )
            return 2
    end = args.end if args.end is not None else entry.get("end_frame")
    stop = (int(end) + 1) if end is not None else info.frame_count
    overlays = [tuple(map(float, b)) for b in (entry.get("overlay_boxes") or [])]
    tracker = MultiTracker(MultiTrackParams.from_config(entry.get("tracker")))
    reg = FrameToFrameRegistrar(deep_merge(cfg["registration"], entry.get("registration")))
    fps = info.fps or 25.0
    sheet_every = max(1, int(round(args.sheet_every_s * fps)))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, dets, cuts, counts, sheet = [], [], [], [], []
    motion = None
    writer = H264Writer(out_dir / "tracks.mp4", fps) if args.video_out else None
    mask = None
    print(f"tracking {video} frames {start}-{stop - 1} with source={source} ...")
    for k, (i, _, frame) in enumerate(iter_frames(video, start=start, stop=stop)):
        if k == 0:
            mask = overlay_mask(frame.shape[:2], overlays)
            if source == "motion":
                motion = MotionSource(frame.shape[1], overlays, frame.shape)
        cut, H, step = False, None, None
        if k == 0:
            reg.start(frame, mask)
        else:
            pr = reg.step(frame, mask)
            if not pr.fit_ok or pr.inlier_ratio < CUT_INLIER_RATIO:
                cut = True
                cuts.append(i)
                reg.start(frame, mask)
                if motion:
                    motion.reset()
            else:
                step = pr.H
                H = np.linalg.inv(pr.H)
        observed = True
        if source == "detector":
            if k % max(1, args.detect_every) == 0:
                boxes = [
                    Box2(d.box, d.score, d.source, d.label)
                    for d in tiled_detect(detector, frame, spec).detections
                ]
            else:
                boxes, observed = [], False
        else:
            boxes = motion.boxes(frame, step if not cut else None)
        if observed:
            counts.append(len(boxes))
        dets += [
            {
                "frame": i,
                "x": round(b.box[0], 1),
                "y": round(b.box[1], 1),
                "w": round(b.box[2], 1),
                "h": round(b.box[3], 1),
                "score": round(b.score, 3),
                "label": b.label,
                "source": b.source,
            }
            for b in boxes
        ]
        r = tracker.step(i, boxes, H, frame, cut=cut, observed=observed)
        rows += r
        if k % sheet_every == 0 or writer:
            img = draw(
                frame, r, min(1.0, 1280 / frame.shape[1]), f"#{i}  {len(r)} tracks ({source})"
            )
            if k % sheet_every == 0:
                sheet.append(cv2.resize(img, (640, int(640 * img.shape[0] / img.shape[1]))))
            if writer:
                writer.write(img)
    if writer:
        writer.close()
    tracks = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "track_id",
            "x",
            "y",
            "w",
            "h",
            "score",
            "source",
            "state",
            "matched",
            "identity_uncertain",
            "reasons",
        ],
    )
    events = pd.DataFrame(tracker.events, columns=["frame", "track", "reason", "detail"])
    dets_df = pd.DataFrame(dets, columns=["frame", "x", "y", "w", "h", "score", "label", "source"])
    area_summary = None
    if area is not None:  # label only: every row and box stays in the outputs
        tracks["zone"] = tag_zones(area, tracks)
        dets_df["zone"] = tag_zones(area, dets_df)
        left = left_area_events(tracks, args.area_min_frames)
        pd.DataFrame(
            left,
            columns=["track_id", "last_inside_frame", "first_outside_frame", "zone",
                     "outside_frames", "cx", "cy"],
        ).to_csv(out_dir / "race_area_events.csv", index=False)  # fmt: skip
        area_previews(video, area, tracks, left, out_dir / "race_area_events")
        area_summary = {
            "config": args.race_area,
            "status": area.status,
            "rows_by_zone": tracks.zone.value_counts().to_dict(),
            "detections_by_zone": dets_df.zone.value_counts().to_dict(),
            "left_area_candidates": len(left),
            "note": "zones are labels; no row or box was removed. Candidates say where a track "
            "went, not what happened (no accident ground truth).",
        }
    tracks.to_csv(out_dir / "tracks.csv", index=False)
    events.to_csv(out_dir / "identity_events.csv", index=False)
    dets_df.to_csv(out_dir / "detections.csv", index=False)
    if sheet:
        while len(sheet) % 3:
            sheet.append(np.zeros_like(sheet[0]))
        cv2.imwrite(
            str(out_dir / "tracks_sheet.jpg"),
            np.vstack([np.hstack(sheet[j : j + 3]) for j in range(0, len(sheet), 3)]),
            [cv2.IMWRITE_JPEG_QUALITY, 88],
        )
    video_txt = Path(video).as_posix()
    try:
        video_txt = Path(video).absolute().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        pass
    summary = {
        "shot": args.shot,
        "video": video_txt,
        "generated_at": f"{dt.datetime.now():%Y-%m-%d %H:%M}",
        "source": source,
        "detector": None
        if not detector
        else {
            "name": detector.name,
            "weights": spec.weights,
            "sha256": detector.sha256,
            "format": spec.format,
            "input_size": spec.input_size,
            "classes": list(spec.classes),
            "score_threshold": spec.score_threshold,
            "tile": spec.tile,
            "tile_overlap": spec.tile_overlap,
            "full_frame": spec.full_frame,
        },
        "frames": [start, stop - 1],
        "fps": fps,
        "overlay_boxes": [list(b) for b in overlays],
        "tracker": MultiTrackParams.from_config(entry.get("tracker")).__dict__,
        "boxes_per_frame_median": float(np.median(counts)) if counts else 0.0,
        "boxes_per_frame_max": int(max(counts)) if counts else 0,
        "cuts": cuts,
        "event_counts": events.reason.value_counts().to_dict() if len(events) else {},
        "tracks": track_summary(tracks, events, fps) if len(tracks) else [],
        "cli_hint": (
            f"--config {args.config} --shot {args.shot}"
            if args.config
            else f"{video_txt} --shot {args.shot}"
        )
        + (f" --out-dir {args.out_dir}" if args.out_dir else ""),
        "validated": False,
        "race_area": area_summary,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=1, default=str), encoding="utf-8"
    )
    write_report(out_dir / "report.md", summary)
    kind = "car tracks" if source == "detector" else "MOVING-OBJECT tracks, not car detections"
    print(
        f"{len(summary['tracks'])} confirmed track(s) ({kind}); "
        f"{len(events)} identity event(s); outputs in {out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
