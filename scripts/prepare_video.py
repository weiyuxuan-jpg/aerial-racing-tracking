"""Prepare a new video for the pipeline: check it, find candidates, write a config draft to review.

    python scripts/prepare_video.py VIDEO [--shot NAME] [--samples 8] [--max-targets 4]
                                          [--detector-weights M.onnx [--detector-format yolox]
                                           [--detector-classes car] [--tile 640]]
                                          [--config BASE] [--config-out FILE] [--out-dir DIR]
                                          [--force]

What it produces (nothing existing is overwritten unless --force; configs/default.yaml never):

  configs/generated/<shot>.yaml     config draft: ``extends`` the base config and adds
                                    ``real_shots`` entries <shot>_t1 ... _tN (one target each, the
                                    existing format) and ``multi_shots.<shot>`` for
                                    scripts/track_cars.py. Every line says whether it was
                                    measured, is an estimate or suggestion, or needs a person.
  outputs/prepare/<shot>/           report.md (read this first), candidates.json,
                                    representative_frames.jpg, targets.jpg

Three kinds of boxes are kept apart everywhere (previews, report, draft comments):
  DET  car boxes from a detection model (``aerialrace.detection``), with the model's score. Only
       when you give local weights (--detector-weights): **the project ships no model**. Missing
       or unloadable weights stop the run with the reason; nothing falls back silently.
  MOV  moving-object candidates (motion-compensated frame differencing, ``aerialrace.prepare``):
       motion evidence, not car detections.
  REF  reference boxes already in the project for this video (real_shots init / re-init boxes,
       annotation boxes), with where they came from. None of them is a confirmed ground truth
       unless its source says so.

A person must confirm, or redraw, each target box:

    python scripts/pick_box.py --config configs/generated/<shot>.yaml --shot <shot>_t1 --write
    python scripts/run_real_shot.py --config configs/generated/<shot>.yaml --shot <shot>_t1
    python scripts/track_cars.py --config configs/generated/<shot>.yaml --shot <shot>

The footage stays local: previews go to outputs/ (not in git). Check the video's licence
(data/SOURCES.md) before using it in the project.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from aerialrace import runinfo
from aerialrace.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config, resolve
from aerialrace.detection import DetectorSpec, DetectorUnavailable, load_detector, tiled_detect
from aerialrace.prepare import (
    MotionCandidate,
    analyse_sample,
    as_dict,
    overlay_candidates,
    picture_changes,
    registration_summary,
    sample_frames,
    scan_video,
    segments,
    suggest_reference,
    suggest_targets,
)
from aerialrace.video import iter_frames

GAP = 3  # differencing against t-3 and t-6 (as tracking.reacquire's diff_gap)
OVERLAY_MIN_CONF = 0.9  # written into overlay_boxes (the rest only listed): a guess from two clips
DET_COLOUR = (60, 220, 60)  # BGR
MOV_COLOUR = (0, 165, 255)
REF_COLOUR = (255, 255, 255)
OVL_COLOUR = (255, 0, 255)


@dataclass
class Target:
    """A suggested target, with where its box came from."""

    frame: int
    box: tuple
    source: str  # "detector:<model>" | "motion"
    score: float  # detector score, or the motion score (not comparable)
    note: str = ""

    @classmethod
    def from_motion(cls, c: MotionCandidate) -> Target:
        tag = "persistent" if c.persistent else "seen once"
        return cls(c.frame, c.box, "motion", c.motion, tag)


def shot_name(video: Path, given: str | None) -> str:
    name = given or video.stem
    name = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_") or "shot"
    return name if name[0].isalpha() else "shot_" + name


def config_path_text(video: Path) -> str:
    """Project-relative path when the video is inside the project (symlinks kept), else absolute."""
    p = video if video.is_absolute() else Path.cwd() / video
    try:
        return p.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def ibox(b) -> list[int]:
    return [int(round(float(v))) for v in b]


# ---------------------------------------------------------------- reference boxes


def reference_boxes(cfg: dict, video: Path) -> dict[int, list[dict]]:
    """Boxes the project already has for this video: real_shots init / re-init boxes of entries
    on the same file, and boxes in 人工标注/专项事件标注/<entry>/ (or data/annotations/<entry>/;
    frames.csv, check_boxes.csv). Each carries its provenance; none is treated as confirmed ground
    truth here."""
    target = (video if video.is_absolute() else Path.cwd() / video).absolute()
    out: dict[int, list[dict]] = {}

    def add(frame, box, origin):
        out.setdefault(int(frame), []).append({"box": [float(v) for v in box], "origin": origin})

    for name, e in (cfg.get("real_shots") or {}).items():
        if not e.get("video") or resolve(e["video"]).absolute() != target:
            continue
        if e.get("init_box") is not None:
            add(e["init_frame"], e["init_box"], f"config {name}.init_box (drawer not recorded)")
        for f, b in (e.get("reinit_boxes") or {}).items():
            add(f, b, f"config {name}.reinit_boxes (drawer not recorded)")
        old_ann = PROJECT_ROOT / "data" / "annotations" / name  # layout before 2026-10-18
        new_ann = PROJECT_ROOT / "人工标注" / "专项事件标注" / name
        ann = new_ann if new_ann.exists() else old_ann
        readme = ann / "README.md"
        status = (
            "draft by Claude, not human-checked"
            if readme.exists() and "DRAFT" in readme.read_text(encoding="utf-8")
            else "status unknown"
        )
        for fname, fcol in (
            ("frames.csv", "analysis_frame"),
            ("check_boxes.csv", "analysis_frame"),
        ):
            p = ann / fname
            if not p.exists():
                continue
            df = pd.read_csv(p)
            for _, r in df.iterrows():
                if all(np.isfinite(r.get(k, np.nan)) for k in ("box_x", "box_y", "box_w", "box_h")):
                    add(
                        r[fcol],
                        (r.box_x, r.box_y, r.box_w, r.box_h),
                        f"annotations/{name}/{fname} ({status})",
                    )
    return out


# ---------------------------------------------------------------- config draft


def kv(key: str, value, comment: str) -> str:
    """One field of a real_shots entry, with the comment that says where its value came from."""
    return f"    {key}: {value}   # {comment}"


def config_text(
    shot: str,
    base_rel: str,
    video_txt: str,
    init_frame: int,
    targets,
    overlays,
    reference: tuple[str, str],
    reg: dict,
    now: str,
    report_rel: str,
    detector: dict | None = None,
) -> str:
    """The draft's text. ``targets``: Target (or MotionCandidate) objects; ``detector``: the
    DetectorSpec fields of a model that ran (None: no detector)."""
    targets = [t if isinstance(t, Target) else Target.from_motion(t) for t in targets]
    over = [o for o in overlays if o.confidence >= OVERLAY_MIN_CONF]
    over_txt = "[" + ", ".join("[" + ", ".join(map(str, ibox(o.box))) + "]" for o in over) + "]"
    how = (
        f"# Targets are DETECTIONS of the model {detector['name']} (classes {detector['classes']})."
        if detector
        else "# No car detector was used: the targets are MOVING-OBJECT candidates "
        "(motion-compensated\n# frame differencing), not car detections."
    )
    lines = [
        f"# GENERATED DRAFT by scripts/prepare_video.py, {now}. NOT reviewed by a person.",
        "# Each line says whether a value was measured from the video, is an estimate or a",
        "# suggestion, or needs a person. Read the report first:",
        f"#   {report_rel}",
        how,
        "# Confirm or redraw each box before running, e.g.:",
        f"#   python scripts/pick_box.py --config <this file> --shot {shot}_t1 --write",
        f"#   python scripts/run_real_shot.py --config <this file> --shot {shot}_t1",
        "# Only the entries below differ from the base config.",
        f"extends: {base_rel}",
        "",
        "real_shots:",
    ]
    rows = targets or [None]
    for k, c in enumerate(rows, start=1):
        name = f"{shot}_t{k}"
        if c is None:
            lines += [
                f"  {name}:   # NO candidate found: draw the target by hand (pick_box.py)",
                kv("video", video_txt, "measured: the input file"),
                kv("init_frame", init_frame, "suggestion: a representative frame; change it"),
                kv("init_box", "null", "NEEDS A PERSON: no detection or candidate found"),
            ]
            car_len = None
        else:
            box = "[" + ", ".join(map(str, ibox(c.box))) + "]"
            if c.source.startswith("detector"):
                head = (
                    f"  {name}:   # DETECTION t{k}: {c.note or 'car'} {c.score:.2f} "
                    f"({c.source}); NOT confirmed by a person"
                )
                box_note = "suggestion from the detector; check / redraw"
            else:
                head = (
                    f"  {name}:   # moving-object candidate t{k} (motion {c.score}, {c.note}); "
                    "NOT confirmed as a car"
                )
                box_note = "suggestion from frame differencing, often loose; redraw"
            lines += [
                head,
                kv("video", video_txt, "measured: the input file"),
                kv("init_frame", c.frame, "suggestion: sampled frame with this box"),
                kv("init_box", box, box_note),
            ]
            car_len = int(round(max(c.box[2], c.box[3])))
        lines += [
            kv("reinit_boxes", "{}", "reviewer input: none yet"),
            kv("end_frame", "null", "null = to the end of the video"),
            kv(
                "overlay_boxes", over_txt, f"suggestion: overlays, confidence >= {OVERLAY_MIN_CONF}"
            ),
            kv("hidden_spans", "[]", "reviewer input: frames where the target is hidden"),
        ]
        if car_len is not None:
            lines.append(
                kv("car_length_px", car_len, "estimate: longer side of the box; Kalman noise only")
            )
        lines += [
            kv("approx_px_per_m", "null", "unknown: no measured scale, so no km/h (px/s only)"),
            kv("car_size_m", "null", "unknown: local speeds stay in car sizes/s, not km/h"),
            kv("reference", reference[0], f"suggestion: {reference[1]}"),
        ]
    lines += [
        "",
        "# Several cars at once: scripts/track_cars.py reads this entry.",
        "multi_shots:",
        f"  {shot}:",
        f"    video: {video_txt}",
        f"    overlay_boxes: {over_txt}   # as above",
    ]
    if detector:
        d = detector
        lines += [
            "    source: detector",
            "    detector:   # the model that ran here; its licence is the user's to check",
            f"      weights: {d['weights']}",
            f"      format: {d['format']}",
            f"      decoded: {str(d['decoded']).lower()}",
            f"      input_size: {d['input_size']}",
            f"      classes: [{', '.join(d['classes'])}]",
            f"      score_threshold: {d['score_threshold']}",
            f"      tile: {d['tile'] if d['tile'] else 'null'}",
            f"      tile_overlap: {d['tile_overlap']}",
            f"      full_frame: {str(d['full_frame']).lower()}",
        ]
    else:
        lines += [
            "    source: motion   # NO detector: moving-object tracks only, not car detections",
            "    detector: null   # add local ONNX weights here to track cars (see the report)",
        ]
    lines.append("    tracker: {}   # tracking.multi.MultiTrackParams overrides (defaults)")
    if reg.get("pairs"):
        lines += [
            "",
            "# Registration: the base config's parameters are used as they are (not tuned for this",
            f"# video). Sampled windows: valid {reg['valid_fraction']:.0%}, inlier ratio median "
            f"{reg['inlier_ratio_median']}, residual median {reg['rms_px_median']} px. If many "
            "links",
            "# fail the quality checks, a per-shot override (as for solberg_crash) may help; it is",
            "# NOT set here, because only a test run can show that it does.",
        ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- previews


def label(img, text, org, colour, scale=0.6):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x - 2, y - h - 6), (x + w + 2, y + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2, cv2.LINE_AA)


def dashed(img, box, colour, thick=1, dash=8):
    x, y, w, h = (int(round(v)) for v in box)
    pts = [
        ((x, y), (x + w, y)),
        ((x + w, y), (x + w, y + h)),
        ((x + w, y + h), (x, y + h)),
        ((x, y + h), (x, y)),
    ]
    for (x0, y0), (x1, y1) in pts:
        n = max(1, int(np.hypot(x1 - x0, y1 - y0) // dash))
        for k in range(0, n, 2):
            a, b = k / n, min(1.0, (k + 1) / n)
            cv2.line(
                img,
                (int(x0 + (x1 - x0) * a), int(y0 + (y1 - y0) * a)),
                (int(x0 + (x1 - x0) * b), int(y0 + (y1 - y0) * b)),
                colour,
                thick,
            )


def draw_frame(img, scale, dets, cands, refs, overlays, title):
    out = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for o in overlays:
        x, y, w, h = (v * scale for v in o.box)
        cv2.rectangle(out, (int(x), int(y)), (int(x + w), int(y + h)), OVL_COLOUR, 2)
        label(out, f"overlay? {o.confidence:.2f}", (x, y + h + 18), OVL_COLOUR, 0.45)
    for r in refs:
        b = [v * scale for v in r["box"]]
        dashed(out, b, REF_COLOUR, 2)
        label(out, "REF", (b[0], b[1] + b[3] + 14), REF_COLOUR, 0.4)
    for k, c in enumerate(cands):
        b = [v * scale for v in c.box]
        dashed(out, b, MOV_COLOUR, 1, 5)
        label(
            out,
            f"MOV c{k + 1}{' P' if c.persistent else ''}",
            (b[0], max(b[1] - 4, 14)),
            MOV_COLOUR,
            0.4,
        )
    for d in dets:
        b = [v * scale for v in d["box"]]
        cv2.rectangle(
            out, (int(b[0]), int(b[1])), (int(b[0] + b[2]), int(b[1] + b[3])), DET_COLOUR, 2
        )
        label(
            out, f"DET {d['label']} {d['score']:.2f}", (b[0], max(b[1] - 4, 14)), DET_COLOUR, 0.45
        )
    label(out, title, (8, 22), (255, 255, 255), 0.55)
    return out


def legend(width: int, detector_used: bool) -> np.ndarray:
    bar = np.zeros((34, width, 3), np.uint8)
    items = [
        ("DET model detection (score)" if detector_used else "DET: no detector ran", DET_COLOUR),
        ("MOV moving-object candidate (P = persistent)", MOV_COLOUR),
        ("REF reference box (see report)", REF_COLOUR),
        ("overlay? candidate", OVL_COLOUR),
    ]
    x = 8
    for text, col in items:
        cv2.rectangle(bar, (x, 10), (x + 18, 24), col, 2)
        cv2.putText(bar, text, (x + 24, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        x += 34 + cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
    return bar


def write_previews(
    video, samples, dets, refs, overlays, init_frame, targets, out_dir: Path, detector_used: bool
):
    frames = {}
    want = {s.frame for s in samples} | ({init_frame} if init_frame is not None else set())
    for idx in sorted(want):
        frames[idx] = next(iter_frames(video, start=idx, stop=idx + 1))[2]
    tiles = []
    for s in samples:
        img = frames[s.frame]
        d, r = dets.get(s.frame, []), refs.get(s.frame, [])
        n_det = len(d) if detector_used else "-"
        title = f"#{s.frame}  DET {n_det}  MOV {len(s.candidates)}  REF {len(r)}"
        tiles.append(draw_frame(img, 640 / img.shape[1], d, s.candidates, r, overlays, title))
    if tiles:
        h = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)])
        sheet = np.vstack([legend(sheet.shape[1], detector_used), sheet])
        cv2.imwrite(
            str(out_dir / "representative_frames.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]
        )
    if init_frame is None:
        return
    img = frames[init_frame]
    sc = min(1.0, 1600 / img.shape[1])
    top = img.copy()
    top = cv2.resize(top, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    for k, t in enumerate(targets):
        b = [v * sc for v in t.box]
        col = DET_COLOUR if t.source.startswith("detector") else MOV_COLOUR
        cv2.rectangle(top, (int(b[0]), int(b[1])), (int(b[0] + b[2]), int(b[1] + b[3])), col, 2)
        kind = "DET" if t.source.startswith("detector") else "MOV"
        label(top, f"t{k + 1} {kind} {t.score:.2f}", (b[0], max(b[1] - 4, 14)), col, 0.5)
    label(
        top,
        f"#{init_frame}: suggested targets t1..t{len(targets)} (NOT confirmed)",
        (8, 22),
        (255, 255, 255),
        0.6,
    )
    crops = []
    for k, t in enumerate(targets):
        x, y, w, h = t.box
        r = max(w, h) * 2.5
        cx, cy = x + w / 2, y + h / 2
        x0, y0 = int(max(0, cx - r)), int(max(0, cy - r))
        x1, y1 = int(min(img.shape[1], cx + r)), int(min(img.shape[0], cy + r))
        crop = img[y0:y1, x0:x1].copy()
        col = DET_COLOUR if t.source.startswith("detector") else MOV_COLOUR
        cv2.rectangle(
            crop,
            (int(x - x0), int(y - y0)),
            (int(x - x0 + w), int(y - y0 + h)),
            col,
            max(1, int(round(r / 120))),
        )
        crop = cv2.resize(crop, (300, 300), interpolation=cv2.INTER_CUBIC)
        kind = "DET" if t.source.startswith("detector") else "MOV"
        label(crop, f"t{k + 1} {kind} {t.score:.2f}", (6, 20), col, 0.55)
        crops.append(crop)
    if crops:
        row = np.hstack(crops)
        if row.shape[1] < top.shape[1]:
            row = cv2.copyMakeBorder(row, 0, 0, 0, top.shape[1] - row.shape[1], cv2.BORDER_CONSTANT)
        else:
            row = cv2.resize(row, (top.shape[1], int(row.shape[0] * top.shape[1] / row.shape[1])))
        top = np.vstack([top, row])
    cv2.imwrite(str(out_dir / "targets.jpg"), top, [cv2.IMWRITE_JPEG_QUALITY, 90])


# ---------------------------------------------------------------- report


def write_report(path: Path, d: dict) -> None:
    v, ch, reg = d["video_check"], d["picture_changes"], d["registration"]
    shot, cfg_rel, det = d["shot"], d["config_draft"], d["detector"]
    L = [
        f"# Preparing `{shot}`: video check, candidates and config draft",
        "",
        f"Generated by `scripts/prepare_video.py` on {d['generated_at']}. **Nothing here is "
        f"reviewed by a person.** The config draft is `{cfg_rel}`.",
        "",
        "Three kinds of boxes are kept apart: **DET** = car boxes from a detection model, with its "
        "score; **MOV** = moving-object candidates from frame differencing (motion evidence, not "
        "car detections); **REF** = boxes the project already had for this video, with their "
        "origin (none is a confirmed ground truth unless its origin says so).",
        "",
    ]
    if det:
        L += [
            f"**Detector:** `{det['name']}` (format {det['format']}, input {det['input_size']}, "
            f"classes {det['classes']}, score >= {det['score_threshold']}, tiles "
            f"{det['tile']} px with overlap {det['tile_overlap']}, whole frame too: "
            f"{det['full_frame']}); weights `{det['weights']}`, sha256 `{det['sha256'][:16]}...`. "
            "Its licence and training data are the user's to record (`data/SOURCES.md`). Its "
            "accuracy on this video is **not measured** (no ground truth).",
        ]
    else:
        L += [
            "**No detector ran.** The project ships no detection model and none was downloaded; "
            "pass local ONNX weights with `--detector-weights` (see "
            "`docs/detection_and_multi_tracking.md`). Every target below is a *moving-object "
            "candidate*: it can be a car, a person, dust, shaken vegetation, a cursor or a "
            "registration error, and a car that stands still or is hidden gives none.",
        ]
    L += [
        "",
        "## 1. Video",
        "",
        "| | value |",
        "|---|---|",
        f"| file | `{v['path']}` |",
        f"| readable | {v['readable']} |",
        f"| size | {v['width']} x {v['height']} |",
        f"| frame rate (header / timestamps) | {v['fps_header']:.3f} / "
        + (f"{v['fps_timestamps']:.3f}" if v["fps_timestamps"] else "-")
        + " fps |",
        f"| frames (header / decoded) | {v['frames_header']} / {v['frames_decoded']} |",
        f"| duration | {v['duration_s']:.2f} s |",
        "",
        "Issues: " + ("; ".join(v["issues"]) if v["issues"] else "none found") + ".",
        "",
        "## 2. Cuts and repeated frames",
        "",
        f"Median frame-to-frame change {ch['median_change']} grey levels; repeated frames "
        f"{ch['repeated_fraction']:.1%}."
        if ch["median_change"] is not None
        else "No frames to compare.",
    ]
    if ch["repeated_fraction"] and ch["repeated_fraction"] > 0.05:
        L += [
            "",
            "**Many frames repeat the previous one** (almost no change): typical of a screen "
            "recording, or a frozen picture. For a screen recording, make an analysis copy first "
            "(`scripts/make_analysis_copy.py`): repeated frames make a moving car look stopped.",
        ]
    if ch["cuts"]:
        L += [
            "",
            "Possible cuts (candidates; a flash or a very fast pan looks the same):",
            "",
            "| frame | change (x median) | histogram correlation | confidence |",
            "|---|---|---|---|",
        ]
        L += [
            f"| {c['frame']} | {c['change']} ({c['change_vs_median']}x) | {c['hist_corr']} | "
            f"{c['confidence']} |"
            for c in ch["cuts"]
        ]
        L += [
            "",
            "The single-target pipeline has no cut handling; `track_cars.py` ends every track "
            "at a failed registration. Process one continuous segment per shot.",
        ]
    else:
        L += ["", "No possible cut found."]
    L += [
        "",
        "## 3. Registration with the base config's parameters",
        "",
        "The pipeline computes the camera motion itself at run time. **That does not mean its "
        "parameters suit this video**; this is a check on short sampled windows:",
        "",
    ]
    if reg.get("pairs"):
        L += [
            f"- frame pairs checked: {reg['pairs']}; fit failed: {reg['fit_failed']}; passing "
            "every "
            f"quality check: {reg['valid_fraction']:.0%}",
            f"- inlier ratio median {reg['inlier_ratio_median']} (min {reg['inlier_ratio_min']}); "
            f"residual median {reg['rms_px_median']} px (max {reg['rms_px_max']})",
            f"- failed checks: {reg['flag_counts'] or 'none'}",
            f"- camera motion per frame (median): zoom {reg['zoom_per_frame_median']}, roll "
            f"{reg['rotation_deg_per_frame_median']} deg, shift "
            f"{reg['shift_px_per_frame_median']} px",
            f"- suggested `reference`: **{d['reference'][0]}** ({d['reference'][1]})",
        ]
    else:
        L += ["No window could be registered."]
    L += ["", "## 4. Overlay candidates (broadcast graphics)", ""]
    ov = d["overlays"]
    L += [
        f"Picture change over the clip (median temporal grey std): {d['overlay_picture_std']:.1f}. "
        + (
            "Low: the camera barely moves, so static scenery looks like an overlay; treat these "
            "with care."
            if d["overlay_picture_std"] < 6
            else "The picture changes enough for the test to work, but scenery that the camera "
            "barely "
            "moves across can still score high (pilot clip, no overlays: up to 0.88), so check "
            "every box."
        ),
        "",
    ]
    if ov:
        L += [
            "| box [x, y, w, h] | confidence | edge persistence | in the draft |",
            "|---|---|---|---|",
        ]
        L += [
            f"| {ibox(o['box'])} | {o['confidence']} | {o['edge_persistence']} | "
            f"{'yes' if o['confidence'] >= OVERLAY_MIN_CONF else 'no (listed only)'} |"
            for o in ov
        ]
    else:
        L += ["None found."]
    L += ["", "## 5. Boxes on the sampled frames (preview: `representative_frames.jpg`)", ""]
    L += ["### 5a. DET: model detections", ""]
    if det:
        L += [
            "| frame | # | box [x, y, w, h] | label | score | tiles run |",
            "|---|---|---|---|---|---|",
        ]
        for s in d["samples"]:
            ds = d["detections"].get(str(s["frame"]), d["detections"].get(s["frame"], []))
            if not ds:
                L.append(f"| {s['frame']} | - | none | | | {d['tiles_per_frame']} |")
            for k, x in enumerate(ds, start=1):
                L.append(
                    f"| {s['frame']} | d{k} | {ibox(x['box'])} | {x['label']} | {x['score']:.2f} | "
                    f"{d['tiles_per_frame']} |"
                )
    else:
        L += ["No detector ran: no DET boxes."]
    L += [
        "",
        "### 5b. MOV: moving-object candidates (not car detections)",
        "",
        "`P` = also found one frame earlier where the camera motion puts it; speed = its own "
        "motion against the background, px/frame.",
        "",
        "| frame | # | box [x, y, w, h] | motion | persistent | speed px/frame | size px |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in d["samples"]:
        note = f" ({s['note']})" if s["note"] else ""
        if not s["candidates"]:
            L.append(f"| {s['frame']} | - | none{note} | | | | |")
        for k, c in enumerate(s["candidates"], start=1):
            L.append(
                f"| {s['frame']} | c{k} | {ibox(c['box'])} | {c['motion']} | {c['persistent']} | "
                f"{c['speed_px_per_frame']} | {c['size_px']} |"
            )
    L += ["", "### 5c. REF: boxes the project already has for this video", ""]
    refs = d["reference_boxes"]
    if refs:
        L += [
            "Shown where a sampled frame has one; the reference frames are added to the samples. "
            "These are single-target boxes, not all cars, so they cannot measure detection.",
            "",
            "| frame | box [x, y, w, h] | origin | overlaps a DET / MOV box (IoU > 0.3) |",
            "|---|---|---|---|",
        ]
        for f, rs in sorted(refs.items(), key=lambda kv: int(kv[0])):
            for r in rs:
                L.append(
                    f"| {f} | {ibox(r['box'])} | {r['origin']} | "
                    f"{r.get('hit', 'frame not sampled')} |"
                )
    else:
        L += ["None: no real_shots entry or annotation refers to this file."]
    L += ["", "### Suggested targets (preview: `targets.jpg`)", ""]
    if d["targets"]:
        src = (
            "detections"
            if d["targets"][0]["source"].startswith("detector")
            else "moving-object candidates"
        )
        L += [
            f"Start frame {d['init_frame']}, from **{src}**. One `real_shots` entry per target "
            "(boxes that do not overlap; separate objects, not known to be different cars):",
            "",
            "| entry | source | init_box | score |",
            "|---|---|---|---|",
        ]
        L += [
            f"| `{shot}_t{k}` | {t['source']} | {ibox(t['box'])} | {t['score']:.2f} |"
            for k, t in enumerate(d["targets"], start=1)
        ]
    else:
        L += [
            f"**None found.** The draft has one entry, `{shot}_t1`, with an empty `init_box`: "
            "draw it with `scripts/pick_box.py`."
        ]
    L += [
        "",
        "## 6. Which fields are measured, suggested, or need a person",
        "",
        "| field | status | why |",
        "|---|---|---|",
        "| `video` | measured | the input file |",
        "| `init_frame` | suggestion | a sampled frame with a detection / candidate |",
        "| `init_box` | suggestion, needs a person | a detector box (if a model ran) or a motion "
        "blob's box (often loose, or on the wrong object) |",
        "| `overlay_boxes` | suggestion, needs a person | edges that stay at the same screen "
        "pixels "
        "while the picture changes; fixed logos only |",
        "| `reference` | suggestion | from the camera's zoom and roll on sampled windows |",
        "| `car_length_px` | estimate | longer side of the suggested box; Kalman noise only |",
        "| `reinit_boxes`, `hidden_spans` | needs a person | reviewer inputs after a first run |",
        "| `approx_px_per_m`, `car_size_m` | unknown (null) | no measured scale: **no km/h** |",
        "| `multi_shots.<shot>` | settings | for `track_cars.py`; `source: motion` without a "
        "detector |",
        "",
        "## 7. Not generated",
        "",
        "- **Road polygons** (off-road rule): annotate keyframes by hand.",
        "- **Car scale in metres** (km/h): measure a known length, and say where it came from.",
        "- **Events and incident labels:** none. Tracks and candidates are not events.",
        "- **Ground truth for detection:** none. `scripts/make_box_template.py` writes frames and "
        "an empty template for a person to box every car; `scripts/eval_detections.py` then "
        "scores a run per video.",
        "",
        "## 8. Next steps",
        "",
        "```bash",
        f"python scripts/pick_box.py --config {cfg_rel} --shot {shot}_t1 --write",
        f"python scripts/run_real_shot.py --config {cfg_rel} --shot {shot}_t1",
        f"python scripts/track_cars.py --config {cfg_rel} --shot {shot}",
        "```",
        "",
        "## 9. Limits",
        "",
        "- **Detector:** none ships with the project. With one, small cars, blur, vegetation, look-"
        "alike liveries and cars side by side are its open questions on aerial footage: measure "
        "before trusting it.",
        "- **Moving-object candidates:** a parked or slow car, or one hidden on every sampled "
        "frame, "
        "is missed; people, dust, smoke, vegetation and cursors can be candidates; cars close "
        "together merge into one blob.",
        "- **Cuts:** found from picture changes only (candidates).",
        "- **Sampling:** only a few frames are analysed.",
    ]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- main


def rel(p: Path) -> str:
    """Project-relative path for messages and the report (absolute outside the project)."""
    return p.relative_to(PROJECT_ROOT).as_posix() if p.is_relative_to(PROJECT_ROOT) else str(p)


def _iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def detector_targets(
    dets: dict[int, list[dict]], max_targets: int
) -> tuple[int | None, list[Target]]:
    """The earliest sampled frame with detections, and up to ``max_targets`` non-overlapping ones
    there (highest score first)."""
    for f in sorted(dets):
        keep: list[Target] = []
        for x in sorted(dets[f], key=lambda x: -x["score"]):
            if all(_iou(x["box"], k.box) < 0.1 for k in keep):
                keep.append(Target(f, tuple(x["box"]), x["source"], x["score"], x["label"]))
        if keep:
            return f, keep[:max_targets]
    return None, []


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video", help="path of a local video file")
    ap.add_argument("--shot", default=None, help="shot name (default: from the file name)")
    ap.add_argument("--config", default=None, help="base config (default: configs/default.yaml)")
    ap.add_argument(
        "--config-out", default=None, help="draft path (default: configs/generated/<shot>.yaml)"
    )
    ap.add_argument(
        "--out-dir", default=None, help="report / previews (default: outputs/prepare/<shot>)"
    )
    ap.add_argument("--samples", type=int, default=8, help="representative frames to analyse")
    ap.add_argument("--max-targets", type=int, default=4, help="real_shots entries at most")
    ap.add_argument("--detector-weights", default=None, help="local ONNX weights (none ship)")
    ap.add_argument("--detector-format", choices=("yolox", "yolov8"), default="yolox")
    ap.add_argument("--detector-decoded", action="store_true", help="yolox export decodes its grid")
    ap.add_argument("--detector-classes", default="car", help="comma-separated class names kept")
    ap.add_argument("--detector-names", default=None, help="class names file (default COCO-80)")
    ap.add_argument("--detector-input", type=int, default=640)
    ap.add_argument("--detector-score", type=float, default=0.3)
    ap.add_argument("--tile", type=int, default=640, help="tile side in px (0 = whole frame only)")
    ap.add_argument("--no-full-frame", action="store_true", help="tiles only")
    ap.add_argument("--force", action="store_true", help="overwrite an earlier draft / report")
    args = ap.parse_args()

    video = Path(args.video)
    if not video.exists():
        ap.error(f"no such file: {video}")
    shot = shot_name(video, args.shot)
    base_path = resolve(args.config) if args.config else DEFAULT_CONFIG
    cfg = load_config(base_path)
    runinfo.configure(
        cfg,
        config_path=base_path,
        args=args,
        roots=[resolve(args.out_dir)] if args.out_dir else None,
    )
    cfg_out = (
        resolve(args.config_out)
        if args.config_out
        else PROJECT_ROOT / "configs" / "generated" / f"{shot}.yaml"
    )
    out_dir = (
        resolve(args.out_dir)
        if args.out_dir
        else resolve(cfg["paths"]["outputs"]) / "prepare" / shot
    )
    if cfg_out.resolve() == DEFAULT_CONFIG.resolve() or cfg_out.resolve() == base_path.resolve():
        ap.error("refusing to write over the base config")
    if cfg_out.exists() and not args.force:
        ap.error(f"{cfg_out} exists (use --force to replace this earlier draft)")
    taken = [n for n in cfg.get("real_shots", {}) if n == shot or n.startswith(shot + "_t")]
    taken += [n for n in (cfg.get("multi_shots") or {}) if n == shot]
    if taken:
        ap.error(f"the base config already has {taken}: choose another --shot")

    detector = spec = None
    if args.detector_weights:
        spec = DetectorSpec(
            weights=args.detector_weights,
            format=args.detector_format,
            decoded=args.detector_decoded,
            input_size=args.detector_input,
            classes=tuple(c.strip() for c in args.detector_classes.split(",") if c.strip()),
            names_file=args.detector_names,
            score_threshold=args.detector_score,
            tile=args.tile or None,
            full_frame=not args.no_full_frame,
        )
        try:
            detector = load_detector(spec)
            detector.detect(next(iter_frames(video, start=0, stop=1))[2])  # smoke test
        except DetectorUnavailable as e:
            print(
                f"NO DETECTOR: {e}\nStopped: no detection was made. Rerun without "
                "--detector-weights for moving-object candidates only (not car detections), or "
                "fix the weights; targets can always be drawn with scripts/pick_box.py."
            )
            return 2

    print(f"[1/5] reading {video} ...")
    scan = scan_video(video)
    chk = scan.check
    if not chk.readable:
        print("no frame could be decoded:", "; ".join(chk.issues))
        return 1
    changes = picture_changes(scan)
    segs = segments(chk.frames_decoded, [c["frame"] for c in changes["cuts"]])
    print(
        f"      {chk.width}x{chk.height}, {chk.frames_decoded} frames, {chk.duration_s:.1f} s; "
        f"{len(changes['cuts'])} possible cut(s); repeated {changes['repeated_fraction']}"
    )

    print("[2/5] overlay candidates ...")
    overlays, pic_std = overlay_candidates(scan.stack, (chk.width, chk.height))
    usable = [o.box for o in overlays if o.confidence >= OVERLAY_MIN_CONF]

    refs = reference_boxes(cfg, video)
    frames = sample_frames(segs, args.samples, 2 * GAP + 1)
    ok_ref = [f for f in sorted(refs) if any(a + 2 * GAP + 1 <= f <= b for a, b in segs)]
    extra = (
        [ok_ref[int(i)] for i in np.linspace(0, len(ok_ref) - 1, min(3, len(ok_ref))).round()]
        if ok_ref
        else []
    )
    frames = sorted(set(frames) | set(extra))

    print(f"[3/5] registration and moving-object candidates on {len(frames)} sampled frames ...")
    samples = []
    for t in frames:
        s = analyse_sample(video, t, cfg["registration"], usable, gap=GAP)
        samples.append(s)
        print(f"      frame {t}: {len(s.candidates)} moving-object candidate(s)")
    dets: dict[int, list[dict]] = {}
    tiles_run = 0
    if detector:
        print(f"[4/5] detector {detector.name} on the sampled frames (tiles {spec.tile}) ...")
        for t in frames:
            img = next(iter_frames(video, start=t, stop=t + 1))[2]
            res = tiled_detect(detector, img, spec)
            tiles_run = res.tiles + int(res.full_frame)
            dets[t] = [
                {"box": list(d.box), "score": d.score, "label": d.label, "source": d.source}
                for d in res.detections
            ]
            print(f"      frame {t}: {len(dets[t])} detection(s)")
    else:
        print("[4/5] no detector configured: no DET boxes (moving-object candidates only)")
    for f, rs in refs.items():
        if f in frames:
            s = next(x for x in samples if x.frame == f)
            for r in rs:
                hits = [
                    f"DET {d['score']:.2f}"
                    for d in dets.get(f, [])
                    if _iou(d["box"], r["box"]) > 0.3
                ]
                hits += [
                    f"MOV c{k + 1}"
                    for k, c in enumerate(s.candidates)
                    if _iou(c.box, r["box"]) > 0.3
                ]
                r["hit"] = ", ".join(hits) or "no"

    reg = registration_summary(samples, cfg["registration"]["quality"])
    reference = suggest_reference(reg)
    init_frame, targets = detector_targets(dets, args.max_targets) if detector else (None, [])
    if not targets:
        f0, mot = suggest_targets(samples, args.max_targets)
        init_frame, targets = f0, [Target.from_motion(c) for c in mot]
    if init_frame is None:
        init_frame = samples[0].frame if samples else 0

    print("[5/5] writing draft, previews and report ...")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_out.parent.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    base_abs, out_abs = Path(base_path).resolve(), cfg_out.parent.resolve()
    if base_abs.is_relative_to(PROJECT_ROOT) and out_abs.is_relative_to(PROJECT_ROOT):
        base_rel = os.path.relpath(base_abs, out_abs)  # e.g. ../default.yaml
    else:
        base_rel = base_abs.as_posix()
    det_info = None
    if detector:
        det_info = {
            "name": detector.name,
            "weights": spec.weights,
            "sha256": detector.sha256,
            "format": spec.format,
            "decoded": spec.decoded,
            "input_size": spec.input_size,
            "classes": list(spec.classes),
            "score_threshold": spec.score_threshold,
            "tile": spec.tile,
            "tile_overlap": spec.tile_overlap,
            "full_frame": spec.full_frame,
        }
    text = config_text(
        shot,
        base_rel,
        config_path_text(video),
        init_frame,
        targets,
        overlays,
        reference,
        reg,
        now,
        rel(out_dir / "report.md"),
        det_info,
    )
    cfg_out.write_text(text, encoding="utf-8")
    check = load_config(cfg_out)  # the draft must load and merge
    assert all(f"{shot}_t{k}" in check["real_shots"] for k in range(1, max(len(targets), 1) + 1))
    assert shot in check["multi_shots"]

    data = {
        "shot": shot,
        "generated_at": now,
        "config_draft": rel(cfg_out),
        "detector": det_info,
        "tiles_per_frame": tiles_run,
        "video_check": as_dict(chk),
        "picture_changes": changes,
        "segments": segs,
        "registration": reg,
        "reference": list(reference),
        "overlay_picture_std": round(pic_std, 2),
        "overlays": [as_dict(o) for o in overlays],
        "samples": [as_dict(s) for s in samples],
        "detections": {str(k): v for k, v in dets.items()},
        "reference_boxes": {str(k): v for k, v in refs.items()},
        "init_frame": init_frame,
        "targets": [t.__dict__ for t in targets],
    }
    (out_dir / "candidates.json").write_text(
        json.dumps(data, indent=1, default=str), encoding="utf-8"
    )
    write_previews(
        video,
        samples,
        dets,
        refs,
        overlays,
        init_frame if targets else None,
        targets,
        out_dir,
        detector is not None,
    )
    write_report(out_dir / "report.md", data)
    print(
        f"\nconfig draft: {rel(cfg_out)}\nreport:       {rel(out_dir / 'report.md')}\n"
        f"previews:     {rel(out_dir)}/representative_frames.jpg, targets.jpg"
    )
    kind = (
        "detection(s)"
        if detector and targets and targets[0].source.startswith("detector")
        else ("moving-object candidate(s), not car detections")
    )
    print(f"targets: {len(targets)} {kind}; none is confirmed by a person.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
