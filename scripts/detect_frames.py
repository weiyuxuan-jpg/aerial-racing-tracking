"""Run a local ONNX detector on the annotated frames of ONE video, for scoring against human boxes.

    python scripts/detect_frames.py --truth 人工标注/赛车标注/<shot>/annotations/car_boxes_draft.csv
                                    --weights models/yolox_l/yolox_l.onnx --out-dir DIR
                                    [--frames-dir 人工标注/赛车标注/<shot>/frames] [--format yolox]
                                    [--input 640] [--tile 640] [--overlap 0.25] [--no-full-frame]
                                    [--tile-merge contained] [--save-raw] [--score-floor 0.05]
                                    [--force]

Frames are decoded from the truth table's video (one video per table, else refused). With
``--frames-dir``, every decoded frame is compared with the annotators' JPG of the same number,
and a mismatch stops the run: the boxes must belong to the frame that was scored. With
``--from-jpg`` the JPGs themselves are detected (no decoding, no check), for videos whose frame
numbers depend on how the decoder seeks; run.json records which source was used. Sampled frames
in ``--frames-dir`` without truth rows are detected too and flagged ``labelled = False``.

Every COCO class is kept down to ``--score-floor`` with per-class NMS, so that the class set and
the score threshold can be chosen at scoring time (scripts/eval_detections.py --classes / --score)
without running the model again.

``--tile-merge`` chooses how the tile and whole-frame boxes are merged (aerialrace.detection
merge_tile_boxes): ``contained`` (the default since 2026-10-17: NMS, then drop a box lying
>= --contained-frac inside a higher-scoring one), ``nms`` (IoU only: the setting of every run
made before 2026-10-17; pass it to reproduce them), or a "+"-joined set of ``border`` (drop tile
boxes touching an inner tile edge), ``size`` (drop tile boxes longer than --large-frac of the
tile: the whole frame finds large cars) and ``contained``, with --border-margin.
``--save-raw`` also writes DIR/raw_boxes.csv: every box of every tile and of the whole frame
before the merge, with its tile, so that other merges can be scored without running the model
again (scripts/eval_tile_merge.py).

Writes DIR/detections.csv (video, frame, x, y, w, h, score, label, source, labelled) and
DIR/run.json (model, SHA-256, settings, software versions, frame check, timing). A missing or
unusable model prints NO DETECTOR and exits with 2: nothing falls back to motion candidates.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from aerialrace import runinfo
from aerialrace.config import resolve
from aerialrace.detection import (
    COCO80,
    DetectorSpec,
    DetectorUnavailable,
    load_detector,
    merge_steps,
    tiled_detect,
)
from aerialrace.video import iter_frames

MAX_JPG_DIFF = 6.0  # mean absolute grey difference allowed between video frame and JPG (q 92)


def merge_text(spec: DetectorSpec) -> str:
    """The merge in words, for run.json; "nms" reads as in the runs made before tile_merge."""
    steps = merge_steps(spec.tile_merge)
    base = f"per-class NMS at IoU {spec.nms_iou} over tiles + full frame, then clip"
    if not steps:
        return base
    pre = {
        "border": f"tile boxes within {spec.border_margin} px of an inner tile edge dropped",
        "size": f"tile boxes with longer side >= {spec.large_frac} x tile dropped",
    }
    parts = [pre[s] for s in steps if s in pre] + [base]
    if "contained" in steps:
        parts.append(
            f"then per class drop a box with >= {spec.contained_frac} of its area inside a "
            "higher-scoring kept box"
        )
    return "; ".join(parts)


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--truth", required=True, help="annotation table of one video")
    ap.add_argument("--weights", required=True, help="local ONNX file")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--frames-dir", default=None, help="annotators' JPGs: checked, and detected")
    ap.add_argument(
        "--from-jpg",
        action="store_true",
        help="detect on the --frames-dir JPGs themselves instead of decoding the video (for "
        "videos whose frame numbers depend on how the decoder seeks, e.g. screen recordings)",
    )
    ap.add_argument("--format", choices=("yolox", "yolov8"), default="yolox")
    ap.add_argument("--decoded", action="store_true", help="yolox export decodes its own grid")
    ap.add_argument("--names", default=None, help="class names file (default COCO-80)")
    ap.add_argument("--input", type=int, default=640)
    ap.add_argument("--tile", type=int, default=640, help="tile side in px (0 = whole frame only)")
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--no-full-frame", action="store_true")
    ap.add_argument("--nms-iou", type=float, default=0.5)
    ap.add_argument(
        "--tile-merge",
        default="contained",
        help="contained (default), nms (runs before 2026-10-17) or a '+' set of border, size, "
        "contained",
    )
    ap.add_argument("--contained-frac", type=float, default=0.8, help="contained")
    ap.add_argument("--border-margin", type=float, default=4.0, help="border: px")
    ap.add_argument("--large-frac", type=float, default=0.25, help="size: share of the tile")
    ap.add_argument("--save-raw", action="store_true", help="also write raw_boxes.csv")
    ap.add_argument("--score-floor", type=float, default=0.05)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = resolve(args.out_dir)
    runinfo.configure(roots=[out], args=args)
    if (out / "detections.csv").exists() and not args.force:
        ap.error(f"{out} has detections already (use --force to replace them)")
    truth = pd.read_csv(args.truth, encoding="utf-8-sig")
    videos = truth.video.dropna().unique()
    if len(videos) != 1:
        ap.error(f"the truth table must hold one video, it has {list(videos)}")
    video_txt = str(videos[0])
    video = resolve(video_txt)
    labelled = {int(f) for f in truth.frame.unique()}
    jpgs = {}
    if args.frames_dir:
        jpgs = {int(p.stem): p for p in Path(args.frames_dir).glob("*.jpg") if p.stem.isdigit()}
        missing = sorted(labelled - set(jpgs))
        if missing:
            ap.error(f"labelled frames without a JPG in {args.frames_dir}: {missing}")
    frames = sorted(labelled | set(jpgs))

    names = None
    if args.names:
        names = [ln.strip() for ln in Path(args.names).read_text().splitlines() if ln.strip()]
    try:
        spec = DetectorSpec(
            weights=args.weights,
            format=args.format,
            decoded=args.decoded,
            input_size=args.input,
            classes=tuple(names or COCO80),
            names_file=args.names,
            score_threshold=args.score_floor,
            nms_iou=args.nms_iou,
            tile=args.tile or None,
            tile_overlap=args.overlap,
            full_frame=not args.no_full_frame,
            class_aware_nms=True,
            tile_merge=args.tile_merge,
            contained_frac=args.contained_frac,
            border_margin=args.border_margin,
            large_frac=args.large_frac,
        )
    except ValueError as e:
        ap.error(str(e))
    try:
        det = load_detector(spec)
    except DetectorUnavailable as e:
        print(f"NO DETECTOR: {e}\nNothing was detected or scored.")
        return 2

    out.mkdir(parents=True, exist_ok=True)
    rows, raw_rows, checks, timing = [], [], [], []
    want = set(frames)
    size = None
    print(f"{det.name}: {len(frames)} frames of {video_txt} ({len(labelled)} labelled) ...")
    if args.from_jpg:
        if not args.frames_dir:
            ap.error("--from-jpg needs --frames-dir")
        source = ((i, None, cv2.imread(str(jpgs[i]))) for i in frames)
    else:
        source = iter_frames(video, stop=max(frames) + 1)
    for i, _, img in source:
        if i not in want:
            continue
        if img is None:
            print(f"NO MATCH: frame {i}: image could not be read")
            return 1
        size = img.shape[1], img.shape[0]
        if i in jpgs and not args.from_jpg:
            ref = cv2.imread(str(jpgs[i]), cv2.IMREAD_GRAYSCALE)
            grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if ref is None or ref.shape != grey.shape:
                print(f"NO MATCH: frame {i}: JPG missing or of another size")
                return 1
            diff = float(np.mean(cv2.absdiff(ref, grey)))
            checks.append({"frame": i, "jpg_mean_abs_diff": round(diff, 2)})
            if diff > MAX_JPG_DIFF:
                print(f"NO MATCH: frame {i} differs from {jpgs[i]} by {diff:.1f} grey levels")
                return 1
        t0 = time.perf_counter()
        try:
            res = tiled_detect(det, img, spec)
        except DetectorUnavailable as e:
            print(f"NO DETECTOR: {e}\nStopped at frame {i}; nothing written.")
            return 2
        timing.append(round(time.perf_counter() - t0, 2))
        if args.save_raw:
            for b in res.found:
                x, y, w, h = b.det.box
                tx, ty, tw, th = b.tile or (0, 0, img.shape[1], img.shape[0])
                raw_rows.append(
                    {
                        "video": video_txt,
                        "frame": i,
                        "pass": "full" if b.tile is None else "tile",
                        "tile_x": tx,
                        "tile_y": ty,
                        "tile_w": tw,
                        "tile_h": th,
                        "x": x,
                        "y": y,
                        "w": w,
                        "h": h,
                        "score": b.det.score,
                        "label": b.det.label,
                        "source": b.det.source,
                    }
                )
        for d in res.detections:
            x, y, w, h = d.box
            rows.append(
                {
                    "video": video_txt,
                    "frame": i,
                    "x": round(x, 1),
                    "y": round(y, 1),
                    "w": round(w, 1),
                    "h": round(h, 1),
                    "score": round(d.score, 4),
                    "label": d.label,
                    "source": d.source,
                    "labelled": i in labelled,
                }
            )
        print(f"  frame {i}: {len(res.detections)} boxes (all classes >= {args.score_floor})")
    if args.frames_dir and not args.from_jpg and len(checks) != len(frames):
        print(f"NO MATCH: decoded {len(checks)} of {len(frames)} frames (video shorter?)")
        return 1
    cols = ["video", "frame", "x", "y", "w", "h", "score", "label", "source", "labelled"]
    pd.DataFrame(rows, columns=cols).to_csv(out / "detections.csv", index=False)
    if args.save_raw:
        pd.DataFrame(raw_rows).to_csv(out / "raw_boxes.csv", index=False)
    run = {
        "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "truth": args.truth,
        "video": video_txt,
        "frame_size": size,
        "frames": frames,
        "labelled_frames": sorted(labelled),
        "model": {
            "name": det.name,
            "weights": args.weights,
            "sha256": det.sha256,
            "format": spec.format,
            "decoded": spec.decoded,
            "input_size": spec.input_size,
            "class_names": "COCO-80" if not names else args.names,
        },
        "inference": {
            "tile": spec.tile,
            "tile_overlap": spec.tile_overlap,
            "full_frame": spec.full_frame,
            "merge": merge_text(spec),
            "tile_merge": spec.tile_merge,
            "contained_frac": spec.contained_frac,
            "border_margin": spec.border_margin,
            "large_frac": spec.large_frac,
            "raw_boxes_saved": bool(args.save_raw),
            "score_floor": spec.score_threshold,
            "backend": "OpenCV DNN, CPU",
        },
        "image_source": (
            f"annotation JPGs in {args.frames_dir} (the images the boxes were drawn on); the "
            "video was not decoded"
            if args.from_jpg
            else "frames decoded from the video"
        ),
        "frame_check": {
            "max_allowed_mean_abs_diff": (
                MAX_JPG_DIFF if args.frames_dir and not args.from_jpg else None
            ),
            "checked": len(checks),
            "max_mean_abs_diff": max((c["jpg_mean_abs_diff"] for c in checks), default=None),
        },
        "seconds_per_frame_median": float(np.median(timing)) if timing else None,
        "software": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "platform": platform.platform(),
        },
        "frames_without_boxes": sorted(set(frames) - {r["frame"] for r in rows}),
    }
    (out / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    print(f"{len(rows)} boxes on {len(frames)} frames -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
