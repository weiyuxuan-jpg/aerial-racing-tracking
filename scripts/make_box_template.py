"""Frames and an empty template for a person to box EVERY car (ground truth for detection).

    python scripts/make_box_template.py VIDEO --shot NAME [--every-s 1.0 | --frames 0 25 50]
                                              [--out-dir DIR] [--force]

Writes outputs/box_templates/<shot>/ (outputs/ is not in git: the frames are footage):
  frames/<frame>.jpg     full-resolution frames to box (draw on them with any tool)
  boxes_template.csv     one placeholder row per frame; add one row per car
  README.md              how to fill it in

The filled table belongs in 人工标注/赛车标注/<shot>/annotations/car_boxes.csv once a person has
checked it.
scripts/eval_detections.py then scores a detector or tracker run against it, per video. Boxes are
never prefilled from a detector or motion candidates: an annotator who sees them is anchored to
them, and the table would no longer be an independent reference.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

from aerialrace.config import load_config, resolve
from aerialrace.video import iter_frames, probe

COLUMNS = [
    "video",
    "frame",
    "car_id",
    "x",
    "y",
    "w",
    "h",
    "visibility",
    "occluded_by",
    "identity_certain",
    "livery",
    "annotator",
    "checked_by",
    "notes",
]

README = """# Box every car: `{shot}`

Video `{video}`, {n} frames chosen every {every}. The frames are in `frames/`.

1. For each frame, add **one row per car** that is at least partly visible: `x, y, w, h` in
   full-resolution pixels (top-left corner, width, height), as tight as the visible car.
2. `car_id`: the same number for the same car across frames *if you are sure*; otherwise leave it
   empty and set `identity_certain = no`. Similar liveries, crossings and cars hidden in between
   are exactly where identity is unsure.
3. `visibility`: `full`, `partial` (cut by the frame edge, dust, trees, another car) or
   `glimpse`. A car you cannot see at all gets no row; write it in `notes` of the frame's row if
   you know it is there.
4. `occluded_by`: vegetation, bridge, dust, overlay (logo / graphic), cursor, other car, edge.
5. Keep the placeholder row of a frame with no car, with `car_id` empty and `notes = no car`.
6. Fill `annotator` (who drew it) and, after a second person checked it, `checked_by`.
7. Do not copy boxes from a detector or from the motion candidates.

When done, save it as `人工标注/赛车标注/{shot}/annotations/car_boxes.csv`. Evaluate per video:

    python scripts/eval_detections.py --truth 人工标注/赛车标注/{shot}/annotations/car_boxes.csv \\
        --pred outputs/multi/{shot}/detections.csv --video {video}

Training a detector on these boxes needs a split **by video**: frames of one video never go to
both training and validation (neighbouring frames are near-copies).
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video")
    ap.add_argument("--shot", required=True)
    ap.add_argument("--every-s", type=float, default=1.0, help="one frame every N seconds")
    ap.add_argument("--frames", type=int, nargs="*", default=None, help="explicit frame numbers")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    out = (
        resolve(args.out_dir)
        if args.out_dir
        else resolve(cfg["paths"]["outputs"]) / "box_templates" / args.shot
    )
    if (out / "boxes_template.csv").exists() and not args.force:
        ap.error(f"{out} has a template already (use --force)")
    info = probe(args.video)
    fps = info.fps or 25.0
    frames = (
        sorted(set(args.frames))
        if args.frames
        else list(range(0, info.frame_count, max(1, int(round(args.every_s * fps)))))
    )
    (out / "frames").mkdir(parents=True, exist_ok=True)
    want = set(frames)
    for i, _, img in iter_frames(args.video, stop=max(frames) + 1):
        if i in want:
            cv2.imwrite(str(out / "frames" / f"{i:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    video_txt = Path(args.video).as_posix()
    rows = [{c: "" for c in COLUMNS} | {"video": video_txt, "frame": f} for f in frames]
    pd.DataFrame(rows, columns=COLUMNS).to_csv(out / "boxes_template.csv", index=False)
    every = f"{args.every_s:g} s" if not args.frames else "(explicit list)"
    (out / "README.md").write_text(
        README.format(shot=args.shot, video=video_txt, n=len(frames), every=every), encoding="utf-8"
    )
    print(f"{len(frames)} frames and an empty template in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
