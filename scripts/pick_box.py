"""Draw a target box (manual init or reviewer re-init) on a full-resolution frame.

Two steps, because a 4K frame does not fit on screen and cars are only ~50x25 px there: drag a
rough region around the car on the downscaled frame, then the car's box on that region shown
enlarged. ENTER or SPACE confirms a selection, c cancels (OpenCV selectROI).

Usage:  python scripts/pick_box.py --shot shot01 [--frame N] [--init | --reinit] [--write]
  --frame   frame to draw on (default: the shot's init_frame)
  --reinit  add the box to reinit_boxes at --frame instead of setting init_frame / init_box
  --write   write it into the config (comments kept); otherwise only print the YAML
Then run scripts/run_real_shot.py --shot <shot> (the cached front end is redone automatically).
"""

from __future__ import annotations

import argparse
import sys

import cv2

from aerialrace.config import DEFAULT_CONFIG, load_config, resolve, set_target_box
from aerialrace.video import iter_frames


def select(window: str, img, scale: float) -> tuple[float, float, float, float] | None:
    """selectROI on ``img`` resized by ``scale``; the box in ``img`` px (None if cancelled)."""
    shown = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    x, y, w, h = cv2.selectROI(window, shown, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(window)
    return None if w == 0 or h == 0 else (x / scale, y / scale, w / scale, h / scale)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    ap.add_argument("--shot", default="shot01", help="entry of real_shots in the config")
    ap.add_argument("--frame", type=int, default=None, help="default: the shot's init_frame")
    kind = ap.add_mutually_exclusive_group()
    kind.add_argument("--init", action="store_true", help="set init_frame / init_box (default)")
    kind.add_argument("--reinit", action="store_true", help="add a re-init box at --frame")
    ap.add_argument("--write", action="store_true", help="write the box into the config")
    ap.add_argument("--screen-width", type=int, default=1600, help="display width for step 1")
    args = ap.parse_args()

    path = resolve(args.config) if args.config else DEFAULT_CONFIG
    shot = load_config(path)["real_shots"][args.shot]
    frame_idx = int(shot["init_frame"]) if args.frame is None else args.frame
    if args.reinit and args.frame is None:
        ap.error("--reinit needs --frame")
    frame = next(iter_frames(resolve(shot["video"]), start=frame_idx, stop=frame_idx + 1))[2]

    region = select(
        f"frame {frame_idx}: drag a region around the car",
        frame,
        args.screen_width / frame.shape[1],
    )
    if region is None:
        print("cancelled")
        return 1
    rx, ry, rw, rh = (int(round(v)) for v in region)
    crop = frame[ry : ry + rh, rx : rx + rw]
    zoom = min(8.0, 1000 / max(rw, rh))
    box = select("draw the car's box (full resolution, enlarged)", crop, zoom)
    if box is None:
        print("cancelled")
        return 1
    box = [int(round(v)) for v in (box[0] + rx, box[1] + ry, box[2], box[3])]

    key = f"reinit_boxes: {{{frame_idx}: {box}}}" if args.reinit else f"init_box: {box}"
    print(f"real_shots.{args.shot} (frame {frame_idx}): {key}")
    if args.write:
        text = set_target_box(
            path.read_text(encoding="utf-8"), args.shot, box, frame_idx, args.reinit
        )
        path.write_text(text, encoding="utf-8")
        print(f"written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
