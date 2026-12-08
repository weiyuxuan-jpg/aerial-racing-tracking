"""Turn a screen recording of a video player into an analysis copy with a trustworthy time base.

A screen recorder samples the screen at its own rate (e.g. 34.13 Hz) while the player shows the
source video at another (e.g. 25 fps), often unevenly. The recording therefore contains paused
stretches, repeated frames and occasionally partial (torn) captures, and its timestamps are not
the source's. This script keeps each source frame exactly once and re-times the frames at the
source frame rate:

  1. a recorder frame starts a new source frame when its picture changes: mean absolute change
     >= --min-change and at least --min-changed-fraction of the pixels changed (partial
     updates and encoder noise fall below);
  2. the frozen run before playback (paused player) collapses into source frame 0; paused frames
     after playback (no new frame for --pause-s) are dropped;
  3. each source frame is represented by the LAST capture in its run (never a half-updated
     first capture);
  4. the frames are cropped to the picture (player chrome, progress bar and time labels removed)
     and written at --source-fps.

The source rate should be checked against the player's own time label (e.g. read it at a few
frames). A sidecar CSV maps every analysis frame back to the recording.

Outputs:  <out>.mp4 (H.264, CRF 16) and <out>_frames.csv
Usage:    python scripts/make_analysis_copy.py IN.mp4 OUT.mp4 --crop-y 156 1780 [--source-fps 25]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from aerialrace import runinfo
from aerialrace.video import H264Writer, iter_frames, probe


def change_stats(prev: np.ndarray, cur: np.ndarray, pixel_threshold: float = 6.0):
    diff = np.abs(cur - prev)
    return float(diff.mean()), float((diff > pixel_threshold).mean())


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", help="screen recording")
    ap.add_argument("out", help="analysis copy (.mp4)")
    ap.add_argument("--crop-y", nargs=2, type=int, metavar=("Y0", "Y1"), help="keep rows [Y0, Y1)")
    ap.add_argument("--crop-x", nargs=2, type=int, metavar=("X0", "X1"), help="keep cols [X0, X1)")
    ap.add_argument("--source-fps", type=float, default=25.0)
    ap.add_argument("--min-change", type=float, default=0.5, help="mean abs change (grey levels)")
    ap.add_argument("--min-changed-fraction", type=float, default=0.1)
    ap.add_argument("--pause-s", type=float, default=0.3, help="no new frame this long = paused")
    args = ap.parse_args()
    runinfo.configure(roots=[Path(args.out).absolute().parent], args=args)

    info = probe(args.src)
    y0, y1 = args.crop_y or (0, info.height)
    x0, x1 = args.crop_x or (0, info.width)

    # pass 1: which recorder frames start a new source frame
    prev, starts, stats = None, [], []
    for _i, _, frame in iter_frames(args.src):
        g = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        small = cv2.resize(g, (g.shape[1] // 4, g.shape[0] // 4), interpolation=cv2.INTER_AREA)
        small = small.astype(np.float32)
        if prev is None:
            starts.append(True)
            stats.append((0.0, 0.0))
        else:
            mean, frac = change_stats(prev, small)
            starts.append(mean >= args.min_change and frac >= args.min_changed_fraction)
            stats.append((mean, frac))
        prev = small
    starts = np.array(starts)
    n_rec = len(starts)
    first = np.flatnonzero(starts)
    # a run ends where the next one starts; drop a trailing pause (no new frame for pause_s)
    ends = np.r_[first[1:] - 1, n_rec - 1]
    pause = int(round(args.pause_s * info.fps))
    if ends[-1] - first[-1] > pause:
        ends[-1] = first[-1] + pause
    keep = ends  # last capture of each source frame
    playing = first[1] if len(first) > 1 else 0
    print(
        f"{args.src}: {n_rec} recorder frames at {info.fps:.3f} Hz; playback starts at recorder "
        f"frame {playing}; {len(keep)} source frames -> {len(keep) / args.source_fps:.2f} s at "
        f"{args.source_fps:g} fps"
    )

    # pass 2: write the kept frames, cropped
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keep_set = {int(k): j for j, k in enumerate(keep)}
    with H264Writer(out, args.source_fps, crf=16) as writer:
        for i, _, frame in iter_frames(args.src, stop=int(keep[-1]) + 1):
            if i in keep_set:
                writer.write(np.ascontiguousarray(frame[y0:y1, x0:x1]))
    rows = [
        {
            "analysis_frame": j,
            "source_time_s": round(j / args.source_fps, 4),
            "recording_frame": int(k),
            "recording_time_s": round(k / info.fps, 4),
            "first_capture_frame": int(f),
            "first_capture_time_s": round(f / info.fps, 4),
            "captures": int(k - f + 1),
        }
        for j, (f, k) in enumerate(zip(first, ends, strict=True))
    ]
    sidecar = out.with_name(out.stem + "_frames.csv")
    pd.DataFrame(rows).to_csv(sidecar, index=False)
    check = probe(out)
    print(
        f"wrote {out} ({check.width}x{check.height}, {check.frame_count} frames, "
        f"{check.fps:g} fps) and {sidecar}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
