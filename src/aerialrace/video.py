"""Video reading with per-frame timestamps.

The Kalman time step is taken from video timestamps, not from a nominal fps (proposal 5.5),
so frames are yielded together with their presentation time in seconds.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from aerialrace.runinfo import note_input


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


def _open(path: str | Path) -> cv2.VideoCapture:
    # Force the FFmpeg backend so every team member decodes the same way on macOS/Windows/Linux.
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    note_input(path)
    return cap


def probe(path: str | Path) -> VideoInfo:
    cap = _open(path)
    try:
        return VideoInfo(
            path=Path(path),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


def iter_frames(
    path: str | Path, start: int = 0, stop: int | None = None, step: int = 1
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield ``(frame_index, timestamp_s, bgr_frame)`` for frames in ``[start, stop)``."""
    cap = _open(path)
    try:
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        idx = start
        while stop is None or idx < stop:
            if (idx - start) % step:
                if not cap.grab():  # skip without decoding to an array
                    break
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                yield idx, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, frame
            idx += 1
    finally:
        cap.release()


def read_frames(path: str | Path, indices) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield ``(frame_index, timestamp_s, bgr_frame)`` for ``indices`` (ascending), decoding from
    frame 0 without seeking, so the numbers match ``iter_frames(path)`` from the start even where
    seeking is inexact (screen recordings)."""
    wanted = sorted({int(i) for i in indices})
    if not wanted:
        return
    cap = _open(path)
    try:
        j = 0
        for idx in range(wanted[-1] + 1):
            if not cap.grab():
                break
            if idx == wanted[j]:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield idx, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, frame
                j += 1
    finally:
        cap.release()


class H264Writer:
    """Write BGR frames to an H.264 mp4 (plays in VS Code, QuickTime and browsers).

    Uses the ffmpeg binary bundled with imageio-ffmpeg; OpenCV's own mp4v output does not play
    in VS Code's preview. Frame size is fixed by the first frame; use as a context manager.
    """

    def __init__(self, path: str | Path, fps: float, crf: int = 20):
        self.path, self.fps, self.crf = Path(path), fps, crf
        self._gen = None

    def write(self, frame: np.ndarray) -> None:
        if self._gen is None:
            h, w = frame.shape[:2]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._gen = imageio_ffmpeg.write_frames(
                str(self.path),
                (w, h),
                pix_fmt_in="bgr24",
                fps=self.fps,
                codec="libx264",
                macro_block_size=2,  # yuv420p needs even sizes; avoids padding 1080 -> 1088
                quality=None,
                output_params=["-crf", str(self.crf), "-preset", "medium"],
            )
            self._gen.send(None)
        self._gen.send(np.ascontiguousarray(frame))

    def close(self) -> None:
        if self._gen is not None:
            self._gen.close()
            self._gen = None

    def __enter__(self) -> H264Writer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
