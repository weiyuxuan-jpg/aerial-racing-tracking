"""Windows for the recorded live demo (presentation/live_demo.sh).

backdrop  an opaque black window behind the Terminal window. The default Terminal profile on
          this Mac is translucent, so without it whatever else is on the screen would show
          through in the recording.
play      play a video the demo run has just written, at its own frame rate, then show a
          still image, then an end card that stays until --until exists.

Both take --geometry X Y W H in screen points. Nothing here computes a result: the video and
the image are files written by the pipeline earlier in the same demo run.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

SCALE = 2  # Retina: draw at device pixels so the window is sharp


def place(name: str, x: int, y: int, w: int, h: int) -> None:
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(name, w, h)
    cv2.moveWindow(name, x, y)


def fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Letterbox img into a black w x h canvas."""
    s = min(w / img.shape[1], h / img.shape[0])
    size = (round(img.shape[1] * s), round(img.shape[0] * s))
    r = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    out = np.zeros((h, w, 3), np.uint8)
    y0, x0 = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[y0 : y0 + r.shape[0], x0 : x0 + r.shape[1]] = r
    return out


def caption(img: np.ndarray, text: str) -> np.ndarray:
    """A one-line label in the top-left corner, white on black."""
    font, scale, th = cv2.FONT_HERSHEY_SIMPLEX, 0.9 * SCALE / 2, 2
    (tw, tht), _ = cv2.getTextSize(text, font, scale, th)
    cv2.rectangle(img, (0, 0), (tw + 24, tht + 24), (0, 0, 0), -1)
    cv2.putText(img, text, (12, tht + 12), font, scale, (255, 255, 255), th, cv2.LINE_AA)
    return img


def backdrop(args: argparse.Namespace) -> None:
    x, y, w, h = args.geometry
    place("backdrop", x, y, w, h)
    black = np.zeros((h, w, 3), np.uint8)
    until = Path(args.until)
    while not until.exists():
        cv2.imshow("backdrop", black)
        cv2.waitKey(200)


def play(args: argparse.Namespace) -> None:
    x, y, w, h = args.geometry
    name = "demo output"
    place(name, x, y, w, h)
    cw, ch = w * SCALE, h * SCALE
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    label = f"{args.video_label}  (playing at {fps:g} fps, real time)"
    t0, k = time.monotonic(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow(name, caption(fit(frame, cw, ch), label))
        k += 1
        wait = t0 + k / fps - time.monotonic()
        cv2.waitKey(max(1, int(wait * 1000)))
    cap.release()
    img = cv2.imread(args.image)
    if img is not None:
        cv2.imshow(name, caption(fit(img, cw, ch), args.image_label))
        end = time.monotonic() + args.image_seconds
        while time.monotonic() < end:
            cv2.waitKey(100)
    card = np.zeros((ch, cw, 3), np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    step = 34 * SCALE
    top = ch // 2 - (len(args.end_card) - 1) * step // 2
    for i, line in enumerate(args.end_card):
        scale = (1.2 if i == 0 else 0.8) * SCALE / 2
        (tw, _), _ = cv2.getTextSize(line, font, scale, 2)
        cv2.putText(
            card,
            line,
            ((cw - tw) // 2, top + i * step),
            font,
            scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    cv2.imshow(name, card)
    until = Path(args.until)
    end = time.monotonic() + args.hold if args.hold > 0 else float("inf")
    while not until.exists() and time.monotonic() < end:
        cv2.waitKey(200)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="mode", required=True)
    for mode in ("backdrop", "play"):
        p = sub.add_parser(mode)
        p.add_argument("--geometry", type=int, nargs=4, required=True, metavar=("X", "Y", "W", "H"))
        p.add_argument("--until", required=True, help="keep the window until this file exists")
        if mode == "play":
            p.add_argument("--video", required=True)
            p.add_argument("--video-label", default="")
            p.add_argument("--image", required=True)
            p.add_argument("--image-label", default="")
            p.add_argument("--image-seconds", type=float, default=8.0)
            p.add_argument("--end-card", nargs="+", default=["Live demo finished"])
            p.add_argument(
                "--hold",
                type=float,
                default=0,
                help="close the end card after this many s (0: wait for --until)",
            )
    args = ap.parse_args()
    backdrop(args) if args.mode == "backdrop" else play(args)


if __name__ == "__main__":
    main()
