"""Record presentation/live_demo.command as one take, with nothing else on screen.

1. An opaque black backdrop window goes up first (the Terminal profile here is translucent).
2. Terminal opens live_demo.command, which sizes and places its own window, then waits.
3. The Terminal window's bounds are read from the window server, and `screencapture -v`
   records exactly that rectangle for a fixed time (it cannot be stopped early without losing
   the file, so the demo ends on an end card that stays until the recording stops).
4. The demo starts. Its result video plays in a window placed over the Terminal window.

Nothing is edited afterwards: the .mov is what screencapture wrote.

    .venv/bin/python presentation/record_demo.py [--seconds 160]

The process that runs this needs the macOS Screen Recording permission. The Terminal windows
stay open afterwards (Terminal keeps finished windows); close them by hand.
"""

from __future__ import annotations

import argparse
import ctypes
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CTL = ROOT / "outputs" / "demo_ctl"
DEMO_OUT = ROOT / "outputs" / "demo"
PY = str(ROOT / ".venv" / "bin" / "python")

CG = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
CF = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
VP = ctypes.c_void_p


class CGRect(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_double),
        ("y", ctypes.c_double),
        ("w", ctypes.c_double),
        ("h", ctypes.c_double),
    ]


CG.CGWindowListCopyWindowInfo.restype = VP
CG.CGWindowListCopyWindowInfo.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
CG.CGMainDisplayID.restype = ctypes.c_uint32
CG.CGDisplayBounds.restype = CGRect
CG.CGDisplayBounds.argtypes = [ctypes.c_uint32]
CG.CGRectMakeWithDictionaryRepresentation.argtypes = [VP, ctypes.POINTER(CGRect)]
CF.CFArrayGetCount.restype = ctypes.c_long
CF.CFArrayGetCount.argtypes = [VP]
CF.CFArrayGetValueAtIndex.restype = VP
CF.CFArrayGetValueAtIndex.argtypes = [VP, ctypes.c_long]
CF.CFDictionaryGetValue.restype = VP
CF.CFDictionaryGetValue.argtypes = [VP, VP]
CF.CFStringGetCString.argtypes = [VP, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
CF.CFNumberGetValue.argtypes = [VP, ctypes.c_int, VP]


def _cfstr(ref: int | None) -> str:
    if not ref:
        return ""
    buf = ctypes.create_string_buffer(1024)
    CF.CFStringGetCString(ref, buf, 1024, 0x08000100)  # UTF-8
    return buf.value.decode()


def windows(owner_prefix: str) -> list[tuple[str, tuple[int, int, int, int]]]:
    """(title, (x, y, w, h)) in screen points of the on-screen normal windows of one app."""
    key = lambda name: VP.in_dll(CG, name).value  # noqa: E731
    arr = CG.CGWindowListCopyWindowInfo(1 | 16, 0)  # on screen only, no desktop elements
    out = []
    for i in range(CF.CFArrayGetCount(arr)):
        d = CF.CFArrayGetValueAtIndex(arr, i)
        if (
            not _cfstr(CF.CFDictionaryGetValue(d, key("kCGWindowOwnerName")))
            .lower()
            .startswith(owner_prefix)
        ):
            continue
        layer = ctypes.c_int(0)
        CF.CFNumberGetValue(
            CF.CFDictionaryGetValue(d, key("kCGWindowLayer")), 3, ctypes.byref(layer)
        )
        if layer.value != 0:
            continue
        r = CGRect()
        CG.CGRectMakeWithDictionaryRepresentation(
            CF.CFDictionaryGetValue(d, key("kCGWindowBounds")), ctypes.byref(r)
        )
        out.append(
            (
                _cfstr(CF.CFDictionaryGetValue(d, key("kCGWindowName"))),
                (round(r.x), round(r.y), round(r.w), round(r.h)),
            )
        )
    return out


def _window(owner_prefix: str, title_part: str) -> tuple[int, int, int, int] | None:
    return next((b for t, b in windows(owner_prefix) if title_part in t), None)


def wait_for(cond, timeout: float, what: str):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = cond()
        if v:
            return v
        time.sleep(0.2)
    sys.exit(f"timed out waiting for {what}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--seconds", type=int, default=160, help="length of the recording")
    ap.add_argument("--cols", type=int, default=140)
    ap.add_argument("--rows", type=int, default=38)
    ap.add_argument(
        "--out", default=None, help="default: outputs/presentation/live_demo_<time>.mov"
    )
    args = ap.parse_args()

    out = (
        Path(args.out)
        if args.out
        else ROOT / "outputs" / "presentation" / f"live_demo_{datetime.now():%Y%m%d_%H%M}.mov"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(CTL, ignore_errors=True)
    shutil.rmtree(DEMO_OUT, ignore_errors=True)
    CTL.mkdir(parents=True)
    screen = CG.CGDisplayBounds(CG.CGMainDisplayID())
    sw, sh = round(screen.w), round(screen.h)

    # 1. Backdrop over the whole screen below the menu bar; learn the menu-bar offset and the
    #    title-bar height from where the window server puts it.
    backdrop = subprocess.Popen(
        [
            PY,
            str(ROOT / "presentation" / "demo_window.py"),
            "backdrop",
            "--geometry",
            "0",
            "0",
            str(sw),
            str(sh - 140),
            "--until",
            str(CTL / "stop"),
        ]
    )
    _, by, _, bh = wait_for(lambda: _window("python", "backdrop"), 20, "the backdrop window")
    menu, title_bar = by, bh - (sh - 140)

    # 2. Terminal, centred; its size comes from the column and row counts.
    est_w, est_h = round(args.cols * 7.0 + 20), round(args.rows * 15.5 + title_bar)
    tx, ty = (sw - est_w) // 2, max(0, (sh - menu - 80 - est_h) // 2)
    (CTL / "terminal").write_text(f"{tx} {ty} {args.cols} {args.rows}\n")
    (CTL / "armed").touch()
    subprocess.run(
        ["open", "-a", "Terminal", str(ROOT / "presentation" / "live_demo.command")], check=True
    )
    wait_for(lambda: (CTL / "ready").exists(), 30, "live_demo.command")
    time.sleep(1.0)
    x, y, w, h = wait_for(lambda: _window("terminal", "live demo"), 10, "the Terminal window")
    (CTL / "player").write_text(f"{x} {y - menu} {w} {h - title_bar}\n")
    print(
        f"screen {sw}x{sh} pt, menu bar {menu} pt, title bar {title_bar} pt;",
        f"recording {x},{y} {w}x{h} pt",
    )

    # 3. Record that rectangle for a fixed time, then start the demo.
    rec = subprocess.Popen(
        ["screencapture", "-v", "-x", "-V", str(args.seconds), f"-R{x},{y},{w},{h}", str(out)]
    )
    time.sleep(2.0)
    (CTL / "go").touch()
    t0 = time.monotonic()
    rec.wait(timeout=args.seconds + 60)
    print(f"recording finished after {time.monotonic() - t0:.0f} s of demo: {out}")
    (CTL / "stop").touch()
    backdrop.wait(timeout=20)


if __name__ == "__main__":
    main()
