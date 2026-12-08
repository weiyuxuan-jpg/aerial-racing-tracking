"""Check the Python/OpenCV environment and smoke-test the core building blocks on the pilot clip.

Runs one frame pair through Shi-Tomasi + pyramidal KLT + RANSAC, initialises CSRT, and
writes/re-reads a short mp4. This is an environment check, not the Stage A implementation.

Usage:  python scripts/check_env.py [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import platform
import sys

import cv2
import imageio_ffmpeg
import numpy as np

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.video import iter_frames, probe

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'OK' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    runinfo.configure(cfg, config_path=args.config, args=args)
    reg = cfg["registration"]

    print("Environment")
    print(f"  Python  {platform.python_version()}  ({sys.executable})")
    print(f"  NumPy   {np.__version__}")
    print(f"  OpenCV  {cv2.__version__}")
    build = cv2.getBuildInformation()
    check(
        "OpenCV FFMPEG video backend",
        any("FFMPEG:" in line and "YES" in line for line in build.splitlines()),
    )
    check("CSRT tracker (opencv-contrib)", hasattr(cv2, "TrackerCSRT"))
    check("bundled ffmpeg binary", bool(imageio_ffmpeg.get_ffmpeg_exe()))

    path = resolve(cfg["video"]["path"])
    print(f"\nPilot clip  {path}")
    if not path.exists():
        check("clip present", False, "put the clip at the configured video.path")
        return 1
    info = probe(path)
    print(
        f"  {info.width}x{info.height}  {info.fps:.3f} fps  {info.frame_count} frames"
        f"  {info.duration_s:.1f} s"
    )

    (i0, t0, f0), (i1, t1, f1) = list(iter_frames(path, stop=2))
    check("timestamps increase", t1 > t0, f"dt = {1000 * (t1 - t0):.1f} ms")

    s = reg["work_scale"]
    g0, g1 = (
        cv2.cvtColor(
            cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
        )
        for f in (f0, f1)
    )
    p0 = cv2.goodFeaturesToTrack(g0, reg["max_corners"], reg["quality_level"], reg["min_distance"])
    win = (reg["klt_win_size"], reg["klt_win_size"])
    p1, st, _ = cv2.calcOpticalFlowPyrLK(
        g0, g1, p0, None, winSize=win, maxLevel=reg["klt_max_level"]
    )
    good = st.ravel() == 1
    H, inliers = cv2.findHomography(
        p0[good],
        p1[good],
        cv2.RANSAC,
        reg["ransac_reproj_threshold_px"],
        confidence=reg["ransac_confidence"],
    )
    ratio = float(inliers.mean()) if inliers is not None else 0.0
    check(
        "KLT + RANSAC homography",
        H is not None,
        f"{good.sum()}/{len(p0)} corners tracked, inlier ratio {ratio:.2f}",
    )

    h, w = f0.shape[:2]
    tracker = cv2.TrackerCSRT.create()
    tracker.init(f0, (w // 2 - 60, h // 2 - 40, 120, 80))
    ok, _ = tracker.update(f1)
    check("CSRT init + update", True, f"update returned {ok}")

    out_dir = resolve(cfg["paths"]["outputs"]) / "check_env"
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "frame0.jpg"), f0)
    clip = out_dir / "writer_test.mp4"
    small = (w // 4, h // 4)
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), info.fps, small)
    for f in (f0, f1) * 5:
        writer.write(cv2.resize(f, small))
    writer.release()
    check("VideoWriter mp4 round trip", probe(clip).frame_count == 10, str(out_dir))

    print("\nAll checks passed." if not failures else f"\nFailed: {', '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
