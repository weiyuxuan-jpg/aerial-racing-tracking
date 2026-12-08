"""Measurement noise R from repeated annotations (task C-2; proposal 5.5: "R initialised from the
jitter of repeated annotations").

    # one pass per day (pass 1 today, pass 2 on another day), same frames both times
    python scripts/annotation_jitter.py --collect --shot shot01 --annotator "Name" --pass 1
    python scripts/annotation_jitter.py --collect --shot shot01 --annotator "Name" --pass 2
    # R in car sizes^2 from every pair; --write saves configs/real_kalman_r.yaml
    python scripts/annotation_jitter.py --estimate --shots shot01 hua3 [--write]

``--collect`` shows ``--frames`` frames (fixed by ``--seed``, spread over the frames where the
run_real_shot.py front end measured the target) cropped around the car, without the tracker's
box, and you drag the target car's box (Enter / space to accept, c to skip a frame, ESC to stop).
Boxes go to data/annotations/<shot>/repeat_boxes.csv (frame, pass, x, y, w, h, annotator, date).

``--estimate`` pairs pass 1 and pass 2 of each frame, takes the ground point of each box (the
configured ``reference.ground_point``), divides the difference by the car's size there (sqrt(w h),
the mean of the two boxes), and gives R per pass = (1.4826 MAD of the difference)^2 / 2 per axis,
averaged over the axes, in car sizes^2 (dimensionless, so it carries over between shots and
zooms; run_real_shot.py converts it with each shot's initial box). Only full-size development
shots set R (karts keep it and report their NIS). A pair annotated on the same day counts, but is
reported: the protocol asks for another day.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.reference.ground_point import ground_points, setting
from aerialrace.shots import ShotRegistryError, load_shots, use_shot

ANNOTATIONS = "data/annotations"
FILE = "repeat_boxes.csv"
COLUMNS = ["frame", "pass", "x", "y", "w", "h", "annotator", "date"]
CONFIG_OUT = "configs/real_kalman_r.yaml"


def sample_frames(measured: np.ndarray, n: int, seed: int) -> list[int]:
    """``n`` frames spread over the measured frames (one per equal slice, random inside it)."""
    idx = np.flatnonzero(measured)
    if len(idx) == 0:
        return []
    rng = np.random.default_rng(seed)
    slices = np.array_split(idx, min(n, len(idx)))
    return sorted(int(rng.choice(s)) for s in slices if len(s))


def read_boxes(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def append_box(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in COLUMNS})


def pair_differences(rows: list[dict], how: str) -> tuple[np.ndarray, list[bool]]:
    """Per frame annotated in both passes: (ground point 2 - ground point 1) / car size, and
    whether the two passes were on the same day."""
    by = {}
    for r in rows:
        by.setdefault(int(r["frame"]), {})[int(r["pass"])] = r
    diffs, same_day = [], []
    for f in sorted(by):
        if 1 not in by[f] or 2 not in by[f]:
            continue
        a, b = by[f][1], by[f][2]
        boxes = np.array([[float(r[k]) for k in ("x", "y", "w", "h")] for r in (a, b)])
        g = ground_points(boxes, how)
        size = float(np.mean(np.sqrt(boxes[:, 2] * boxes[:, 3])))
        diffs.append((g[1] - g[0]) / size)
        same_day.append(a["date"] == b["date"])
    return np.array(diffs).reshape(-1, 2), same_day


def r_from_differences(d: np.ndarray) -> float:
    """R per pass (car sizes^2): robust variance of the difference / 2, mean of the two axes."""
    if len(d) < 3:
        raise ValueError(f"need >= 3 frames annotated twice, have {len(d)}")
    med = np.median(d, axis=0)
    sigma = 1.4826 * np.median(np.abs(d - med), axis=0)
    return float(np.mean(sigma**2) / 2)


def collect(shot: str, frames: list[int], video: Path, out: Path, who: str, pass_no: int, fe):
    import cv2

    from aerialrace.video import read_frames

    done = {int(r["frame"]) for r in read_boxes(out) if int(r["pass"]) == pass_no}
    todo = [f for f in frames if f not in done]
    print(f"{shot}: pass {pass_no}, {len(todo)} of {len(frames)} frames to annotate")
    for f, _, frame in read_frames(video, todo):
        b = fe["boxes"][f] if np.all(np.isfinite(fe["boxes"][f])) else fe["csrt_boxes"][f]
        cx, cy, size = b[0] + b[2] / 2, b[1] + b[3] / 2, float(np.sqrt(b[2] * b[3]))
        half = int(6 * size)
        x0, y0 = max(0, int(cx) - half), max(0, int(cy) - half)
        crop = frame[y0 : int(cy) + half, x0 : int(cx) + half]
        s = min(4.0, 900 / max(crop.shape[:2]))
        view = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        win = f"{shot} frame {f}: drag the target car's box, Enter to accept, c to skip"
        x, y, w, h = cv2.selectROI(win, view, showCrosshair=True)
        cv2.destroyWindow(win)
        if w == 0 or h == 0:  # c / ESC: nothing drawn
            continue
        append_box(
            out,
            {
                "frame": f,
                "pass": pass_no,
                "x": round(x0 + x / s, 2),
                "y": round(y0 + y / s, 2),
                "w": round(w / s, 2),
                "h": round(h / s, 2),
                "annotator": who,
                "date": dt.date.today().isoformat(),
            },
        )
    left = len(
        set(frames) - {int(r["frame"]) for r in read_boxes(out) if int(r["pass"]) == pass_no}
    )
    print(f"{out}: pass {pass_no} has {len(frames) - left} of {len(frames)} frames")


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--collect", action="store_true")
    mode.add_argument("--estimate", action="store_true")
    ap.add_argument("--shot", default=None, help="--collect: the shot")
    ap.add_argument("--shots", nargs="+", default=None, help="--estimate: development shots")
    ap.add_argument("--annotator", default="")
    ap.add_argument("--pass", dest="pass_no", type=int, choices=(1, 2), default=1)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write", action="store_true", help=f"--estimate: write {CONFIG_OUT}")
    args = ap.parse_args()
    cfg = load_config(args.config)
    reg = load_shots()
    if args.collect:
        if not args.shot or not args.annotator.strip():
            ap.error("--collect needs --shot and --annotator")
        s = reg.shots[args.shot]
        from aerialrace.pipeline.real import load_front_end

        fe = load_front_end(resolve(cfg["paths"]["outputs"]) / "real" / args.shot / "front_end.npz")
        measured = np.all(np.isfinite(fe["boxes"]), axis=1)
        frames = sample_frames(measured, args.frames, args.seed)
        out = resolve(ANNOTATIONS) / args.shot / FILE
        collect(args.shot, frames, resolve(s.video), out, args.annotator.strip(), args.pass_no, fe)
        return 0
    shots = args.shots or [s.name for s in reg.select("dev", "full_size")]
    out_dir = resolve(cfg["paths"]["outputs"]) / "annotation_jitter"
    runinfo.configure(cfg, roots=[out_dir, resolve("configs")], config_path=args.config, args=args)
    how = setting(cfg)
    all_d, same, per_shot = [], [], {}
    for name in shots:
        s = reg.shots[name]
        try:  # R is set on development shots (task 0-7)
            use_shot(reg, s.video, "tune", "annotation_jitter", cfg)
        except ShotRegistryError as e:
            raise SystemExit(str(e)) from None
        if s.stratum != "full_size":
            raise SystemExit(f"{name}: R is set on full-size development shots only")
        path = resolve(ANNOTATIONS) / name / FILE
        runinfo.note_input(path)
        d, sd = pair_differences(read_boxes(path), how)
        per_shot[name] = {"pairs": len(d), "same_day_pairs": int(sum(sd))}
        if len(d) >= 3:
            per_shot[name]["r_cs2"] = r_from_differences(d)
        all_d.append(d)
        same += sd
    d = np.vstack(all_d) if all_d else np.empty((0, 2))
    try:
        r = r_from_differences(d)
    except ValueError as e:
        raise SystemExit(f"{e}: annotate pass 1 and pass 2 first (--collect)") from None
    summary = {
        "r_cs2": r,
        "sigma_cs": float(np.sqrt(r)),
        "pairs": len(d),
        "same_day_pairs": int(sum(same)),
        "ground_point": how,
        "shots": per_shot,
        "note": "R per pass in car sizes^2 (sqrt(w h) of the box); run_real_shot.py multiplies "
        "it by the squared size of each shot's initial box",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if sum(same):
        print(
            f"note: {sum(same)} pair(s) annotated on the same day (the protocol asks for another)"
        )
    if args.write:
        src = f"scripts/annotation_jitter.py, {len(d)} pairs on {', '.join(per_shot)}, {how}"
        text = (
            f"# Measurement noise R from repeated annotations (task C-2); written by\n"
            f"# scripts/annotation_jitter.py --estimate on {dt.date.today().isoformat()}.\n"
            f'r_cs2: {r:.6g}\nsource: "{src}"\n'
        )
        resolve(CONFIG_OUT).write_text(text, encoding="utf-8")
        print(f"wrote {CONFIG_OUT}; set real.kalman.r_from_annotation: {CONFIG_OUT} to use it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
