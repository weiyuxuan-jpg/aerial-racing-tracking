"""Generate synthetic shots with exact ground truth (proposal 6.2) into data/synthetic/<scenario>/.

  frames.mp4          the rendered shot (H.264; experiments that need lossless frames can render
                      them in memory with aerialrace.synthetic.SyntheticSequence instead)
  ground_truth.npz    per frame: G (world -> frame), H_{0<-t}, camera pose; with a car also its
                      ground point (frame / reference / world px), box, tyre points, true speed,
                      visibility, hidden fraction, stop intervals; rival cars' boxes and points
  car_track.csv       the car ground truth as a table (one row per frame)
  stops.json          stop intervals in seconds and frames, with their definition (+ occluders)
  preview.mp4         frames with the ground truth drawn on (box, ground point, speeds, stops)
  car_speed.png       true speed vs. the speed seen in raw image coordinates (what C0 measures)

Usage:  python scripts/make_synthetic.py [--scenario follow_car ...] [--seeds K ...]
                                         [--max-frames N] [--no-preview]

``--seeds``: realisation k of each scenario, rendered with the scenario's seed + k *
``synthetic.seed_stride`` into data/synthetic/<scenario>_s<k>/ (k = 0: the scenario itself, in
data/synthetic/<scenario>/). The seed drives the camera's random vibration and the sensor noise
(and where occluders have random parts); the car's route, speed profile and stops and the camera's
planned motion stay the same.
"""

from __future__ import annotations

import argparse
import json
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.synthetic.difficulty import resolve_scenario
from aerialrace.synthetic.generator import SyntheticSequence, load_background
from aerialrace.video import H264Writer
from aerialrace.viz import (
    CONDITION_COLOURS,
    GRID,
    INK,
    INK_2,
    SERIES,
    SURFACE,
    draw_label,
    style_axes,
)


def draw_ground_truth(img: np.ndarray, st: dict, in_stop: bool, rivals=()) -> np.ndarray:
    out = img.copy()
    for r in rivals:  # rival cars: magenta boxes
        x, y, w, h = (int(round(v)) for v in r["bbox"])
        cv2.rectangle(out, (x, y), (x + w, y + h), (200, 60, 220), 1, cv2.LINE_AA)
    x, y, w, h = (int(round(st[k])) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
    cv2.rectangle(out, (x, y), (x + w, y + h), (255, 220, 0), 1, cv2.LINE_AA)
    for px, py in st["tyres_frame"]:
        cv2.circle(out, (int(round(px)), int(round(py))), 2, (80, 200, 60), -1, cv2.LINE_AA)
    cv2.circle(
        out,
        (int(round(st["box_centre_x"])), int(round(st["box_centre_y"]))),
        3,
        (0, 220, 255),
        -1,
        cv2.LINE_AA,
    )
    cv2.drawMarker(
        out,
        (int(round(st["frame_x"])), int(round(st["frame_y"]))),
        (60, 60, 255),
        cv2.MARKER_CROSS,
        14,
        2,
        cv2.LINE_AA,
    )
    state = "STOP (ground truth)" if in_stop else "moving"
    hidden = ""
    if st["occluded_fraction"] > 0 or st["shaded_fraction"] > 0:
        hidden = f"  hidden {st['occluded_fraction']:.0%}  shaded {st['shaded_fraction']:.0%}"
    draw_label(
        out,
        f"t={st['t_s']:5.2f}s  true speed {st['speed_ref_px_s']:6.1f} px_ref/s  "
        f"image speed {st['speed_image_px_s']:6.1f} px/s  {state}{hidden}",
        (12, 28),
        0.6,
    )
    draw_label(
        out,
        "cyan box = visible body   red + = ground point   yellow = box centre   "
        "green = tyre contacts" + ("   magenta = rival car" if len(rivals) else ""),
        (12, out.shape[0] - 14),
        0.5,
    )
    return out


def plot_speed(rows: list[dict], stops: list[dict], title: str, path) -> None:
    t = np.array([r["t_s"] for r in rows])
    fig, ax = plt.subplots(figsize=(10, 3.4), facecolor=SURFACE)
    for st in stops:
        ax.axvspan(*st["slow_s"], color=GRID, alpha=0.8, linewidth=0)
        ax.text(
            sum(st["slow_s"]) / 2,
            0.97,
            "stop",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            color=INK_2,
            fontsize=8,
        )
    ax.plot(
        t,
        [r["speed_ref_px_s"] for r in rows],
        color=SERIES,
        linewidth=2,
        label="true speed in the reference frame (px_ref/s)",
    )
    ax.plot(
        t,
        [r["speed_image_px_s"] for r in rows],
        color=CONDITION_COLOURS["C0"],
        linewidth=2,
        label="speed in raw image coordinates (what C0 sees, px/s)",
    )
    ax.set_ylim(bottom=0)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=2,
        frameon=False,
        fontsize=8,
        labelcolor=INK_2,
    )
    style_axes(ax, "speed")
    ax.set_xlabel("time (s)", color=INK_2, fontsize=9)
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=24)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def realisation(scenario: str, sc: dict, k: int, stride: int) -> tuple[str, dict]:
    """Realisation k of a scenario: its folder name and the scenario with seed + k * stride."""
    name = scenario if k == 0 else f"{scenario}_s{k}"
    return name, sc | {"seed": sc.get("seed", 0) + k * stride}


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    ap.add_argument("--scenario", nargs="*", help="scenarios to generate (default: all)")
    ap.add_argument("--max-frames", type=int, default=None, help="stop early (quick test)")
    ap.add_argument("--no-preview", action="store_true", help="skip preview.mp4")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0], help="realisations (default: 0)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    runinfo.configure(
        cfg, roots=[resolve(cfg["paths"]["data"]) / "synthetic"], config_path=args.config, args=args
    )
    syn = cfg["synthetic"]
    names = args.scenario or list(syn["scenarios"])
    bg = load_background(syn["background"])
    jobs = [(name, k) for name in names for k in args.seeds]
    for scenario, k in jobs:
        sc = resolve_scenario(
            syn["scenarios"], scenario, syn["fps"], cfg["stage_c"]["world_px_per_m"]
        )
        name, sc = realisation(scenario, sc, k, syn["seed_stride"])
        seq = SyntheticSequence(
            bg,
            sc,
            syn["frame_size"],
            syn["fps"],
            centre_line=syn.get("track_centre_line"),
            stop_alpha=cfg["stop_rule"]["alpha"],
        )
        out = resolve(cfg["paths"]["data"]) / "synthetic" / name
        out.mkdir(parents=True, exist_ok=True)
        n = min(seq.n_frames, args.max_frames or seq.n_frames)
        seq.save_ground_truth(out)
        has_car = seq.motion is not None
        stops = seq.stops() if has_car else []
        in_stop = np.zeros(seq.n_frames, bool)
        for st in stops:
            in_stop[st["slow_frames"][0] : st["slow_frames"][1] + 1] = True

        frames = H264Writer(out / "frames.mp4", seq.fps)
        preview = (
            None if (args.no_preview or not has_car) else H264Writer(out / "preview.mp4", seq.fps)
        )
        rows = []
        for i in tqdm(range(n), desc=name, unit="frame"):
            f = seq.render(i)
            frames.write(f.image)
            if has_car:
                st = seq.car_state(i)
                rows.append(st)
                if preview is not None:
                    rivals = seq.rival_states(i)
                    preview.write(draw_ground_truth(f.image, st, in_stop[i], rivals))
        frames.close()
        if preview is not None:
            preview.close()
        if has_car:
            plot_speed(
                rows,
                stops,
                f"{name}: the car's true speed vs. raw image motion",
                out / "car_speed.png",
            )
        info = {
            "scenario": scenario,
            "shot": name,
            "seed": sc["seed"],
            "frames": n,
            "fps": seq.fps,
            "frame_size": list(seq.frame_size),
            "car": has_car,
            "stops": len(stops),
            "rivals": len(seq.rivals),
            "occluders": 0 if seq.occluders is None else len(seq.occluders.items),
            "camera_clamped_fraction": round(seq.path.clamped_fraction, 4),
        }
        print(json.dumps(info))
        print(f"  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
