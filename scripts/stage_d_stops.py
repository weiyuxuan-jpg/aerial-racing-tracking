"""Stage D on synthetic shots (RQ3): stop candidates from Stage C trajectories vs. ground truth.

For each shot (dev, test), measurement source (M-auto = CSRT box centre, M-GT = true ground
point), condition (C0-C3) and trajectory (filtered = causal Kalman, smoothed = RTS), the stop rule
of proposal 5.6 runs on the speed in px_ref/s with Stage C's validity flags. Candidates are matched
one-to-one to the ground-truth stops (``slow_s`` in stops.json) by temporal IoU >= 0.3 (7.2).

A ground-truth stop is counted for a condition only if that condition observes it (>= 80 % valid
frames inside the stop); otherwise it is excluded, as proposal 5.6 prescribes. This matters for
C3, which has no estimate once the camera leaves frame 0's view.

The rule uses the proposal's initial values (alpha 0.1, beta 0.3, T_d 1 s); nothing is tuned here.
With only four ground-truth stops in total, results are counts, not rates to generalise from.

Outputs (outputs/stage_d/):
  candidates.csv            every candidate, with its match, IoU and onset error
  stops_eval.csv            every ground-truth stop per configuration: counted, matched, onset error
  metrics.csv               per shot and pooled: TP/FP/FN, precision, recall, F1, FA/min, onset
  review_<shot>.json        reviewer package for the core configuration (M-auto, C2, smoothed)
  candidates/<shot>/        one folder per core candidate (task D-2): candidate.json, thumb.jpg,
                            clip.mp4 (3 s either side), and candidates.csv
  timeline_<shot>.png       candidates vs. ground-truth stops for every condition (M-auto)
  summary.json

The core lives in aerialrace.pipeline.stage_d, so any list of Stage C shots works (the RQ4 sweep
reuses it on in-memory trajectories).

Usage:  python scripts/stage_d_stops.py [--shots DIR ...]   (run scripts/stage_c_tracking.py first)
        DIR: synthetic shot folders (default: stage_c.dev and stage_c.test in the config)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.events.package import make_items, make_package, simple_render
from aerialrace.events.stop_rule import StopRuleParams, detect_stops
from aerialrace.pipeline.stage_d import (
    CONDITIONS,
    SOURCES,
    TRAJECTORIES,
    evaluate_shot,
    pooled,
    speed_series,
)
from aerialrace.viz import CONDITION_COLOURS, GRID, INK, INK_2, MUTED, SURFACE


def evaluate(shot: str, seq_dir: Path, traj_dir: Path, p: StopRuleParams, iou_thr: float):
    meta = json.loads((seq_dir / "stops.json").read_text())
    trajectories = {
        (src, c): pd.read_csv(traj_dir / f"trajectory_{src}_{c}.csv")
        for src in SOURCES
        for c in CONDITIONS
    }
    rows = evaluate_shot(shot, meta["stops"], meta["fps"], trajectories, p, iou_thr)
    return (*rows, meta["stops"])


def package_for(shot, seq_dir: Path, traj_dir: Path, p, root: Path, no_clips: bool):
    """Task D-2: a review package per candidate of the core configuration (M-auto, C2, RTS),
    drawn with the CSRT box, the last 2 s of the trajectory mapped into each frame, and the speed
    strip; registration-invalid share from C2's validity. No monitor or background check runs on
    synthetic shots, so those marks are None."""
    df = pd.read_csv(traj_dir / "trajectory_auto_C2.csv")
    t, v, valid = speed_series(df, "s")
    cands = [x.as_dict() for x in detect_stops(t, v, valid, p)]
    with np.load(traj_dir / "front_end.npz") as fe:
        H, fps = fe["H_C2"], float(fe["fps"])
        c2_valid = fe["q_c2_valid"] if "q_c2_valid" in fe.files else None
    boxes = pd.read_csv(traj_dir / "tracker.csv")[["x", "y", "w", "h"]].to_numpy(float)
    pos = df[["x_s", "y_s"]].to_numpy(float)
    back = max(1, round(2.0 * fps))

    def trail(i):
        if not np.isfinite(H[i]).all():
            return None
        seg = pos[max(0, i - back) : i + 1]
        q = np.c_[seg, np.ones(len(seg))] @ np.linalg.inv(H[i]).T
        return q[:, :2] / q[:, 2:3]

    invalid = None if c2_valid is None else ~(np.nan_to_num(c2_valid, nan=1.0) > 0)
    items = make_items(shot, "M-auto / C2 / RTS-smoothed", cands, t, "px_ref/s", invalid)
    spans = [(x["start_s"], x["end_s"]) for x in cands]
    render = simple_render(t, v, spans, boxes, trail, title=f"{shot} M-auto C2 RTS")
    video = seq_dir / "frames.mp4"
    return make_package(root, items, video, fps, render, len(t), clips=not no_clips)


def plot_timeline(
    shot: str, cands: pd.DataFrame, stops: list[dict], traj_dir: Path, duration: float, path: Path
) -> None:
    rows = [(c, traj) for c in CONDITIONS for traj in TRAJECTORIES]
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(rows) + 1.4), facecolor=SURFACE)
    for k, st in enumerate(stops):
        ax.axvspan(*st["slow_s"], color=GRID, alpha=0.9, linewidth=0)
        ax.text(
            sum(st["slow_s"]) / 2,
            -0.75,
            f"stop {k}",
            ha="center",
            va="bottom",
            color=INK_2,
            fontsize=8,
        )
    for y, (c, traj) in enumerate(rows):
        df = pd.read_csv(traj_dir / f"trajectory_auto_{c}.csv")
        t, _, valid = speed_series(df, TRAJECTORIES[traj])
        ax.plot(np.where(valid, t, np.nan), np.full(len(t), y), color=MUTED, linewidth=0.8)
        sel = cands[
            (cands["source"] == "M-auto")
            & (cands["condition"] == c)
            & (cands["trajectory"] == traj)
        ]
        colour = CONDITION_COLOURS[c]
        for _, r in sel.iterrows():
            hit = not math.isnan(r["iou"])
            ax.barh(
                y,
                r["end_s"] - r["start_s"],
                left=r["start_s"],
                height=0.55,
                color=colour if hit else SURFACE,
                edgecolor=colour,
                linewidth=1.5,
            )
            if not hit:
                ax.text(r["end_s"] + 0.2, y, "false alarm", va="center", color=INK_2, fontsize=7)
    ax.set_yticks(range(len(rows)), [f"{c} {traj}" for c, traj in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, duration)
    ax.set_ylim(len(rows) - 0.4, -0.9)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_xlabel("time (s)", color=INK_2, fontsize=9)
    ax.set_title(
        f"{shot}: stop candidates (M-auto). Filled = matched a ground-truth stop, "
        "outlined = false alarm; thin line = valid frames",
        loc="left",
        color=INK,
        fontsize=9,
    )
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    ap.add_argument("--shots", nargs="+", default=None, help="synthetic shot folders")
    ap.add_argument("--no-clips", action="store_true", help="packages without clip.mp4 (D-2)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    runinfo.configure(cfg, config_path=args.config, args=args)
    p = StopRuleParams.from_config(cfg["stop_rule"])
    iou_thr = cfg["evaluation"]["event_iou_threshold"]
    out = resolve(cfg["paths"]["outputs"]) / "stage_d"
    out.mkdir(parents=True, exist_ok=True)

    all_c, all_s, all_m = [], [], []
    test = cfg["stage_c"]["test"]
    shot_dirs = args.shots or [cfg["stage_c"]["dev"], *(test if isinstance(test, list) else [test])]
    for seq_dir in map(resolve, shot_dirs):
        shot = seq_dir.name
        traj_dir = resolve(cfg["paths"]["outputs"]) / "stage_c" / shot
        if not (traj_dir / "trajectory_auto_C0.csv").exists():
            sys.exit(f"missing Stage C output in {traj_dir}: run scripts/stage_c_tracking.py first")
        c_rows, s_rows, m_rows, package, stops = evaluate(shot, seq_dir, traj_dir, p, iou_thr)
        all_c += c_rows
        all_s += s_rows
        all_m += m_rows
        (out / f"review_{shot}.json").write_text(json.dumps(package, indent=2))
        duration = pd.read_csv(traj_dir / "trajectory_auto_C0.csv")["t_s"].max()
        plot_timeline(
            shot, pd.DataFrame(c_rows), stops, traj_dir, duration, out / f"timeline_{shot}.png"
        )
        n = len(package_for(shot, seq_dir, traj_dir, p, out / "candidates" / shot, args.no_clips))
        print(f"{shot}: {n} candidate package(s) in {out / 'candidates' / shot}")

    cands, stops_eval, metrics = pd.DataFrame(all_c), pd.DataFrame(all_s), pd.DataFrame(all_m)
    pool = pooled(metrics)
    cands.round(4).to_csv(out / "candidates.csv", index=False)
    stops_eval.round(4).to_csv(out / "stops_eval.csv", index=False)
    table = pd.concat([metrics, pool], ignore_index=True)
    table.round(4).to_csv(out / "metrics.csv", index=False)
    summary = {
        "rule": {k: v for k, v in vars(p).items()},
        "iou_threshold": iou_thr,
        "pooled": pool.drop(columns=["onset_errors_s"]).round(4).to_dict(orient="records"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=list))

    show = pool[
        [
            "source",
            "condition",
            "trajectory",
            "stops",
            "candidates",
            "tp",
            "fp",
            "fn",
            "precision",
            "recall",
            "excluded_stops",
            "onset_mean_s",
            "onset_mean_abs_s",
        ]
    ]
    print(f"Pooled over {len(shot_dirs)} shots ({int(pool['stops'].max())} ground-truth stops):")
    print(show.round(3).to_string(index=False))
    print(f"\nOutputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
