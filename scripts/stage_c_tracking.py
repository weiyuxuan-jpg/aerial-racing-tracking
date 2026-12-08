"""Stage C on synthetic shots (RQ2): CSRT tracking, C0-C3 mapping, Kalman filter + RTS smoother.

Front end (per shot, one pass over frames.mp4): CSRT is initialised from the first ground-truth
box ("manual" init) and re-initialised from ground truth when it loses the car (counted) and a
reviewer could see the car (not hidden under an occluder). The dilated car box is masked out of
camera-motion estimation (Stage A), and C1/C2/C3 give H_{0<-t} per frame (C0: identity). The
core lives in aerialrace.pipeline.stage_c, so any shot list works (and the RQ4 sweep reuses it).

Back end: the ground point g_t is mapped into frame 0 by each condition and filtered with a
constant-velocity Kalman filter (Mahalanobis gating, trajectory split at long gaps) and the RTS
smoother. Two measurement sources (proposal 7.1): M-auto = centre of the CSRT box, the real
pipeline; M-GT = the true ground point, which isolates registration error from tracking error.

Protocol: R comes from the tracker's jitter on the development shot, and q is tuned per condition
and source on that shot (minimum filtered speed error). Each test shot is scored once with those
parameters, on the true track plane (synthetic R = world): positions in m, speeds in m/s. With
several test shots (``stage_c.test``: realisations of one scenario, task C-5) every metric is also
given as the mean, minimum and maximum over them (test_summary.csv); shots are never pooled
frame by frame.

Outputs (outputs/stage_c/<shot>/):
  front_end.npz           tracker boxes, re-inits, H_{0<-t} per condition, per-frame quality
                          signals (reuse: --reuse)
  tracker.csv             per frame: CSRT box, ground-truth box, IoU, centre error, re-init
  trajectory_<src>_<C>.csv   filtered + smoothed state, world position/speed, status (Stage D input)
  metrics.csv, summary.json
  speed.png, trajectory_map.png, position_error.png   (test shots)
  outputs/stage_c/tuning.json   R and the q chosen per condition / source on the dev shot
  outputs/stage_c/test_summary.csv   per source, condition and trajectory: mean / min / max of
                          each metric over the test shots, and their number

Usage:  python scripts/stage_c_tracking.py [--reuse] [--max-frames N]
                                           [--dev DIR] [--test DIR [DIR ...]]
        (default shots: stage_c.dev / stage_c.test in the config)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.evaluation.trajectory import position_error
from aerialrace.pipeline.stage_c import (
    ALL,
    NAMES,
    SOURCES,
    breaks_for,
    invalid_fractions,
    load_truth,
    measurements,
    params,
    run_condition,
    run_front_end,
    score,
    split_masks,
    tracker_jitter_r,
    tracker_summary,
    tracker_table,
    trajectory_table,
    tune,
)
from aerialrace.reference.ground_point import setting as ground_point_setting
from aerialrace.registration.chains import CONDITIONS
from aerialrace.synthetic.generator import load_background
from aerialrace.video import iter_frames, probe
from aerialrace.viz import CONDITION_COLOURS, GRID, INK, INK_2, SURFACE, style_axes

# ---------------------------------------------------------------- outputs

KEYS = ["source", "condition", "trajectory"]
SUMMARY_METRICS = ["coverage", "pos_median_m", "pos_rmse_m", "pos_p95_m", "speed_rmse_ms",
                   "mean_speed_in_stops_ms", "gated_frames", "segments"]  # fmt: skip


def test_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """Per (source, condition, trajectory): mean, min and max of every numeric metric over the
    test shots (one row per shot each), and the number of shots; a shot's NaN is skipped."""
    num = [c for c in metrics.columns if c not in KEYS + ["shot", "role", "q"]]
    num = [c for c in num if pd.api.types.is_numeric_dtype(metrics[c])]
    g = metrics.groupby(KEYS, sort=False)
    out = g[num].agg(["mean", "min", "max"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out.insert(0, "shots", g["shot"].nunique())
    return out.reset_index()


def across_records(across: pd.DataFrame) -> list[dict]:
    """Smoothed rows of ``test_summary`` as "mean [min, max]" strings (summary.json, console)."""
    rows = []
    for _, r in across[across["trajectory"] == "smoothed"].iterrows():
        row = {"source": r["source"], "condition": r["condition"], "shots": int(r["shots"])}
        for m in SUMMARY_METRICS:
            if f"{m}_mean" in r:
                row[m] = f"{r[f'{m}_mean']:.3f} [{r[f'{m}_min']:.3f}, {r[f'{m}_max']:.3f}]"
        rows.append(row)
    return rows


def plot_speed(t, results: dict, truth: dict, px_per_m: float, path: Path) -> None:
    true_speed = truth["speed_world"][: len(t)] / px_per_m
    fig, axes = plt.subplots(
        len(ALL),
        1,
        figsize=(10, 2.3 * len(ALL)),
        sharex=True,
        sharey=True,
        facecolor=SURFACE,
        gridspec_kw={"hspace": 0.5},
    )
    for ax, c in zip(axes, ALL, strict=True):
        for st in truth["stops"]:
            ax.axvspan(*st["slow_s"], color=GRID, alpha=0.8, linewidth=0)
        r = results[c]
        ax.plot(t, true_speed, color=INK_2, linewidth=2, label="ground truth")
        ax.plot(
            t,
            r["speed_f"],
            color=CONDITION_COLOURS[c],
            linewidth=1,
            alpha=0.5,
            label="filtered (causal)",
        )
        ax.plot(t, r["speed_s"], color=CONDITION_COLOURS[c], linewidth=2, label="RTS-smoothed")
        ax.set_title(NAMES[c], loc="left", color=INK, fontsize=10)
        ax.set_ylim(0, max(1.0, np.nanmax(true_speed) * 1.25))
        style_axes(ax, "m/s")
        ax.legend(loc="upper right", frameon=False, fontsize=7, labelcolor=INK_2, ncol=3)
    axes[0].text(
        0.0,
        1.32,
        "Speed of the tracked car on the track plane (M-auto: CSRT box centre)"
        "; grey bands = ground-truth stops",
        transform=axes[0].transAxes,
        color=INK,
        fontsize=11,
    )
    axes[-1].set_xlabel("time (s)", color=INK_2, fontsize=9)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def plot_position_error(t, results: dict, truth: dict, px_per_m: float, path: Path) -> None:
    true_pos = truth["world"][: len(t)] / px_per_m
    fig, ax = plt.subplots(figsize=(10, 3.4), facecolor=SURFACE)
    for st in truth["stops"]:
        ax.axvspan(*st["slow_s"], color=GRID, alpha=0.8, linewidth=0)
    for c in CONDITIONS:
        e = position_error(results[c]["pos_s"], true_pos)
        ax.plot(t, e, color=CONDITION_COLOURS[c], linewidth=2, label=NAMES[c])
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK_2)
    style_axes(ax, "m")
    ax.set_xlabel("time (s)", color=INK_2, fontsize=9)
    ax.set_title(
        "Position error of the smoothed ground point on the track plane (M-auto); "
        "C0 is off the scale, see metrics",
        loc="left",
        color=INK,
        fontsize=10,
    )
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def plot_map(t, results: dict, truth: dict, bg: np.ndarray, px_per_m: float, path: Path) -> None:
    true_pos = truth["world"][: len(t)]
    lo, hi = true_pos.min(axis=0) - 250, true_pos.max(axis=0) + 250
    x0, y0 = np.maximum(lo, 0).astype(int)
    x1, y1 = np.minimum(hi, bg.shape[1::-1]).astype(int)
    crop = cv2.cvtColor(bg[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(7, 7 * (y1 - y0) / (x1 - x0)), facecolor=SURFACE)
    ax.imshow(crop, extent=(x0, x1, y1, y0), alpha=0.5)
    ax.plot(true_pos[:, 0], true_pos[:, 1], color=INK, linewidth=3, label="ground truth")
    for c in ALL:
        p = results[c]["pos_s"] * px_per_m
        ax.plot(p[:, 0], p[:, 1], color=CONDITION_COLOURS[c], linewidth=1.5, label=NAMES[c])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="upper right", fontsize=8, labelcolor=INK_2, framealpha=0.85)
    ax.set_title(
        "Smoothed trajectories on the track plane (M-auto)", loc="left", color=INK, fontsize=10
    )
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- main


def front_end(seq_dir: Path, out: Path, truth: dict, reg, cfg, args) -> dict:
    cache = out / "front_end.npz"
    if args.reuse and cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files} | {"fps": float(d["fps"])}
    video = seq_dir / "frames.mp4"
    info = probe(video)
    n = min(info.frame_count, args.max_frames or 10**9)
    t0 = time.perf_counter()
    fe = run_front_end(
        iter_frames(video, stop=n), truth, reg, cfg["tracking"], info.fps, n, desc=seq_dir.name
    )
    fe["runtime_s"] = time.perf_counter() - t0
    np.savez_compressed(cache, **fe)
    return fe


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    ap.add_argument("--reuse", action="store_true", help="reuse cached tracker/registration runs")
    ap.add_argument("--max-frames", type=int, default=None, help="stop early (quick test)")
    ap.add_argument("--dev", default=None, help="development shot for tuning (default: config)")
    ap.add_argument("--test", nargs="+", default=None, help="shots to report (default: config)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    runinfo.configure(cfg, config_path=args.config, args=args)
    sc, kcfg = cfg["stage_c"], cfg["tracking"]["kalman"]
    how = ground_point_setting(cfg)  # M-auto proxy (reference.ground_point)
    reg = cfg["registration"] | sc["registration"]
    px_per_m = sc["world_px_per_m"]
    root = resolve(cfg["paths"]["outputs"]) / "stage_c"

    dev_dir = resolve(args.dev or sc["dev"])
    tests = args.test or (sc["test"] if isinstance(sc["test"], list) else [sc["test"]])
    shots = [("dev", dev_dir)] + [("test", resolve(d)) for d in tests]
    fe, truth = {}, {}
    for _, seq_dir in shots:
        out = root / seq_dir.name
        out.mkdir(parents=True, exist_ok=True)
        truth[seq_dir] = load_truth(seq_dir)
        fe[seq_dir] = front_end(seq_dir, out, truth[seq_dir], reg, cfg, args)
        tracker_table(fe[seq_dir], truth[seq_dir]).round(4).to_csv(out / "tracker.csv", index=False)

    # tuning on the development shot only
    r_auto = tracker_jitter_r(fe[dev_dir], truth[dev_dir], how)
    r_by_source = {"auto": r_auto, "gt": kcfg["r_gt_px"] ** 2}
    chosen = tune(fe[dev_dir], truth[dev_dir], kcfg, r_by_source, px_per_m, how)
    (root / "tuning.json").write_text(
        json.dumps({"shot": dev_dir.name, "r_px2": r_by_source, "q": chosen}, indent=2)
    )

    # score every shot with the tuned parameters (the test shots are the ones to report)
    summary = {"tuned_on": dev_dir.name, "r_px2": r_by_source, "shots": []}
    bg, test_rows = None, []
    for role, seq_dir in shots:
        out = root / seq_dir.name
        f, tr = fe[seq_dir], truth[seq_dir]
        t, G0_inv = f["t"], np.linalg.inv(tr["G0"])
        valid = split_masks(f, kcfg)
        rows, results = [], {src: {} for src in SOURCES}
        for src in SOURCES:
            z_all = measurements(f, tr, src, valid, how)
            for c in ALL:
                q = chosen[f"{src}/{c}"]["q"]
                res = run_condition(
                    t,
                    z_all[c],
                    params(kcfg, q, r_by_source[src]),
                    G0_inv,
                    px_per_m,
                    breaks_for(valid, c),
                )
                results[src][c] = res
                trajectory_table(t, res).round(5).to_csv(
                    out / f"trajectory_{src}_{c}.csv", index=False
                )
                for row in score(res, tr, t, px_per_m):
                    rows.append(
                        {
                            "shot": seq_dir.name,
                            "role": role,
                            "source": f"M-{src}",
                            "condition": c,
                            "q": q,
                            **row,
                        }
                    )
        metrics = pd.DataFrame(rows)
        metrics.round(4).to_csv(out / "metrics.csv", index=False)
        if role == "test":
            test_rows.append(metrics)
        shot_summary = {
            "role": role,
            "shot": seq_dir.name,
            "frames": len(t),
            "tracker": tracker_summary(f, tr),
            "C3_coverage": round(float(np.isfinite(f["H_C3"][:, 0, 0]).mean()), 4),
            "split_on_invalid": valid is not None,
            "registration_invalid_fraction": invalid_fractions(f),  # None: old cached front end
            "smoothed": metrics[metrics["trajectory"] == "smoothed"]
            .set_index(["source", "condition"])[
                [
                    "coverage",
                    "pos_median_m",
                    "pos_rmse_m",
                    "speed_rmse_ms",
                    "mean_speed_in_stops_ms",
                    "mean_speed_moving_ms",
                    "gated_frames",
                    "segments",
                ]
            ]
            .round(3)
            .reset_index()
            .to_dict(orient="records"),
        }
        if role == "test":
            bg = load_background(cfg["synthetic"]["background"]) if bg is None else bg
            plot_speed(t, results["auto"], tr, px_per_m, out / "speed.png")
            plot_position_error(t, results["auto"], tr, px_per_m, out / "position_error.png")
            plot_map(t, results["auto"], tr, bg, px_per_m, out / "trajectory_map.png")
        (out / "summary.json").write_text(json.dumps(shot_summary, indent=2))
        summary["shots"].append(shot_summary)

    across = test_summary(pd.concat(test_rows, ignore_index=True))
    across.round(4).to_csv(root / "test_summary.csv", index=False)
    summary["test_summary"] = across_records(across)
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"\nR (tracker jitter, dev) = {r_auto:.2f} px^2;  q per condition: "
        + ", ".join(f"{k}={v['q']:g}" for k, v in chosen.items())
    )
    for test in summary["shots"][1:]:
        print(f"\nTest shot {test['shot']}: tracker {test['tracker']}")
        print(f"C3 coverage {test['C3_coverage']:.0%}")
        split = "split there" if test["split_on_invalid"] else "bridged (split_on_invalid off)"
        invalid = test["registration_invalid_fraction"]
        if invalid is not None:
            share = ", ".join(f"{c} {v:.1%}" for c, v in invalid.items())
            print(f"Registration invalid: {share} of frames; {split}")
        print(pd.DataFrame(test["smoothed"]).to_string(index=False))
    n = int(across["shots"].max())
    print(f"\nOver the {n} test shot(s), smoothed trajectories: mean [min, max]")
    print(pd.DataFrame(summary["test_summary"]).to_string(index=False))
    print(f"\nOutputs in {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
