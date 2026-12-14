"""Figures for the final report, drawn from the result tables in outputs/ (IEEE column width).

    .venv/bin/python report/make_report_figures.py

Reads only files that scripts/make_tables.py and run_real_shot.py wrote, plus frame 0 of shot01
(Pexels, no people in view) for the trajectory figure. Writes 600 dpi PNGs to
outputs/report/figures/ (git-ignored like every output). Kept outside scripts/ so the F-1 code
digest is unchanged.

Colours: C0-C3 take the same slots as in the slides (blue, orange, aqua, yellow), and every
condition also has its own line style or hatch, so the figures still read in grey print.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = OUT / "report" / "figures"

COLW = 3.45  # IEEE column width, inches
CONDS = ["C0", "C1", "C2", "C3"]
NAME = {"C0": "C0 none", "C1": "C1 frame-to-frame", "C2": "C2 keyframe chain", "C3": "C3 anchored"}
COLOR = {"C0": "#257de0", "C1": "#f47230", "C2": "#00a383", "C3": "#d99500"}
STYLE = {"C0": "-", "C1": "--", "C2": "-", "C3": ":"}
HATCH = {"C0": "", "C1": "////", "C2": "", "C3": "...."}
TEXT, TEXT2, GRID = "#191919", "#555555", "#e3e3e3"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.5,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.8,
        "axes.edgecolor": TEXT2,
        "axes.linewidth": 0.6,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)


def _save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def trajectory() -> None:
    """shot01: the target car's smoothed trajectory on frame 0, without (C0) and with (C2)."""
    cap = cv2.VideoCapture(str(ROOT / "data" / "raw" / "shot01_aerial.mp4"))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit("cannot read frame 0 of shot01")
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(COLW, 1.95))
    ax.imshow(img, alpha=0.85)
    for c, lw in (("C0", 1.1), ("C2", 1.3)):
        d = pd.read_csv(OUT / "real" / "shot01" / f"trajectory_{c}.csv")
        d = d[d.valid & d.x_s.notna()]
        ax.plot(
            d.x_s,
            d.y_s,
            STYLE[c],
            color="#1a1a1a" if c == "C0" else "#e0442b",
            lw=lw,
            label="C0, no compensation" if c == "C0" else "C2, keyframe chain",
        )
        if c == "C2":
            for t in range(0, int(d.t_s.max()) + 1, 2):
                r = d.iloc[(d.t_s - t).abs().argmin()]
                ax.plot(r.x_s, r.y_s, "o", ms=2.6, mfc="white", mec="#1a1a1a", mew=0.6)
                ax.annotate(
                    f"{t} s",
                    (r.x_s, r.y_s),
                    xytext=(3, 3),
                    textcoords="offset points",
                    fontsize=6,
                    color="#1a1a1a",
                    bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.8},
                )
            last = d.iloc[-1]
            ax.plot(last.x_s, last.y_s, "x", ms=5, mew=1.4, color="#c0392b")
    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0] * 0.80, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(
        loc="upper right",
        fontsize=6.5,
        frameon=True,
        framealpha=0.9,
        edgecolor="none",
        handlelength=1.6,
        borderpad=0.3,
    )
    _save(fig, "fig_trajectory")


def drift_synthetic() -> None:
    """RQ1 on synthetic shots: corner error against the exact homography over time."""
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 1.55), sharey=True)
    for ax, shot, title in zip(
        axes,
        ("steady_follow", "follow_car_rough"),
        ("(a) steady follow", "(b) rough follow (jitter, blur)"),
        strict=True,
    ):
        e = pd.read_csv(OUT / "synthetic" / shot / "errors.csv")
        for c in ("C1", "C2", "C3"):
            y = e[f"e_{c}"].where(e[f"e_{c}"] > 0)
            ax.plot(e.t_s, y, STYLE[c], color=COLOR[c], lw=1.0, label=NAME[c])
        ax.set_yscale("log")
        ax.set_ylim(0.01, 100)
        ax.set_xlim(0, 30)
        ax.set_xlabel("time (s)")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("corner error (px)")
    axes[1].legend(loc="lower right", handlelength=2.0, borderaxespad=0.1)
    fig.tight_layout(w_pad=0.6)
    _save(fig, "fig_drift_synthetic")


def drift_real() -> None:
    """RQ1 on the real test shots: landmark transfer error per keyframe over time."""
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 1.6), sharey=True)
    for ax, shot, title in zip(
        axes,
        ("track_parking", "karting"),
        ("(a) track_parking (full-size)", "(b) karting (kart)"),
        strict=True,
    ):
        k = pd.read_csv(OUT / "rq1_real" / shot / "per_keyframe.csv")
        k = k[k.scored]
        for c in CONDS:
            y = k[f"e_{c}"]
            ax.plot(k.t_s, y, STYLE[c], marker="o", ms=1.8, color=COLOR[c], lw=0.9, label=c)
        ax.plot(k.t_s, k.floor_px, color="#888888", lw=0.7, ls=(0, (1, 1.5)), label="floor $G$")
        ax.set_yscale("log")
        ax.set_xlabel("time (s)")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("landmark error (px)")
    for ax in axes:
        ax.set_ylim(0.1, 3000)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(
        h,
        lab,
        loc="upper center",
        ncol=5,
        handlelength=1.8,
        columnspacing=0.9,
        bbox_to_anchor=(0.53, 1.0),
    )
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.9))
    _save(fig, "fig_drift_real")


def position_real() -> None:
    """RQ2 on real shots: median position error of the target car, in car sizes."""
    df = pd.read_csv(OUT / "rq2_real" / "shots.csv")
    df = df[(df.source == "M-auto") & (df.trajectory == "smoothed")]
    entries = ["shot01", "hua3", "hua2", "track_parking", "karting"]
    label = {
        "shot01": "shot01\ndev",
        "hua3": "hua3\ndev",
        "hua2": "hua2\ntest*",
        "track_parking": "track_parking\ntest",
        "karting": "karting\ntest (kart)",
    }
    fig, ax = plt.subplots(figsize=(COLW, 1.7))
    w = 0.2
    for j, c in enumerate(CONDS):
        vals = []
        for e in entries:
            r = df[(df.entry == e) & (df.condition == c)]
            vals.append(float(r.pos_median_car_sizes.iloc[0]) if len(r) else np.nan)
        x = np.arange(len(entries)) + (j - 1.5) * w
        ax.bar(x, vals, w, color=COLOR[c], hatch=HATCH[c], edgecolor="white", lw=0.3, label=NAME[c])
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(entries)), [label[e] for e in entries])
    ax.set_ylabel("median position error\n(car sizes)")
    ax.legend(
        ncol=4,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        handlelength=1.4,
        columnspacing=0.8,
        borderaxespad=0.1,
    )
    ax.grid(axis="x", visible=False)
    _save(fig, "fig_position_real")


def auc_signals() -> None:
    """RQ4: how well each internal signal ranks registration failures (AUC), synthetic vs real."""
    real = pd.read_csv(OUT / "rq4_real" / "auc.csv")
    r = real[
        (real.label == "reg") & (real.stratum == "full_size") & (real.role == "test")
    ].set_index("signal")
    # NIS is left out: on the real test keyframes it is defined where only 1 failure falls.
    signals = [
        "c2_residual",
        "c2_correction",
        "c2_outliers",
        "c1_residual",
        "c1_outliers",
        "c2_flagged",
        "csrt_failed",
    ]
    shown = {
        "c2_residual": "C2 residual",
        "c2_correction": "C2 keyframe correction",
        "c2_outliers": "C2 outlier count",
        "c1_residual": "C1 residual",
        "c1_outliers": "C1 outlier count",
        "c2_flagged": "C2 quality flag",
        "csrt_failed": "CSRT failure flag",
    }
    fig, ax = plt.subplots(figsize=(COLW, 1.75))
    y = np.arange(len(signals))[::-1]
    ax.axvline(0.5, color="#999999", lw=0.6, ls="--")
    ax.scatter(
        r.loc[signals, "auc_synthetic"],
        y,
        s=14,
        marker="o",
        color="#257de0",
        label="synthetic sweep",
        zorder=3,
    )
    ax.scatter(
        r.loc[signals, "auc_real"],
        y,
        s=16,
        marker="D",
        color="#e0442b",
        label=f"real full-size test ({int(r.failures.iloc[0])} failures)",
        zorder=3,
    )
    ax.set_yticks(y, [shown[s] for s in signals])
    ax.set_xlim(0, 1)
    ax.set_xlabel("AUC for registration failure (keyframes)")
    ax.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.2, borderaxespad=0.1
    )
    ax.grid(axis="y", visible=False)
    _save(fig, "fig_auc")


def stop_example(shot: str = "test_camera_s0") -> None:
    """RQ3: speed seen by the stop rule on one synthetic test shot, C0 vs C2, with the true stop
    and a brief-stop decoy (slow intervals) and the candidates of outputs/rq3/candidates.csv.
    Recomputes the Stage C trajectories from the cached front end with the tuned Kalman
    parameters, as rq3 does."""
    sys.path.insert(0, str(ROOT / "src"))
    from aerialrace.config import load_config
    from aerialrace.pipeline.stage_c import (
        breaks_for,
        measurements,
        params,
        run_condition,
        split_masks,
        trajectory_table,
    )
    from aerialrace.pipeline.stage_d import speed_series
    from aerialrace.reference.ground_point import setting as ground_point_setting

    cfg = load_config(None)
    d = OUT / "rq3" / "shots" / shot
    with np.load(d / "front_end.npz") as z:
        fe = {k: z[k] for k in z.files}
    fe["fps"] = float(fe["fps"])
    with np.load(d / "truth.npz") as z:
        truth = {k: z[k] for k in z.files}
    truth["stops"] = json.loads(str(truth.pop("stops_json")))
    truth.setdefault("rival_box", None)
    tuned = json.loads((OUT / "rq3" / "tuning.json").read_text())["kalman"]
    kcfg, px_per_m = cfg["tracking"]["kalman"], cfg["stage_c"]["world_px_per_m"]
    valid = split_masks(fe, kcfg)
    z_all = measurements(fe, truth, "auto", valid, ground_point_setting(cfg))
    t = fe["t"]
    speeds = {}
    for c in ("C0", "C2"):
        kp = params(kcfg, tuned["q"][f"auto/{c}"]["q"], tuned["r_px2"]["auto"])
        res = run_condition(t, z_all[c], kp, np.linalg.inv(truth["G0"]), px_per_m,
                            breaks_for(valid, c))  # fmt: skip
        tt, v, ok = speed_series(trajectory_table(t, res), "s")
        v = np.where(ok, v, np.nan)
        speeds[c] = (tt, v / np.nanmedian(v))
    vt = truth["speed_world"] / np.nanmedian(truth["speed_world"])

    cand = pd.read_csv(OUT / "rq3" / "candidates.csv")
    cand = cand[(cand["shot"] == shot) & (cand["rule"] == "proposal")
                & (cand["source"] == "M-auto") & (cand["trajectory"] == "smoothed")]  # fmt: skip

    fig, (ax, rug) = plt.subplots(
        2,
        1,
        figsize=(COLW, 2.0),
        sharex=True,
        gridspec_kw={"height_ratios": [4, 1], "hspace": 0.12},
    )
    dwell = cfg["rq3"]["definition_dwell_s"]
    for st in truth["stops"]:  # slow interval, as scored; shorter than T_d = a brief-stop decoy
        lo, hi = st["slow_s"]
        stop = hi - lo >= dwell
        for a in (ax, rug):
            a.axvspan(lo, hi, color="#c8c8c8", lw=0, zorder=0)
        ax.text((lo + hi) / 2, 2.17, "true stop" if stop else "brief-stop decoy",
                ha="center", va="top", fontsize=6.5, color=TEXT2, zorder=6,
                bbox={"fc": "white", "ec": "none", "pad": 0.6})  # fmt: skip
    ax.plot(*speeds["C0"], color=COLOR["C0"], lw=0.45, alpha=0.75, label=NAME["C0"], zorder=2)
    ax.plot(*speeds["C2"], color=COLOR["C2"], lw=1.1, label=NAME["C2"], zorder=4)
    ax.plot(t, vt, color=TEXT, lw=0.8, ls=(0, (1, 1.2)), label="true speed", zorder=5)
    ax.set_ylim(0, 2.2)
    ax.set_ylabel("speed / median")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handlelength=1.8,
              columnspacing=0.9, borderaxespad=0.1)  # fmt: skip
    for row, c in enumerate(("C2", "C0")):
        hits = cand[cand["condition"] == c]
        for _, r in hits.iterrows():
            rug.plot([r["start_s"], r["end_s"]], [row, row], color=COLOR[c], lw=3.2,
                     solid_capstyle="butt")  # fmt: skip
        if hits.empty:
            rug.text(0.4, row, "no candidate", va="center", fontsize=6.5, color=TEXT2)
    rug.set_yticks([0, 1], ["C2", "C0"])
    rug.set_ylim(-0.7, 1.7)
    rug.grid(axis="y", visible=False)
    rug.set_xlim(0, t[-1])
    rug.set_xlabel("time (s)")
    _save(fig, "fig_stop_example")


def main() -> int:
    for f in (trajectory, drift_synthetic, drift_real, position_real, auc_signals, stop_example):
        f()
    meta = {
        "source_tables": [
            "outputs/synthetic/*/errors.csv",
            "outputs/rq1_real/*/per_keyframe.csv",
            "outputs/rq2_real/shots.csv",
            "outputs/rq4_real/auc.csv",
            "outputs/real/shot01/trajectory_C0.csv",
            "outputs/real/shot01/trajectory_C2.csv",
            "outputs/rq3/shots/test_camera_s0/{front_end,truth}.npz",
            "outputs/rq3/tuning.json",
            "outputs/rq3/candidates.csv",
        ]
    }
    (FIG / "sources.json").write_text(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
