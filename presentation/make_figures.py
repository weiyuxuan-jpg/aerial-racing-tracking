"""Summary charts for the presentation, drawn from the result tables in outputs/.

    .venv/bin/python presentation/make_figures.py

Reads only the tables that scripts/make_tables.py makes (run that first), writes PNGs to
outputs/presentation/ (git-ignored like every output). Numbers only, no footage frames, so the
charts need no face blurring. Kept outside scripts/ on purpose: the F-1 code digest covers
src/, scripts/ and configs/, and a slide helper must not mark every result table as stale.

Colours: the four compensation conditions C0-C3 always take the same categorical slots (blue,
orange, aqua, yellow), in that order, in every chart.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = OUT / "presentation"

CONDS = ["C0", "C1", "C2", "C3"]
COND_NAME = {
    "C0": "C0 no compensation",
    "C1": "C1 frame-to-frame",
    "C2": "C2 keyframe chain",
    "C3": "C3 anchored to reference",
}
COLOR = {"C0": "#257de0", "C1": "#f47230", "C2": "#00b894", "C3": "#f2a600"}
SERIES3 = ["#257de0", "#f47230", "#00b894"]  # first three slots: safe for all-pairs forms
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.edgecolor": TEXT2,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def _save(fig, name: str, note: str) -> None:
    if note:
        fig.text(0.0, -0.02, note, ha="left", va="top", fontsize=9.5, color=TEXT2, wrap=True)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", facecolor="white")
    plt.close(fig)
    print(f"wrote {FIG / name}.png")


def _grouped(ax, groups, values, conds=CONDS, log=True):
    """Grouped bars: one group per x label, one bar per condition (2 px white gap between)."""
    n = len(conds)
    width = 0.8 / n
    x = np.arange(len(groups))
    for i, c in enumerate(conds):
        v = np.array([values.get((g, c), np.nan) for g in groups], dtype=float)
        pos = x - 0.4 + width * (i + 0.5)
        ok = np.isfinite(v)
        ax.bar(pos[ok], v[ok], width, color=COLOR[c], label=COND_NAME[c],
               edgecolor="white", linewidth=1.0)  # fmt: skip
    if log:
        ax.set_yscale("log")
    ax.set_xticks(x, groups)
    ax.grid(axis="x", visible=False)
    return x, width


def rq1_synthetic() -> None:
    d = json.loads((OUT / "synthetic" / "summary.json").read_text())
    shots = [s for s in d if "corner_error_px" in d[s]]
    vals = {(s, c): max(d[s]["corner_error_px"][c]["final"], 1e-3) for s in shots for c in CONDS}
    fig, ax = plt.subplots(figsize=(12, 5.2))
    _grouped(ax, shots, vals)
    ax.set_ylabel("final corner error (px, log scale)")
    ax.set_title("RQ1 synthetic: C1 drifts, C2 and C3 stay sub-pixel")
    ax.tick_params(axis="x", labelrotation=15)
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.0))
    ax.set_title(ax.get_title(loc="left"), pad=34)
    for i, s in enumerate(shots):
        v = d[s]["corner_error_px"]["C1"]["final"]
        ax.annotate(f"{v:.1f}", (i - 0.1, v), ha="center", va="bottom", fontsize=9, color=TEXT)
    _save(fig, "rq1_synthetic_drift",
          "Exact ground-truth homographies, 30 s 1080p shots. Corner error at the last frame. "
          "No C3 bar: the last frame is not in an anchored segment. "
          "outputs/synthetic/summary.json")  # fmt: skip


def rq1_real() -> None:
    df = pd.read_csv(OUT / "rq1_real" / "shots.csv")
    order = df.drop_duplicates("shot").sort_values(["stratum", "role", "shot"])
    labels, names = [], []
    for _, r in order.iterrows():
        tag = f"{r['shot']}\n{r['role']}" + (" (kart)" if r["stratum"] == "kart" else "")
        if r["shot"] == "hua2":
            tag += "\nsame venue"
        labels.append(tag)
        names.append(r["shot"])
    vals = {}
    for _, r in df.iterrows():
        vals[(labels[names.index(r["shot"])], r["condition"])] = r["median_px"]
    fig, ax = plt.subplots(figsize=(12, 5.4))
    _grouped(ax, labels, vals)
    ax.set_ylabel("median landmark transfer error (px of R, log)")
    ax.set_title("RQ1 real: landmark error against the reference frame, per shot")
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.0))
    ax.set_title(ax.get_title(loc="left"), pad=34)
    floor = df.drop_duplicates("shot").set_index("shot")["floor_px_median"]
    for i, s in enumerate(names):
        ax.plot([i - 0.42, i + 0.42], [floor[s]] * 2, color=TEXT, lw=1.2, ls=(0, (3, 2)))
    _save(fig, "rq1_real_landmarks",
          "Reviewed landmarks; G fitted on estimation landmarks, scored on evaluation landmarks. "
          "Dashed line: error floor of the annotation fit. C3 only on anchored keyframes (no bar = "
          "none anchored). "
          "hua2 is a test shot at the dev venue (IMS). outputs/rq1_real/shots.csv")  # fmt: skip


def rq2_synthetic() -> None:
    df = pd.read_csv(OUT / "stage_c" / "test_summary.csv")
    df = df[(df["source"] == "M-auto") & (df["trajectory"] == "smoothed")].set_index("condition")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(CONDS))
    for i, c in enumerate(CONDS):
        m, lo, hi = (df.loc[c, k] for k in ("pos_median_m_mean", "pos_median_m_min",
                                              "pos_median_m_max"))  # fmt: skip
        ax.bar(i, m, 0.6, color=COLOR[c], edgecolor="white")
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], color=TEXT, capsize=4, lw=1.2)
        ax.text(i, hi * 1.15, f"{m:.2f} m", ha="center", va="bottom", fontsize=11, color=TEXT)
    ax.set_yscale("log")
    ax.set_ylim(top=df["pos_median_m_max"].max() * 4)
    ax.set_xticks(x, [COND_NAME[c].replace(" ", "\n", 1) for c in CONDS])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("median position error (m, log)")
    ax.set_title("RQ2 synthetic: position error of the tracked car")
    _save(
        fig,
        "rq2_synthetic_position",
        "5 test realisations of the follow-car shot, smoothed trajectory, automatic tracker. "
        "Bar = mean of the 5 medians, whisker = min-max. outputs/stage_c/test_summary.csv",
    )


def rq2_real() -> None:
    p = OUT / "rq2_real" / "shots.csv"
    df = pd.read_csv(p)
    df = df[(df["source"] == "M-auto") & (df["trajectory"] == "smoothed")]
    if df.empty:
        print("rq2_real: no scored entries")
        return
    order = df.drop_duplicates("entry").sort_values(["stratum", "role", "entry"])
    labels = [f"{r['entry']}\n{r['role']}" + (" (kart)" if r["stratum"] == "kart" else "")
              + ("\nsame venue" if r["entry"] == "hua2" else "")
              for _, r in order.iterrows()]  # fmt: skip
    names = list(order["entry"])
    vals = {(labels[names.index(r["entry"])], r["condition"]): r["pos_median_car_sizes"]
            for _, r in df.iterrows()}  # fmt: skip
    fig, ax = plt.subplots(figsize=(10, 5.2))
    _grouped(ax, labels, vals)
    ax.set_ylabel("median position error (car sizes = √ of box area, log)")
    ax.set_title("RQ2 real: target-car position error against tyre points")
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=10)
    ax.set_title(ax.get_title(loc="left"), pad=30)
    _save(
        fig,
        "rq2_real_position",
        "Tyre-contact centroid on reviewed keyframes vs the smoothed trajectory, in the "
        "reference frame. outputs/rq2_real/shots.csv",
    )


def rq3_synthetic() -> None:
    df = pd.read_csv(OUT / "rq3" / "pooled.csv")
    df = df[(df["rule"] == "proposal") & (df["source"] == "M-auto")
            & (df["trajectory"] == "smoothed")].set_index("condition")  # fmt: skip
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(CONDS))
    for j, (col, name, color) in enumerate(
        [("recall", "recall", SERIES3[0]), ("precision", "precision", SERIES3[1])]
    ):
        ax.bar([], [], color=color, label=name)
        for i, c in enumerate(CONDS):
            v = df.loc[c, col]
            pos = i - 0.2 + 0.4 * j
            if not np.isfinite(v):
                ax.text(pos, 0.02, "no\ncandidates", ha="center", fontsize=8, color=TEXT2)
                continue
            lo, hi = (float(t) for t in df.loc[c, f"{col}_ci"].strip("()").split(","))
            ax.bar(pos, v, 0.38, color=color, edgecolor="white")
            ax.errorbar(pos, v, yerr=[[max(v - lo, 0)], [max(hi - v, 0)]], color=TEXT,
                        capsize=3, lw=1)  # fmt: skip
    for i, c in enumerate(CONDS):
        ax.text(i, 1.12, f"{int(df.loc[c, 'stops'])} stops", ha="center", fontsize=10,
                color=TEXT2)  # fmt: skip
    ax.set_ylim(0, 1.2)
    ax.set_xticks(x, [COND_NAME[c].replace(" ", "\n", 1) for c in CONDS])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("one-to-one recall / precision")
    ax.set_title("RQ3 synthetic: stop candidates on 40 test shots")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _save(
        fig,
        "rq3_synthetic_stops",
        "Proposal stop rule, automatic tracker, smoothed trajectory; whiskers = 95 % Wilson "
        "intervals. C0 finds no stop because the camera stops with the car. C3 scores only "
        "the stops inside anchored segments. outputs/rq3/pooled.csv",
    )


def _failing() -> str:
    """Which full-size entries the real registration failures come from (for the footnote)."""
    k = pd.read_csv(OUT / "rq4_real" / "keyframes.csv")
    k = k[(k["stratum"] == "full_size") & (k["reg"] == 1)]
    return ", ".join(f"{e} {n}" for e, n in k["entry"].value_counts().items()) or "none"


def rq4_auc() -> None:
    real = pd.read_csv(OUT / "rq4_real" / "auc.csv")
    real = real[(real["label"] == "reg") & (real["stratum"] == "full_size")]
    sig = ["c1_residual", "c2_residual", "c2_correction", "c1_outliers", "c2_outliers",
           "csrt_failed"]  # fmt: skip
    fig, ax = plt.subplots(figsize=(9, 4.8))
    y = np.arange(len(sig))
    series = [("synthetic", None)] + [(f"real {r}", r) for r in ("dev", "test")]
    for k, (name, role) in enumerate(series):
        if role is None:
            sub = real.drop_duplicates("signal").set_index("signal")["auc_synthetic"]
        else:
            sub = real[real["role"] == role].set_index("signal")["auc_real"]
        v = np.array([sub.get(s, np.nan) for s in sig], dtype=float)
        n = real[real["role"] == role]["failures"].max() if role else None
        lab = name + (f" ({int(n)} failures)" if role and np.isfinite(n) else "")
        ax.scatter(v, y + (k - 1) * 0.22, s=70, color=SERIES3[k], label=lab, zorder=3,
                   edgecolor="white", linewidth=1.5)  # fmt: skip
    ax.axvline(0.5, color=TEXT2, lw=1, ls=(0, (3, 2)))
    ax.text(0.51, -0.55, "chance", color=TEXT2, fontsize=9, ha="left", va="center")
    ax.set_yticks(y, sig)
    ax.set_ylim(-0.8, len(sig) - 0.4)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("AUC for registration failure (keyframes)")
    ax.set_title("RQ4: do internal signals predict registration failure?")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _save(
        fig,
        "rq4_signal_auc",
        "Full-size stratum. A real failure = keyframe whose C2 landmark error exceeds 0.1 car "
        f"lengths (configs/default.yaml failures). Failing keyframes come from: {_failing()}. "
        "outputs/rq4_real/auc.csv",
    )


def failures() -> None:
    p = OUT / "failures" / "failures.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df["group"] = df["stratum"] + " " + df["role"].fillna("supplementary")
    stages = list(df["stage"].value_counts().index)[:4]
    tab = df.groupby(["group", "stage"]).size().unstack(fill_value=0).reindex(columns=stages)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    left = np.zeros(len(tab))
    for i, st in enumerate(stages):
        v = tab[st].to_numpy()
        ax.barh(tab.index, v, left=left, color=list(COLOR.values())[i], label=st,
                edgecolor="white", linewidth=2)  # fmt: skip
        for yy, (lv, vv) in enumerate(zip(left, v, strict=True)):
            if vv:
                ax.text(lv + vv / 2, yy, str(vv), ha="center", va="center", fontsize=10,
                        color=TEXT)  # fmt: skip
        left += v
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("failed keyframes / stop cases")
    ax.set_title("E-2: where the pipeline fails on real footage")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), title="first failing stage")
    _save(fig, "failure_taxonomy", "Attribution: registration, then ground point / tracking. "
          "outputs/failures/failures.csv")  # fmt: skip


def main() -> int:
    for f in (rq1_synthetic, rq1_real, rq2_synthetic, rq2_real, rq3_synthetic, rq4_auc, failures):
        try:
            f()
        except (FileNotFoundError, KeyError) as e:
            print(f"{f.__name__}: skipped ({e})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
