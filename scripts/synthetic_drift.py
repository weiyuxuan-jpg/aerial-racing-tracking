"""RQ1 on synthetic data: C1 / C2 / C3 drift against exact ground-truth homographies.

For each scenario in ``synthetic.scenarios`` the shot is rendered in memory (a planar track image
warped along the programmed camera path, plus jitter, motion blur and noise), registered with the
same C1/C2/C3 code as the pilot clip, and every frame is scored by the corner error between the
estimated and the true H_{0<-t} (proposal 7.2, RQ1 synthetic).

It also checks the SIFT transfer-error score used on real footage (scripts/compare_registration.py)
against the true error at the same points, to show how far that proxy can be trusted.

Outputs (outputs/synthetic/):
  <scenario>/errors.csv       per frame: true pose, corner error of C0-C3, frame-to-frame step error
  <scenario>/proxy_check.csv  SIFT proxy vs. true error at the same matches
  drift_curves.png            corner error vs. time, one panel per scenario
  camera_paths.png            frame footprints over the background, per scenario
  summary.json
  To write the sequences and their ground truth to disk, use scripts/make_synthetic.py.

Usage:  python scripts/synthetic_drift.py [--scenario NAME ...] [--max-frames N]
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
from matplotlib.colors import LinearSegmentedColormap

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.evaluation.registration import drift_rate, median_transfer_error, transfer_errors
from aerialrace.registration.chains import CONDITIONS, ChainedRegistrar
from aerialrace.registration.homography import apply, corner_error
from aerialrace.registration.matching import SiftReferenceRegistrar
from aerialrace.synthetic.camera import POSE_FIELDS
from aerialrace.synthetic.difficulty import resolve_scenario
from aerialrace.synthetic.generator import SyntheticSequence, load_background
from aerialrace.viz import CONDITION_COLOURS, GRID, INK, INK_2, MUTED, SURFACE, style_axes

NAMES = {
    "C1": "C1 frame-to-frame chain",
    "C2": "C2 keyframe chain",
    "C3": "C3 anchored to frame 0",
}
# Sequential blue ramp (dataviz reference, steps 250 -> 700) for time along the camera path
TIME_RAMP = LinearSegmentedColormap.from_list(
    "time", ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
)


def _norm(H: np.ndarray) -> np.ndarray:
    return H / H[2, 2]


def frame_overlap(H_0_t: np.ndarray, size: tuple[int, int]) -> float:
    """Fraction of frame 0 covered by frame t (exact, from the true H_{0<-t})."""
    w, h = size
    rect = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    quad = apply(H_0_t, rect.astype(np.float64)).astype(np.float32)
    area, _ = cv2.intersectConvexConvex(quad, rect)
    return float(area) / (w * h)


# ---------------------------------------------------------------- one scenario


def run_scenario(name: str, sc: dict, bg: np.ndarray, cfg: dict, args) -> dict:
    syn = cfg["synthetic"]
    reg = cfg["registration"] | syn["registration"]
    seq = SyntheticSequence(
        bg,
        sc,
        syn["frame_size"],
        syn["fps"],
        centre_line=syn.get("track_centre_line"),
        stop_alpha=cfg["stop_rule"]["alpha"],
    )
    n = min(seq.n_frames, args.max_frames or seq.n_frames)
    size = seq.frame_size
    out = resolve(cfg["paths"]["outputs"]) / "synthetic" / name
    out.mkdir(parents=True, exist_ok=True)

    chain = ChainedRegistrar(reg, seq.fps)
    eval_every = max(1, round(syn["eval_interval_s"] * seq.fps))
    G0 = seq.homography(0)
    rows, proxy_rows, footprints = [], [], []
    sift = None
    prev_G = None
    t_start = time.perf_counter()
    for i in range(n):
        f = seq.render(i)
        if i == 0:
            step = chain.start(f.image)
            sift = SiftReferenceRegistrar(f.image, reg["work_scale"])
        else:
            step = chain.step(f.image)
        H_true = _norm(G0 @ np.linalg.inv(f.G))

        pose = seq.path.pose(f.t)
        rec = {"frame": i, "t_s": round(f.t, 4)}
        rec |= {k: round(float(v), 6) for k, v in zip(POSE_FIELDS, pose, strict=True)}
        rec |= {"inside": f.inside, "is_keyframe": step.is_keyframe, "anchored": step.anchored}
        rec["e_C0"] = corner_error(np.eye(3), H_true, size)
        for c in CONDITIONS:
            H = step.H[c]
            rec[f"e_{c}"] = np.nan if H is None else corner_error(H, H_true, size)
        if step.pair is not None:
            true_step = _norm(prev_G @ np.linalg.inv(f.G))  # H_{t-1<-t}
            rec["step_err_px"] = corner_error(step.pair.H, true_step, size)
            rec["f2f_inlier_ratio"] = step.pair.inlier_ratio
            rec["key_inlier_ratio"] = step.to_key.inlier_ratio
        if step.anchor is not None:
            rec |= {
                "anchor_inlier_ratio": step.anchor.inlier_ratio,
                "anchor_overlap": step.anchor.overlap,
                "anchor_flags": "|".join(step.anchor.flags),
            }
        rows.append(rec)
        if i % eval_every == 0:
            footprints.append((f.t, np.linalg.inv(f.G)))

        overlap = frame_overlap(H_true, size)
        rec["overlap_with_frame0"] = overlap
        # the proxy can only be computed where frame t still shows part of frame 0
        if i > 0 and i % eval_every == 0 and overlap >= reg["direct"]["min_overlap"]:
            fit, src, dst = sift.register(f.image, threshold=cfg["rq1"]["sift_match_threshold_px"])
            if fit.H is not None:
                s_i, d_i = src[fit.inliers], dst[fit.inliers]
                true_dst = apply(H_true, s_i)
                prec = {
                    "frame": i,
                    "t_s": round(f.t, 4),
                    "points": len(s_i),
                    "overlap": round(overlap, 4),
                    "sift_noise_px": float(np.median(np.linalg.norm(d_i - true_dst, axis=1))),
                }
                for c in CONDITIONS:
                    H = step.H[c]
                    prec[f"proxy_{c}"] = median_transfer_error(H, s_i, d_i)
                    prec[f"true_{c}"] = (
                        np.nan if H is None else float(np.median(transfer_errors(H, s_i, true_dst)))
                    )
                proxy_rows.append(prec)
        prev_G = f.G
    elapsed = time.perf_counter() - t_start

    df, px = pd.DataFrame(rows), pd.DataFrame(proxy_rows)
    df.round(4).to_csv(out / "errors.csv", index=False)
    px.round(4).to_csv(out / "proxy_check.csv", index=False)

    t = df["t_s"].to_numpy()
    later = df[df["frame"] > 0]
    anchors = df[df["anchor_inlier_ratio"].notna()] if "anchor_inlier_ratio" in df else df.iloc[:0]
    summary = {
        "frames": n,
        "duration_s": round(n / seq.fps, 2),
        "frame_size": list(size),
        "footprint_inside_background": round(float(df["inside"].mean()), 4),
        "camera_motion": {
            "path_length_px": round(float(np.hypot(*np.diff(df[["cx", "cy"]], axis=0).T).sum()), 1),
            "zoom_range": [
                round(float(np.exp(df["log_zoom"]).min()), 4),
                round(float(np.exp(df["log_zoom"]).max()), 4),
            ],
            "rotation_deg_range": [
                round(float(df["rot_deg"].min()), 3),
                round(float(df["rot_deg"].max()), 3),
            ],
        },
        "corner_error_px": {
            c: {
                "final": round(float(df[f"e_{c}"].iloc[-1]), 3),
                "max": round(float(df[f"e_{c}"].max()), 3),
                "mean": round(float(df[f"e_{c}"].mean()), 3),
                "drift_rate_px_per_s": round(drift_rate(t, df[f"e_{c}"].to_numpy()), 4),
            }
            for c in ("C0", *CONDITIONS)
        },
        "step_error_px": {
            "median": round(float(later["step_err_px"].median()), 4),
            "p95": round(float(later["step_err_px"].quantile(0.95)), 4),
        },
        "keyframes": int(df["is_keyframe"].sum()),
        "anchor_failures": int((anchors["anchor_flags"].fillna("") != "").sum())
        if len(anchors)
        else 0,
        "C3_coverage": round(float(df["anchored"].mean()), 4),
        "proxy_check": {
            "evaluations": len(px),
            "sift_noise_px_median": round(float(px["sift_noise_px"].median()), 3)
            if len(px)
            else None,
            **{
                f"{c}_median_abs_diff_px": round(
                    float((px[f"proxy_{c}"] - px[f"true_{c}"]).abs().median()), 3
                )
                for c in CONDITIONS
                if len(px)
            },
        },
        "runtime_s": round(elapsed, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return {"df": df, "proxy": px, "summary": summary, "footprints": footprints, "seq": seq}


# ---------------------------------------------------------------- plots


def _end_labels(ax, items: list[tuple[float, float, str]], min_gap_frac: float = 0.08) -> None:
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    placed: list[float] = []
    for x, y, text in sorted(items, key=lambda it: it[1]):
        y_lab = max(y, placed[-1] + gap) if placed else y
        placed.append(y_lab)
        ax.annotate(
            text,
            (x, y),
            xytext=(x * 1.015 + 0.3, y_lab),
            color=INK_2,
            fontsize=8,
            va="center",
            arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.6),
        )


def plot_drift(results: dict, path: Path) -> None:
    names = list(results)
    fig, axes = plt.subplots(
        len(names),
        1,
        figsize=(10, 3.1 * len(names)),
        sharex=True,
        facecolor=SURFACE,
        gridspec_kw={"hspace": 0.45},
    )
    axes = np.atleast_1d(axes)
    t_end = max(r["df"]["t_s"].max() for r in results.values())
    for k, (ax, name) in enumerate(zip(axes, names, strict=True)):
        df = results[name]["df"]
        for c in CONDITIONS:
            ax.plot(
                df["t_s"], df[f"e_{c}"], color=CONDITION_COLOURS[c], linewidth=2, label=NAMES[c]
            )
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, t_end * 1.13)
        anchored = df["anchored"].to_numpy()
        t = df["t_s"].to_numpy()
        starts = np.flatnonzero(~anchored & np.r_[True, anchored[:-1]])
        ends = np.flatnonzero(~anchored & np.r_[anchored[1:], True])
        for i0, i1 in zip(starts, ends, strict=True):
            ax.axvspan(t[i0], t[i1], color=GRID, alpha=0.7, linewidth=0)
            ax.text(
                (t[i0] + t[i1]) / 2,
                ax.get_ylim()[1] * 0.85,
                "C3 unanchored\n(no overlap)",
                color=INK_2,
                fontsize=7,
                ha="center",
                va="top",
            )
        last = df.iloc[-1]
        _end_labels(
            ax,
            [
                (last["t_s"], last[f"e_{c}"], f"{c} {last[f'e_{c}']:.2f} px")
                for c in CONDITIONS
                if np.isfinite(last[f"e_{c}"])
            ],
        )
        s = results[name]["summary"]
        ax.set_title(
            f"{name}: corner error of H_0<-t vs. ground truth"
            f"   (camera path {s['camera_motion']['path_length_px']:.0f} px)",
            loc="left",
            color=INK,
            fontsize=10,
        )
        style_axes(ax, "px (1080p frame)")
        if k == 0:
            ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK_2)
    axes[-1].set_xlabel("time (s)", color=INK_2, fontsize=9)
    fig.suptitle(
        "Synthetic RQ1: registration drift against exact homographies",
        x=0.125,
        ha="left",
        color=INK,
        fontsize=12,
    )
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def plot_paths(results: dict, bg: np.ndarray, path: Path) -> None:
    names = list(results)
    h, w = bg.shape[:2]
    thumb = cv2.cvtColor(
        cv2.resize(bg, (w // 4, h // 4), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
    )
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 2.6), facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names, strict=True):
        r = results[name]
        fw, fh = r["seq"].frame_size
        corners = np.array([[0, 0], [fw, 0], [fw, fh], [0, fh], [0, 0]], np.float64)
        ax.imshow(thumb, extent=(0, w, h, 0), alpha=0.5)
        # footprints every 5 s: black = frame 0, then light -> dark blue
        shown = [(t, G_inv) for t, G_inv in r["footprints"] if round(t, 6) % 5 == 0]
        t_max = max(t for t, _ in shown) or 1.0
        for t, G_inv in shown:
            poly = apply(G_inv, corners)
            colour = INK if t == 0 else TIME_RAMP(t / t_max)
            ax.plot(poly[:, 0], poly[:, 1], color=colour, linewidth=2 if t == 0 else 1.2)
        ax.plot(r["df"]["cx"], r["df"]["cy"], color=CONDITION_COLOURS["C2"], linewidth=1.5)
        seq = r["seq"]
        if seq.motion is not None:  # the car's route and where it stops
            ts = np.arange(seq.n_frames) / seq.fps
            route = seq.motion.position(ts)
            ax.plot(route[:, 0], route[:, 1], color=CONDITION_COLOURS["C3"], linewidth=1.5)
            for st in seq.stops():
                x, y = seq.motion.position(np.mean(st["stopped_s"]))
                ax.plot(
                    x,
                    y,
                    "o",
                    color=CONDITION_COLOURS["C3"],
                    markersize=6,
                    markeredgecolor=SURFACE,
                    markeredgewidth=1.5,
                )
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color(GRID)
        ax.set_title(name, loc="left", color=INK, fontsize=10)
    fig.text(
        0.125,
        -0.02,
        "Frame footprints every 5 s (black = frame 0, light -> dark blue = later);"
        " orange = path of the frame centre; aqua = car route, dots = its stops",
        color=INK_2,
        fontsize=8,
    )
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- main


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    ap.add_argument("--scenario", nargs="*", help="run only these scenarios")
    ap.add_argument("--max-frames", type=int, default=None, help="stop early (quick test)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    runinfo.configure(cfg, config_path=args.config, args=args)
    syn = cfg["synthetic"]
    px_per_m = cfg["stage_c"]["world_px_per_m"]
    scenarios = {
        k: resolve_scenario(syn["scenarios"], k, syn["fps"], px_per_m)
        for k in syn["scenarios"]
        if not args.scenario or k in args.scenario
    }
    bg = load_background(syn["background"])
    out = resolve(cfg["paths"]["outputs"]) / "synthetic"
    print(
        f"Background {bg.shape[1]}x{bg.shape[0]}; frames {syn['frame_size']} @ {syn['fps']} fps;"
        f" scenarios: {', '.join(scenarios)}"
    )

    results = {}
    for name, sc in scenarios.items():
        print(f"\n[{name}]")
        results[name] = r = run_scenario(name, sc, bg, cfg, args)
        s = r["summary"]
        print(
            f"  {s['frames']} frames in {s['runtime_s']} s;  step error median "
            f"{s['step_error_px']['median']:.3f} px;  C3 coverage {s['C3_coverage']:.0%}"
        )
        for c in ("C0", *CONDITIONS):
            e = s["corner_error_px"][c]
            print(
                f"  {c}  final {e['final']:8.2f}  max {e['max']:8.2f}  mean {e['mean']:8.2f}"
                f"  rate {e['drift_rate_px_per_s']:7.3f} px/s"
            )
        print(f"  proxy check: {s['proxy_check']}")

    plot_drift(results, out / "drift_curves.png")
    plot_paths(results, bg, out / "camera_paths.png")
    (out / "summary.json").write_text(
        json.dumps({k: r["summary"] for k, r in results.items()}, indent=2)
    )
    print(f"\nOutputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
