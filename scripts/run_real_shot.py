"""The whole pipeline on real footage, end to end for one target car (no ground truth).

Stage A  C0-C3 registration into frame 0 (registration.work_scale, 0.5 for 4K), with the dilated
         target box masked out
Stage C  CSRT on the full-resolution frame from a manual box (config ``real_shots.<shot>``); the
         box centre goes into frame 0 per condition and through Kalman + RTS in px_ref, with q / R
         from Stage C tuning on the synthetic dev shot rescaled by the car's size in px
Stage D  stop candidates on the speed in px_ref/s, each with a background check
Local    the same back end with each frame as its own reference (``real.local``): velocity from
         consecutive frames through the frame-to-frame fit, in car sizes / s, and the stop rule
         on that speed. ``reference: local`` in a shot entry makes it the core result (zooming,
         panning shots, where the chain into frame 0 degenerates); it is computed for every shot

Without ground truth nothing re-initialises CSRT. A monitor flags suspicious tracker events per
frame (CSRT failure, box at the frame edge, size change, jump in reference coordinates, Kalman
gate, appearance drift). The guarded pipeline stops measuring once the car is lost; a reviewer can
supply re-init boxes per frame (``reinit_boxes``, each counted; scripts/pick_box.py draws them).
``--on-event stop`` ends the run at the first flagged frame instead, for that review. The same
pass also gives the naive pipeline (every box CSRT calls a success is a measurement): ``naive/``.

Outputs (outputs/real/<shot>/):
  front_end.npz            boxes, flags, signals, H_{0<-t} per condition, registration quality
  tracker.csv              per frame: CSRT box, state, measurement, flags and signal values
  events.csv               flagged frames while tracking, grouped into episodes
  trajectory_<C>.csv       filtered + smoothed state in px_ref, speed px_ref/s (Stage D input)
  speed_curves.png         speed per condition (px_ref/s), lost spans, stop candidates
  trajectory_frame0.png    trajectories drawn on frame 0
  diagnostics.png          monitor signals and registration quality per frame
  review_sheet.jpg         full-resolution crops around the box every 0.5 s (identity check)
  review.mp4               frame + box + trajectory + speed, with a full-resolution inset
  stops.json               stop candidates (guarded and naive) with background checks
  candidates/              one folder per candidate of the reviewed configuration (task D-2):
                           candidate.json, thumb.jpg, clip.mp4 (3 s either side), and
                           candidates.csv; scripts/review_candidates.py adds review_labels.csv
  summary.json, report.md
  naive/                   trajectories, speed curves, map and summary of the naive pipeline
  local/                   local reference: trajectory_<C>.csv (car sizes, frame t's axes; C0 no
                           compensation, C1 frame-to-frame, C2 keyframe steps), speed_curves.png
                           (speeds + car-size track), speed_frame0_vs_local.png, stops.json,
                           summary.json, report.md; local/naive/ the same without the guards

Units (task B-4, proposal 5.4): speeds are reported in px_ref/s (frame 0) and car sizes/s (local
reference). No shot has a metric calibration (a homography to the ground fitted to at least four
verifiable points and checked on held-out distances), so no km/h is printed or plotted by default.
``real.uncalibrated_kmh: true`` adds rough km/h from the assumed ``approx_px_per_m`` (frame 0) and
``car_size_m`` (local), every one labelled "uncalibrated" (about +-30 %); a shot entry may set
either to null when even a rough scale is unknown (scripts/prepare_video.py drafts do).

Usage:  python scripts/run_real_shot.py [--config FILE] [--shot shot01] [--reuse]
                                        [--on-event continue|stop] [--max-frames N] [--no-video]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aerialrace import runinfo
from aerialrace.config import deep_merge, load_config, resolve
from aerialrace.events.package import make_items, make_package
from aerialrace.events.stop_rule import StopRuleParams
from aerialrace.pipeline.real import (
    LOCAL,
    LOST,
    STATE_NAMES,
    TRACKING,
    apply_overrides,
    check_candidates,
    condition_results,
    kalman_overrides,
    load_front_end,
    local_kalman,
    local_results,
    robust_r,
    run_real_front_end,
    scaled_kalman,
    shot_tracker_settings,
    stop_candidates,
    trajectory_local,
    trajectory_px,
    zone_frames,
)
from aerialrace.pipeline.stage_c import (
    ALL,
    NAMES,
    has_quality,
    invalid_fractions,
    params,
    registration_valid,
    split_masks,
)
from aerialrace.pipeline.stage_d import TRAJECTORIES
from aerialrace.race_area import RaceAreaError, load_stop_zones
from aerialrace.reference.ground_point import setting as ground_point_setting
from aerialrace.reference.local import SizeParams
from aerialrace.registration.homography import apply, corner_error, describe, local_scale
from aerialrace.shots import (
    ShotRegistryError,
    load_shots,
    shot_segments,
    shot_setup,
    split_info,
    use_shot,
)
from aerialrace.tracking.guided import GuideParams
from aerialrace.tracking.kalman import GATED, INIT, MEASURED
from aerialrace.tracking.monitor import EVENT_KINDS, SIGNALS, MonitorParams, episodes, parse_boxes
from aerialrace.tracking.reacquire import ReacquireParams
from aerialrace.video import H264Writer, iter_frames, probe
from aerialrace.viz import (
    CONDITION_COLOURS,
    CRITICAL,
    GRID,
    INK,
    INK_2,
    MUTED,
    SURFACE,
    draw_label,
    hex_to_bgr,
    style_axes,
)

CORE = ("guarded", "C2", "smoothed")  # the configuration a reviewer would receive
LOCAL_CORE = ("guarded", "C1", "smoothed")  # the same with ``reference: local``
LOCAL_NAMES = {
    "C0": "C0 no compensation (image motion)",
    "C1": "C1 frame-to-frame step",
    "C2": "C2 keyframe step",
}
FRONT_END_VERSION = 5  # bump when run_real_front_end's outputs change (invalidates --reuse)


# ---------------------------------------------------------------- helpers


def spans(t: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    """Time spans of consecutive True frames (end = next frame's time, or the last time)."""
    out, idx = [], np.flatnonzero(mask)
    if not len(idx):
        return out
    breaks = np.flatnonzero(np.diff(idx) > 1)
    for a, b in zip(np.r_[idx[0], idx[breaks + 1]], np.r_[idx[breaks], idx[-1]], strict=True):
        out.append((float(t[a]), float(t[min(b + 1, len(t) - 1)])))
    return out


def watched(state: np.ndarray) -> np.ndarray:
    """Frames on which the guarded pipeline was tracking (incl. the frame it noticed a loss)."""
    prev = np.r_[0, state[:-1]]
    return (state == TRACKING) | (prev == TRACKING)


def pct(x: np.ndarray, q: float) -> float | None:
    x = x[np.isfinite(x)]
    return round(float(np.percentile(x, q)), 3) if len(x) else None


def r3(x) -> float | None:
    return round(float(x), 3) if x is not None and np.isfinite(x) else None


# ---------------------------------------------------------------- front end


def front_end(
    video: Path, out: Path, n: int, fps: float, target, reg, monitor, gate, args, guide, reacquire
):
    key = json.dumps(
        {
            "version": FRONT_END_VERSION,
            "target": {k: v for k, v in target.items() if k != "reinit_boxes"}
            | {"reinit_boxes": {str(k): v for k, v in target["reinit_boxes"].items()}},
            "n": n,
            "reg": reg,
            "tracker": asdict(guide),
            "reacquire": asdict(reacquire),
            "monitor": asdict(monitor),
            "gate": asdict(gate),
            "stop": args.on_event == "stop",
        },
        sort_keys=True,
    )
    cache = out / "front_end.npz"
    if args.reuse and cache.exists():
        fe = load_front_end(cache)
        if str(fe.get("key", "")) == key:
            print(f"reusing {cache}")
            return fe
        print("cached front end was made with other settings: running it again")
    t0 = time.perf_counter()
    fe = run_real_front_end(
        iter_frames(video, stop=n),
        n,
        fps,
        target,
        reg,
        monitor,
        gate,
        stop_on_event=args.on_event == "stop",
        desc=out.name,
        guide=guide,
        reacquire=reacquire,
    )
    fe["runtime_s"] = time.perf_counter() - t0
    fe["key"] = key
    np.savez_compressed(cache, **fe)
    return load_front_end(cache)


def tracker_table(fe: dict, H_C2: np.ndarray) -> pd.DataFrame:
    t, csrt = fe["t"], fe["csrt_boxes"]
    centre = csrt[:, :2] + csrt[:, 2:] / 2
    p = np.full((len(t), 2), np.nan)
    for i in np.flatnonzero(np.all(np.isfinite(centre), axis=1)):
        p[i] = apply(H_C2[i], centre[i])
    df = pd.DataFrame(
        {
            "frame": np.arange(len(t)),
            "t_s": t,
            "state": [STATE_NAMES[s] for s in fe["state"]],
            **{f"csrt_{k}": csrt[:, j] for j, k in enumerate("xywh")},
            "csrt_ok": fe["tracker_ok"],
            "measured": np.all(np.isfinite(fe["boxes"]), axis=1),
            "reinit": fe["reinit"],
            "p_ref_x_C2": p[:, 0],
            "p_ref_y_C2": p[:, 1],
            **{f"flag_{k}": fe[f"flag_{k}"] for k in (*EVENT_KINDS, "lost")},
            **{k: fe[f"sig_{k}"] for k in SIGNALS},
        }
    )
    return df


# ---------------------------------------------------------------- summaries


def registration_summary(fe: dict, kcfg: dict) -> dict:
    size = tuple(int(v) for v in fe["frame_size"])
    out = {
        "split_on_invalid": split_masks(fe, kcfg) is not None,
        "invalid_fraction": invalid_fractions(fe),
    }
    for tag in ("c1", "c2"):
        ratio, rms, valid = (fe[f"q_{tag}_{k}"] for k in ("inlier_ratio", "rms_px", "valid"))
        out[tag] = {
            "inliers_median": pct(fe[f"q_{tag}_inliers"], 50),
            "inlier_ratio_median": pct(ratio, 50),
            "inlier_ratio_min": r3(np.nanmin(ratio)),
            "rms_px_median": pct(rms, 50),
            "rms_px_max": r3(np.nanmax(rms)),
            "invalid_frames": int(np.sum(valid[1:] == 0)),
        }
    out["c2"]["correction_px_max"] = r3(np.nanmax(fe["q_c2_correction_px"]))
    if "q_c2_fit_used" in fe:  # fits the chain kept the prediction instead of (direct bounds)
        out["c2"]["fit_rejected_frames"] = int(np.sum(fe["q_c2_fit_used"][1:] == 0))
    has3 = np.isfinite(fe["H_C3"][:, 0, 0])
    out["c3_coverage"] = round(float(has3.mean()), 4)
    keys = np.flatnonzero(np.isfinite(fe["anchor_rms_px"]))
    out["c3_anchors"] = [
        {
            "frame": int(k),
            "t_s": r3(fe["t"][k]),
            "inlier_ratio": r3(fe["anchor_inlier_ratio"][k]),
            "rms_px": r3(fe["anchor_rms_px"][k]),
            "anchored": bool(fe["q_c3_anchored"][k]),
        }
        for k in keys
    ]
    last = int(np.flatnonzero(has3)[-1])
    corners = {"C0": np.eye(3), **{c: fe[f"H_{c}"][last] for c in ("C1", "C2")}}
    out["corner_px_vs_C3"] = {
        "frame": last,
        "t_s": r3(fe["t"][last]),
        **{c: r3(corner_error(H, fe["H_C3"][last], size)) for c, H in corners.items()},
    }
    return out


def tracker_summary(fe: dict) -> dict:
    t, st = fe["t"], fe["state"]
    w = watched(st)
    measured = np.all(np.isfinite(fe["boxes"]), axis=1)
    m_idx = np.flatnonzero(measured)
    tracked_min = w.sum() / fe["fps"] / 60
    sig = {k: fe[f"sig_{k}"][w] for k in SIGNALS}
    out = {
        "init_frame": fe["init_frame"],
        "frames_processed": len(t),
        "stopped_at": fe["stopped_at"],
        "measured_frames": int(measured.sum()),
        "first_measured_s": r3(t[m_idx[0]]) if len(m_idx) else None,
        "last_measured_s": r3(t[m_idx[-1]]) if len(m_idx) else None,
        "lost": [
            {"frame": int(f), "t_s": r3(t[f]), "reason": str(r)}
            for f, r in zip(fe["lost_frames"], fe["lost_reasons"], strict=True)
        ],
        "reinits": int(fe["reinit"].sum()),
        "reinits_per_min": r3(fe["reinit"].sum() / tracked_min) if tracked_min else None,
        "auto_reinits": int(fe["auto_reinit"].sum()) if "auto_reinit" in fe else 0,
        "reacquired": [
            {"frame": int(f), "t_s": r3(t[f]), "decided": int(d), "source": str(s)}
            for f, d, s in zip(
                fe.get("reacquired_frames", []),
                fe.get("reacquired_detected", []),
                fe.get("reacquired_sources", []),
                strict=True,
            )
        ],
        "flag_frames_while_tracking": {k: int(np.sum(fe[f"flag_{k}"] & w)) for k in EVENT_KINDS},
        "signals_while_tracking": {
            "size_ratio_max": r3(np.nanmax(sig["size_ratio"])),
            "jump_median": pct(sig["jump"], 50),  # car sizes
            "jump_p95": pct(sig["jump"], 95),
            "jump_max": r3(np.nanmax(sig["jump"])),
            "nis_median": pct(sig["nis"], 50),
            "nis_p95": pct(sig["nis"], 95),
            "appearance_median": pct(sig["appearance"], 50),
            "appearance_p95": pct(sig["appearance"], 95),
            "appearance_max": r3(np.nanmax(sig["appearance"])),
        },
    }
    shadow = (st == LOST) & ~w
    if shadow.any():
        b = fe["csrt_boxes"][shadow]
        c = b[:, :2] + b[:, 2:] / 2
        p = np.array([apply(fe["H_C2"][i], c[j]) for j, i in enumerate(np.flatnonzero(shadow))])
        p = p.reshape(-1, 2)
        dur = float(t[shadow][-1] - t[shadow][0])
        out["shadow_after_loss"] = {
            "frames": int(shadow.sum()),
            "duration_s": r3(dur),
            "csrt_ok_fraction": r3(fe["tracker_ok"][shadow].mean()),
            "appearance_median": pct(fe["sig_appearance"][shadow], 50),
            "net_motion_px_ref": r3(np.linalg.norm(p[-1] - p[0])),
            "mean_speed_px_ref_s": r3(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)) / dur)
            if dur > 0
            else None,
        }
    return out


def condition_summary(t, results: dict, tables: dict, kmh: float) -> dict:
    out = {}
    for c in ALL:
        res, df = results[c], tables[c]
        f = res["filter"]
        valid = df["valid"].to_numpy(bool)
        v = df["speed_s_px_s"].to_numpy()[valid]
        v = v[np.isfinite(v)]
        nis = res["nis"][f.status == MEASURED]
        row = {
            "valid_frames": int(valid.sum()),
            "segments": int(len(np.unique(f.segment[f.segment >= 0]))),
            "gated_frames": int(np.sum(f.status == GATED)),
            "nis_mean": r3(np.nanmean(nis)) if len(nis) else None,
            "r_empirical_px2": r3(robust_r(res["z"], res["x_s"])),
        }
        if len(v):
            row |= {
                "speed_px_s": {
                    "median": r3(np.median(v)),
                    "p5": r3(np.percentile(v, 5)),
                    "p95": r3(np.percentile(v, 95)),
                    "min": r3(v.min()),
                    "max": r3(v.max()),
                },
                "speed_kmh": {
                    "median": r3(np.median(v) * kmh),
                    "min": r3(v.min() * kmh),
                    "max": r3(v.max() * kmh),
                }
                if kmh is not None
                else None,
            }
        out[c] = row
    # how far the conditions disagree about the same car (smoothed positions, px_ref)
    for ref in ("C3", "C2"):
        for c in ALL:
            if c == ref:
                continue
            d = np.linalg.norm(results[c]["pos_s"] - results[ref]["pos_s"], axis=1)
            dv = results[c]["speed_s"] - results[ref]["speed_s"]
            ok, okv = np.isfinite(d), np.isfinite(dv)
            out[c][f"vs_{ref}"] = {
                "pos_rms_px": r3(np.sqrt(np.mean(d[ok] ** 2))) if ok.any() else None,
                "pos_max_px": r3(d[ok].max()) if ok.any() else None,
                "speed_rms_px_s": r3(np.sqrt(np.mean(dv[okv] ** 2))) if okv.any() else None,
            }
    return out


def speed_timeline(t, res: dict, kmh: float) -> list[dict]:
    rows = []
    for s in np.arange(0, t[-1] + 1e-9, 1.0):
        i = int(np.argmin(np.abs(t - s)))
        v = res["speed_s"][i]
        if np.isfinite(v):
            kv = round(v * kmh) if kmh is not None else None
            rows.append({"t_s": round(float(s), 1), "px_s": round(float(v)), "kmh": kv})
    return rows


def candidate_rows(cands, guards, first_id: int = 0) -> list[dict]:
    rows = []
    for i, x in enumerate(cands, start=first_id):
        rows.append(
            {
                "id": i,
                "start_s": round(x.start_s, 3),
                "peak_s": round(x.peak_s, 3),
                "end_s": round(x.end_s, 3),
                "v_ref_px_s": round(x.v_ref, 1),
                "v_min_px_s": round(x.v_min, 2),
                "score": round(x.score, 3),
                "quality_valid_fraction": round(x.q_v, 3),
                "background_check": guards[i - first_id],
            }
        )
    return rows


# ---------------------------------------------------------------- plots


def plot_speed(t, results, cands, grey_spans, kmh: float, title: str, path: Path) -> None:
    fig, axes = plt.subplots(
        len(ALL),
        1,
        figsize=(11, 2.4 * len(ALL)),
        sharex=True,
        sharey=True,
        facecolor=SURFACE,
        gridspec_kw={"hspace": 0.5},
    )
    top = max(
        np.nanmax(results[c]["speed_s"]) for c in ALL if np.isfinite(results[c]["speed_s"]).any()
    )
    for ax, c in zip(axes, ALL, strict=True):
        r, col = results[c], CONDITION_COLOURS[c]
        for k, (a, b) in enumerate(grey_spans):
            ax.axvspan(
                a, b, color=GRID, alpha=0.9, lw=0, label="car out of view" if k == 0 else None
            )
        for k, x in enumerate(cands[c]["smoothed"]):
            ax.axvspan(
                x.start_s,
                x.end_s,
                color=CRITICAL,
                alpha=0.18,
                lw=0,
                label="stop candidate (smoothed)" if k == 0 else None,
            )
        ax.plot(
            t, r["raw_speed"], ".", ms=2, color=MUTED, alpha=0.6, label="raw (central difference)"
        )
        ax.plot(t, r["speed_f"], color=col, lw=1, alpha=0.45, label="filtered (causal)")
        ax.plot(t, r["speed_s"], color=col, lw=2, label="RTS-smoothed")
        ax.set_title(NAMES[c], loc="left", color=INK, fontsize=10)
        ax.set_ylim(0, top * 1.2)
        style_axes(ax, "px_ref / s")
        if kmh is not None:
            sec = ax.secondary_yaxis("right", functions=(lambda v: v * kmh, lambda v: v / kmh))
            sec.tick_params(colors=MUTED, labelsize=8)
            sec.set_ylabel("≈ km/h (uncalibrated)", color=MUTED, fontsize=8)
            for side in ("right",):
                sec.spines[side].set_color(GRID)
    axes[0].legend(loc="upper right", frameon=False, fontsize=7, labelcolor=INK_2, ncol=5)
    axes[0].text(0.0, 1.35, title, transform=axes[0].transAxes, color=INK, fontsize=11)
    axes[-1].set_xlabel("time (s)", color=INK_2, fontsize=9)
    axes[-1].set_xlim(t[0], t[-1])
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def plot_map(frame0, t, results, marks: list[tuple], title: str, path: Path) -> None:
    pts = np.vstack([results[c]["pos_s"] for c in ALL] + [results["C2"]["z"]])
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    h, w = frame0.shape[:2]
    for x, y, _ in marks:
        pts = np.vstack([pts, [x, y]])
    x0, y0 = (pts.min(axis=0) - 160).astype(int)  # may extend past frame 0: the car can leave
    x1, y1 = (pts.max(axis=0) + 160).astype(int)  # frame 0's view while the camera pans
    ix0, iy0, ix1, iy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    crop = cv2.cvtColor(frame0[iy0:iy1, ix0:ix1], cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(12, 12 * (y1 - y0) / (x1 - x0) + 0.6), facecolor=SURFACE)
    ax.set_facecolor(GRID)  # outside frame 0
    ax.imshow(crop, extent=(ix0, ix1, iy1, iy0), alpha=0.75)
    z = results["C2"]["z"]
    ax.plot(z[:, 0], z[:, 1], ".", ms=2, color=INK, alpha=0.5, label="C2 measurement (box centre)")
    for c in ALL:
        p = results[c]["pos_s"]
        lw = 2.6 if c == "C2" else 1.3
        ax.plot(p[:, 0], p[:, 1], color=CONDITION_COLOURS[c], lw=lw, label=f"{NAMES[c]} (RTS)")
    p2 = results["C2"]["pos_s"]
    for s in np.arange(0, t[-1] + 1e-9, 1.0):
        i = int(np.argmin(np.abs(t - s)))
        if np.all(np.isfinite(p2[i])):
            ax.plot(*p2[i], "o", ms=4, color="white", mec=INK, mew=0.8)
            if round(s) % 2 == 0:
                ax.annotate(
                    f"{s:.0f} s",
                    p2[i],
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=8,
                    color=INK,
                    bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.8},
                )
    for x, y, text in marks:
        ax.plot(x, y, "x", color=CRITICAL, ms=11, mew=2.5)
        ax.annotate(
            text,
            (x, y),
            xytext=(-10, 14),
            textcoords="offset points",
            ha="right",
            fontsize=9,
            color=CRITICAL,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85},
        )
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="lower left", fontsize=8, labelcolor=INK_2, framealpha=0.85)
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def plot_diagnostics(fe: dict, mon: MonitorParams, gate_chi2: float, path: Path) -> None:
    t = fe["t"]
    lost = spans(t, fe["state"] == LOST)
    rows = [
        ("size_ratio", "box size vs zoomed init", mon.max_size_ratio, False),
        ("jump", "off CV fit (car sizes)", mon.max_jump, True),
        ("nis", "NIS (C2 gate)", gate_chi2, True),
        ("appearance", "colour hist. distance", mon.max_appearance_dist, False),
    ]
    fig, axes = plt.subplots(
        len(rows) + 2,
        1,
        figsize=(11, 13),
        sharex=True,
        facecolor=SURFACE,
        gridspec_kw={"hspace": 0.45},
    )
    for ax, (k, label, thr, log) in zip(axes, rows, strict=False):
        for a, b in lost:
            ax.axvspan(a, b, color=GRID, alpha=0.9, lw=0)
        ax.plot(t, fe[f"sig_{k}"], color=INK_2, lw=1)
        ax.axhline(thr, color=CRITICAL, lw=1, ls="--")
        if log:
            ax.set_yscale("log")
        style_axes(ax, label)
    fail = np.flatnonzero(~fe["tracker_ok"] & (fe["state"] != 0))
    if len(fail):
        axes[0].plot(
            t[fail], np.full(len(fail), 1.0), "|", color=CRITICAL, ms=10, label="CSRT failure"
        )
        axes[0].legend(loc="upper left", frameon=False, fontsize=7)
    ax = axes[-2]
    for tag, col in (("c1", CONDITION_COLOURS["C1"]), ("c2", CONDITION_COLOURS["C2"])):
        ax.plot(t, fe[f"q_{tag}_inlier_ratio"], color=col, lw=1, label=f"{tag} inlier ratio")
    ax.axhline(0.5, color=CRITICAL, lw=1, ls="--")
    unanchored = spans(t, ~np.isfinite(fe["H_C3"][:, 0, 0]))
    for k, (a, b) in enumerate(unanchored):
        ax.axvspan(
            a,
            b,
            color=CONDITION_COLOURS["C3"],
            alpha=0.15,
            lw=0,
            label="C3 unanchored" if k == 0 else None,
        )
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower left", frameon=False, fontsize=7, ncol=3)
    style_axes(ax, "registration")
    ax = axes[-1]
    for tag, col in (("c1", CONDITION_COLOURS["C1"]), ("c2", CONDITION_COLOURS["C2"])):
        ax.plot(t, fe[f"q_{tag}_rms_px"], color=col, lw=1, label=f"{tag} RMS residual (4K px)")
    ax.axhline(2.0, color=CRITICAL, lw=1, ls="--")
    ax.legend(loc="upper left", frameon=False, fontsize=7, ncol=2)
    style_axes(ax, "residual px")
    axes[-1].set_xlabel("time (s)", color=INK_2, fontsize=9)
    axes[0].set_title(
        "Track-health signals (dashed = flag threshold; grey = car lost, CSRT shadow only) and "
        "registration quality",
        loc="left",
        color=INK,
        fontsize=10,
    )
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- review sheet and video


def crop_around(frame: np.ndarray, centre, size=(240, 150)) -> tuple[np.ndarray, np.ndarray]:
    """Crop of ``size`` around ``centre`` (zero-padded at the edges) and its top-left corner."""
    w, h = size
    x0, y0 = int(round(centre[0] - w / 2)), int(round(centre[1] - h / 2))
    pad = max(w, h)
    big = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    return big[y0 + pad : y0 + pad + h, x0 + pad : x0 + pad + w].copy(), np.array([x0, y0])


def box_colour(fe: dict, i: int) -> tuple[tuple[int, int, int], str]:
    if fe["reinit"][i]:
        return (255, 220, 0), "re-init"
    if fe["state"][i] == LOST and not watched(fe["state"])[i]:
        return (60, 60, 230), "LOST: CSRT shadow, not measured"
    flagged = [k for k in EVENT_KINDS if fe[f"flag_{k}"][i]]
    if flagged:
        return (0, 190, 255), "flag: " + ", ".join(flagged)
    return (80, 200, 60), "tracking"


class Reviewer:
    """Review video frames (frame + box + trajectory + speed strip + inset) and crop tiles.

    ``local``: ``results`` / ``cands`` are the local reference's (car sizes / s, core C1, the
    trail mapped into each frame through the frame-to-frame chain over ``trail_s``); ``kmh``
    converts the speed unit to km/h either way."""

    def __init__(
        self, fe, results, cands, kmh, width, frame_size, grey_spans, local=False, trail_s=2.0
    ):
        self.fe, self.kmh, self.local = fe, kmh, local
        fw, fh = frame_size
        self.p = width / fw
        self.size = (width, int(round(fh * self.p)) // 2 * 2)
        self.core = "C1" if local else "C2"
        self.path_ref = results[self.core]["pos_px_s" if local else "pos_s"]
        self.trail = max(1, round(trail_s * fe["fps"]))
        self.speed = results[self.core]["speed_s"]
        self.strip, self.x_of, self.y_span = self._strip(results, cands, grey_spans, width)

    def _strip(self, results, cands, grey_spans, width):
        t = self.fe["t"]
        fig, ax = plt.subplots(figsize=(width / 100, 2.6), dpi=100, facecolor=SURFACE)
        for a, b in grey_spans:
            ax.axvspan(a, b, color=GRID, alpha=0.9, lw=0)
        for x in cands[self.core]["smoothed"]:
            ax.axvspan(x.start_s, x.end_s, color=CRITICAL, alpha=0.2, lw=0)
        order = ("C0", "C2", "C1") if self.local else ("C0", "C1", "C3", "C2")  # core on top
        names = LOCAL_NAMES if self.local else NAMES
        for c in order:
            lw = 2.2 if c == self.core else 0.9
            ax.plot(t, results[c]["speed_s"], color=CONDITION_COLOURS[c], lw=lw, label=names[c])
        ax.set_xlim(t[0], t[-1])
        top = max(
            np.nanmax(results[c]["speed_s"])
            for c in order
            if np.isfinite(results[c]["speed_s"]).any()
        )
        ax.set_ylim(0, top * 1.3)
        style_axes(ax, "car sizes / s (RTS)" if self.local else "px_ref / s (RTS)")
        if self.kmh is not None:
            sec = ax.secondary_yaxis(
                "right", functions=(lambda v: v * self.kmh, lambda v: v / self.kmh)
            )
            sec.tick_params(colors=MUTED, labelsize=8)
            sec.set_ylabel("≈ km/h (uncalibrated)", color=MUTED, fontsize=8)
        ax.legend(loc="upper right", frameon=False, fontsize=8, ncol=4, labelcolor=INK_2)
        fig.subplots_adjust(left=0.05, right=0.95, top=0.92, bottom=0.18)
        fig.canvas.draw()
        img = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
        h = img.shape[0]
        bb = ax.get_window_extent()
        x_of = lambda s: int(round(ax.transData.transform((s, 0))[0]))  # noqa: E731
        plt.close(fig)
        img = cv2.resize(img, (width, h // 2 * 2))
        return img, x_of, (int(h - bb.y1), int(h - bb.y0))

    def trail_in(self, i: int) -> np.ndarray | None:
        """The smoothed track so far in frame i's px (local: the last ``trail_s`` only)."""
        fe = self.fe
        if not self.local:
            H = fe["H_C2"][i]
            past = self.path_ref[: i + 1]
            past = past[np.all(np.isfinite(past), axis=1)]
            if len(past) < 2 or not np.isfinite(H[0, 0]):
                return None
            return apply(np.linalg.inv(H), past)
        pts = []
        for j in range(max(0, i - self.trail), i + 1):
            if np.all(np.isfinite(self.path_ref[j])):
                M = np.linalg.solve(fe["H_C1"][i], fe["H_C1"][j])  # H_{i<-j}, short chain
                pts.append(apply(M, self.path_ref[j])[0])
        return np.array(pts) if len(pts) >= 2 else None

    def video_frame(self, i: int, frame: np.ndarray) -> np.ndarray:
        fe, p = self.fe, self.p
        small = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        q = self.trail_in(i)
        if q is not None:
            q = q * p
            cv2.polylines(
                small, [np.round(q).astype(np.int32)], False, hex_to_bgr("#eb6834"), 2, cv2.LINE_AA
            )
        box = fe["csrt_boxes"][i]
        colour, label = box_colour(fe, i)
        if np.all(np.isfinite(box)):
            x, y, w, h = box * p
            cv2.rectangle(
                small, (int(x) - 3, int(y) - 3), (int(x + w) + 3, int(y + h) + 3), colour, 2
            )
            tile, corner = crop_around(frame, box[:2] + box[2:] / 2)
            bx, by = box[:2] - corner
            cv2.rectangle(tile, (int(bx), int(by)), (int(bx + box[2]), int(by + box[3])), colour, 1)
            tile = cv2.resize(tile, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
            th, tw = tile.shape[:2]
            x0 = self.size[0] - tw - 12
            small[12 : 12 + th, x0 : x0 + tw] = tile
            cv2.rectangle(small, (x0 - 1, 11), (x0 + tw, 12 + th), colour, 2)
            draw_label(small, "full-resolution crop x2", (x0 + 8, 12 + th - 10))
        v = self.speed[i]
        unit = "car sizes/s" if self.local else "px_ref/s"
        fmt = "5.2f" if self.local else "5.0f"
        kmh_txt = f"  (~{v * self.kmh:3.0f} km/h, uncalibrated)" if self.kmh is not None else ""
        speed = f"{v:{fmt}} {unit}{kmh_txt}" if np.isfinite(v) else "no estimate"
        what = "C1 RTS speed (local reference)" if self.local else "C2 RTS speed"
        draw_label(small, f"frame {i}  t={fe['t'][i]:5.2f} s   {what} {speed}", (14, 30), 0.8)
        draw_label(small, label, (14, 62), 0.7)
        strip = self.strip.copy()
        xc = self.x_of(fe["t"][i])
        cv2.line(strip, (xc, self.y_span[0]), (xc, self.y_span[1]), (40, 40, 40), 2)
        return np.vstack([small, strip])

    def tile(self, i: int, frame: np.ndarray) -> np.ndarray:
        fe = self.fe
        box = fe["csrt_boxes"][i]
        tile, corner = crop_around(frame, box[:2] + box[2:] / 2)
        colour, label = box_colour(fe, i)
        bx, by = box[:2] - corner
        cv2.rectangle(tile, (int(bx), int(by)), (int(bx + box[2]), int(by + box[3])), colour, 1)
        tile = cv2.resize(tile, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        draw_label(tile, f"{i}  {fe['t'][i]:.1f}s", (8, 22), 0.55)
        if label != "tracking":
            draw_label(tile, label[:38], (8, tile.shape[0] - 10), 0.45)
        cv2.rectangle(tile, (0, 0), (tile.shape[1] - 1, tile.shape[0] - 1), colour, 2)
        return tile


def stop_snapshot(video, fe: dict, i: int, path: Path) -> Path:
    """Full-resolution crops around CSRT's box one second before, one frame before and at the
    frame where the run stopped, for the reviewer who decides on a re-init box."""
    want = sorted({max(fe["init_frame"], i - round(fe["fps"])), max(fe["init_frame"], i - 1), i})
    tiles = []
    for j, ts, frame in iter_frames(video, start=want[0], stop=i + 1):
        if j not in want or not np.all(np.isfinite(fe["csrt_boxes"][j])):
            continue
        box = fe["csrt_boxes"][j]
        tile, corner = crop_around(frame, box[:2] + box[2:] / 2, (360, 240))
        bx, by = box[:2] - corner
        cv2.rectangle(
            tile, (int(bx), int(by)), (int(bx + box[2]), int(by + box[3])), (0, 190, 255), 1
        )
        tile = cv2.resize(tile, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        flags = [k for k in EVENT_KINDS if fe[f"flag_{k}"][j]]
        draw_label(tile, f"frame {j}  t={ts:.2f} s  " + (", ".join(flags) or "no flag"), (8, 24))
        tiles.append(tile)
    cv2.imwrite(str(path), np.hstack(tiles))
    return path


def render(video, n, fe, reviewer: Reviewer, out: Path, make_video: bool) -> None:
    fps = fe["fps"]
    has_box = np.all(np.isfinite(fe["csrt_boxes"]), axis=1)
    every = max(1, round(0.5 * fps))
    sheet_idx = {i for i in range(fe["init_frame"], n, every) if has_box[i]}
    tiles = []
    writer = H264Writer(out / "review.mp4", fps) if make_video else None
    try:
        for i, _, frame in iter_frames(video, stop=n):
            if writer is not None:
                writer.write(reviewer.video_frame(i, frame))
            if i in sheet_idx:
                tiles.append(reviewer.tile(i, frame))
    finally:
        if writer is not None:
            writer.close()
    cols = 8
    blank = np.zeros_like(tiles[0])
    tiles += [blank] * (-len(tiles) % cols)
    sheet = np.vstack([np.hstack(tiles[k : k + cols]) for k in range(0, len(tiles), cols)])
    cv2.imwrite(str(out / "review_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


# ---------------------------------------------------------------- report


def kmh_note(factor: float | None, scale, unit: str) -> str:
    """What the report says about km/h (task B-4): none without a metric calibration, unless
    ``real.uncalibrated_kmh`` asks for rough ones from the assumed ``scale``."""
    if factor:
        return (f"km/h are an uncalibrated approximation from an assumed {scale} {unit} (no metric "
                "calibration, proposal 5.4; about +-30 %), not results.")  # fmt: skip
    why = "" if scale is None else f" (an assumed {scale} {unit} exists, but is not a calibration)"
    return (f"no km/h: no metric calibration{why}, so speeds stay in image units and are relative "
            "speeds, not real speeds.")  # fmt: skip


def write_report(path: Path, s: dict, naive: dict, note: str | None = None) -> None:
    tr, reg, kal = s["tracker"], s["registration"], s["kalman"]
    lines = [
        f"# Real footage: {s['shot']} ({s['video']})",
        "",
        *([note, ""] if note else []),
        f"Target: box {s['target']['init_box']} at frame {s['target']['init_frame']}; "
        f"{tr['reinits']} reviewer re-init(s), {len(tr.get('reacquired', []))} automatic "
        f"re-acquisition(s) after a loss"
        + "".join(f" (frame {x['frame']}, {x['source']})" for x in tr.get("reacquired", []))
        + f". Frames processed: {tr['frames_processed']} "
        f"({s['duration_s']:.1f} s). Units: px_ref = full-resolution pixels of frame 0; "
        + kmh_note(s.get("kmh_per_px_s"), s["approx_px_per_m"], "px/m"),
        "",
        *(
            [
                "Tracker settings for this shot (task C-6): "
                + "; ".join(
                    f"{k} " + ", ".join(f"{a} = {b}" for a, b in v.items())
                    for k, v in s["tracker_overrides"].items()
                    if k in ("monitor", "reacquire")
                )
                + " (the rest as `real.monitor` / `real.reacquire`).",
                "",
            ]
            if s.get("tracker_overrides")
            else []
        ),
        "## Kalman parameters",
        f"q and R from `{kal['tuning']}` (M-auto), times k^2 = {kal['k2']:.3f} "
        f"(car {kal['car_length_px']:.0f} px here vs {kal['synthetic_car_length_px']} px on the "
        f"synthetic dev shot). R = {kal['r_px2']:.2f} px^2; q = "
        + ", ".join(f"{c} {q:,.0f}" for c, q in kal["q"].items())
        + " px^2/s^3"
        + "".join(f" ({c} uses {o}'s tuned q)" for c, o in kal["q_from"].items())
        + ". Residuals on this shot imply R ~ "
        + ", ".join(
            f"{c} {s['conditions'][c]['r_empirical_px2']}"
            for c in ALL
            if s["conditions"][c]["r_empirical_px2"]
        )
        + " px^2 (MAD of measurement - RTS); mean NIS (2 if consistent): "
        + ", ".join(f"{c} {s['conditions'][c]['nis_mean']}" for c in ALL)
        + ".",
        "",
        "## Tracker",
        f"Measured from {tr['first_measured_s']} s to {tr['last_measured_s']} s "
        f"({tr['measured_frames']} frames).",
    ]
    for x in tr["lost"]:
        lines.append(f"- Lost at frame {x['frame']} ({x['t_s']} s): {x['reason']}.")
    if "shadow_after_loss" in tr:
        sh = tr["shadow_after_loss"]
        lines.append(
            f"- After the loss CSRT kept running as a shadow for {sh['duration_s']} s and called "
            f"{sh['csrt_ok_fraction']:.0%} of those frames a success, moving only "
            f"{sh['net_motion_px_ref']} px_ref net ({sh['mean_speed_px_ref_s']} px_ref/s): it sits "
            f"on static scenery (median colour distance {sh['appearance_median']} vs "
            f"{tr['signals_while_tracking']['appearance_median']} on the car)."
        )
    sig = tr["signals_while_tracking"]
    lines += [
        "",
        "Flags while tracking (frames): "
        + ", ".join(f"{k} {v}" for k, v in tr["flag_frames_while_tracking"].items())
        + f". Signals: size ratio max {sig['size_ratio_max']}, CV-fit residual median "
        f"{sig['jump_median']} / p95 {sig['jump_p95']} / max {sig['jump_max']} car sizes, "
        f"NIS median {sig['nis_median']} / p95 {sig['nis_p95']}, colour distance median "
        f"{sig['appearance_median']} / max {sig['appearance_max']}.",
    ]
    if s["events"]:
        lines += ["", "| episode | frames | time (s) | flags |", "|---|---|---|---|"]
        for k, e in enumerate(s["events"]):
            kinds = ", ".join(f"{a} x{b}" for a, b in e["kinds"].items())
            lines.append(
                f"| {k} | {e['start']}-{e['end']} | {e['start_s']:.2f}-{e['end_s']:.2f} | {kinds} |"
            )
    lines += [
        "",
        "## Registration",
        f"Frame-to-frame (C1): inlier ratio median {reg['c1']['inlier_ratio_median']} (min "
        f"{reg['c1']['inlier_ratio_min']}), RMS median {reg['c1']['rms_px_median']} px (max "
        f"{reg['c1']['rms_px_max']}), invalid frames {reg['c1']['invalid_frames']}. "
        f"Frame-to-keyframe (C2/C3): inlier ratio median {reg['c2']['inlier_ratio_median']} (min "
        f"{reg['c2']['inlier_ratio_min']}), RMS median {reg['c2']['rms_px_median']} px, invalid "
        f"{reg['c2']['invalid_frames']}. C3 anchored on {reg['c3_coverage']:.0%} of frames"
        + "".join(
            f"; keyframe {a['t_s']:.0f} s not anchored (RMS {a['rms_px']} px, inlier ratio "
            f"{a['inlier_ratio']})"
            for a in reg["c3_anchors"]
            if not a["anchored"]
        )
        + ". "
        f"Corner disagreement with C3 at {reg['corner_px_vs_C3']['t_s']} s: "
        + ", ".join(f"{c} {reg['corner_px_vs_C3'][c]} px" for c in ("C0", "C1", "C2"))
        + ". Frames with invalid registration ("
        + ", ".join(f"{c} {v:.1%}" for c, v in reg["invalid_fraction"].items())
        + (
            ") give that condition no measurement and split its trajectory"
            " (tracking.kalman.split_on_invalid)."
            if reg["split_on_invalid"]
            else ") are mapped and bridged (split_on_invalid off)."
        ),
        "",
        "| condition | valid frames | segments | gated | speed median / min / max (px_ref/s) | "
        + ("~km/h median / min / max (uncalibrated) | " if s.get("kmh_per_px_s") else "")
        + "pos. vs C3 RMS / max (px) | speed vs C3 RMS (px/s) |",
        "|---|---|---|---|---|---|---|" + ("---|" if s.get("kmh_per_px_s") else ""),
    ]
    for c in ALL:
        r = s["conditions"][c]
        sp, kh = r.get("speed_px_s", {}), r.get("speed_kmh") or {}
        vs = r.get("vs_C3", {})
        kmh_cell = (
            f"{kh.get('median')} / {kh.get('min')} / {kh.get('max')} | "
            if s.get("kmh_per_px_s")
            else ""
        )
        lines.append(
            f"| {c} | {r['valid_frames']} | {r['segments']} | {r['gated_frames']} | "
            f"{sp.get('median')} / {sp.get('min')} / {sp.get('max')} | {kmh_cell}"
            f"{vs.get('pos_rms_px', '-')} / {vs.get('pos_max_px', '-')} | "
            f"{vs.get('speed_rms_px_s', '-')} |"
        )
    lines += [
        "",
        "## Speed profile (C2, RTS-smoothed)",
        ", ".join(f"{r['t_s']:.0f} s {r['kmh']}" for r in s["speed_timeline"])
        + " km/h (uncalibrated)."
        if s.get("kmh_per_px_s")
        else ", ".join(f"{r['t_s']:.0f} s {r['px_s']}" for r in s["speed_timeline"]) + " px_ref/s.",
        "",
        "## Stop candidates",
    ]
    for label, summ in (("Guarded", s), ("Naive (every CSRT success measured)", naive)):
        if summ is None:
            continue
        lines.append(f"**{label}:**")
        for c in ALL:
            cs = summ["stops"][c]
            if not cs["smoothed"] and not cs["filtered"]:
                lines.append(f"- {c}: none")
                continue
            for traj in ("filtered", "smoothed"):
                for x in cs[traj]:
                    g = x["background_check"]
                    lines.append(
                        f"- {c} {traj}: {x['start_s']:.2f}-{x['end_s']:.2f} s, v_min "
                        f"{x['v_min_px_s']} vs v_ref {x['v_ref_px_s']} px_ref/s; box at edge "
                        f"{g['edge_at_start']}, colour dist. {g['appearance_median']}, empty-scene "
                        f"NCC {g['background_ncc']} -> **{g['verdict']}**"
                    )
        lines.append("")
    lines += [
        "## Files",
        "speed_curves.png, trajectory_frame0.png, diagnostics.png, review_sheet.jpg, review.mp4, "
        "stops.json, events.csv, tracker.csv, trajectory_<C>.csv; naive/ holds the same back end "
        "without the guards.",
    ]
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- local reference


def g3(x) -> float | None:
    """Three significant digits (for small values such as R in car sizes^2)."""
    return float(f"{float(x):.3g}") if x is not None and np.isfinite(x) else None


def load_events(path) -> list[dict]:
    """Annotated events (e.g. ``人工标注/专项事件标注/<shot>/events.csv``; the path is set per shot
    in the config) for comparison; [] if absent."""
    if not path or not resolve(path).exists():
        return []
    return pd.read_csv(resolve(path)).to_dict("records")


def local_condition_summary(results: dict, kmh: float) -> dict:
    out = {}
    for c in LOCAL:
        res = results[c]
        f = res["filter"]
        v = res["speed_s"][f.valid]
        v = v[np.isfinite(v)]
        nis = res["nis"][f.status == MEASURED]
        row = {
            "valid_frames": int(f.valid.sum()),
            "segments": int(len(np.unique(f.segment[f.segment >= 0]))),
            "gated_frames": int(np.sum(f.status == GATED)),
            "nis_mean": r3(np.nanmean(nis)) if len(nis) else None,
            "r_empirical_cs2": g3(robust_r(res["z"], res["x_s"])),
        }
        if len(v):
            row |= {
                "speed_cs_s": {
                    "median": r3(np.median(v)),
                    "p5": r3(np.percentile(v, 5)),
                    "p95": r3(np.percentile(v, 95)),
                    "min": r3(v.min()),
                    "max": r3(v.max()),
                },
                "speed_kmh": {
                    "median": r3(np.median(v) * kmh),
                    "min": r3(v.min() * kmh),
                    "max": r3(v.max() * kmh),
                }
                if kmh is not None
                else None,
            }
        if c != "C1":
            dv = res["speed_s"] - results["C1"]["speed_s"]
            ok = np.isfinite(dv)
            row["speed_vs_C1_rms_cs_s"] = r3(np.sqrt(np.mean(dv[ok] ** 2))) if ok.any() else None
        out[c] = row
    return out


def size_summary(fe: dict, res: dict) -> dict:
    """Car-size track vs. the boxes, and the registration's zoom between reviewer boxes: the
    zoom-propagated size of each (re-)init box at the next one, against the reviewer's box there
    and CSRT's box one frame before (what CSRT had made of the zoom)."""
    t, csrt = fe["t"], fe["csrt_boxes"]
    size, box, lz = res["size_px"], res["box_size_px"], res["log_zoom"]
    ok = np.isfinite(size) & np.isfinite(box)
    anchors = [fe["init_frame"], *np.flatnonzero(fe["reinit"]).tolist()]
    pairs = []
    for a, b in zip(anchors[:-1], anchors[1:], strict=True):
        s_a = float(np.sqrt(csrt[a, 2] * csrt[a, 3]))
        steps = lz[a + 1 : b + 1]
        prop = s_a * float(np.exp(np.nansum(steps)))
        s_b = float(np.sqrt(csrt[b, 2] * csrt[b, 3]))
        prev = csrt[b - 1]
        s_prev = float(np.sqrt(prev[2] * prev[3])) if np.all(np.isfinite(prev)) else math.nan
        pairs.append(
            {
                "from": int(a),
                "to": int(b),
                "seconds": r3(t[b] - t[a]),
                "box_from_px": r3(s_a),
                "zoom_propagated_px": r3(prop),
                "reviewer_box_px": r3(s_b),
                "reviewer_vs_propagated": r3(s_b / prop),
                "csrt_before_px": r3(s_prev) if s_prev > 0 else None,
                "reviewer_vs_csrt": r3(s_b / s_prev) if s_prev > 0 else None,
                "track_px": r3(size[b]),
            }
        )
    d = np.abs(np.log(size[ok] / box[ok]))
    return {
        "track_vs_box_median_abs_log": r3(np.median(d)) if ok.any() else None,
        "track_vs_box_p95_abs_log": r3(np.percentile(d, 95)) if ok.any() else None,
        "size_px": {"min": r3(np.nanmin(size)), "max": r3(np.nanmax(size))},
        "reinit_pairs": pairs,
    }


def keyframe_summary(fe: dict) -> dict:
    """C2's keyframes (frames with a C3 anchor attempt), the motion across each keyframe link
    (zoom at the frame centre, rotation) and the frame -> keyframe registration quality."""
    size = tuple(int(v) for v in fe["frame_size"])
    keys = [0, *np.flatnonzero(~np.isnan(fe["anchor_rms_px"])).tolist()]  # inf = anchor failed
    centre = (size[0] / 2, size[1] / 2)
    links = []
    for a, b in zip(keys[:-1], keys[1:], strict=True):
        M = np.linalg.solve(fe["H_C1"][b], fe["H_C1"][a])  # H_{b<-a}, frame-to-frame chain
        M = M / M[2, 2]
        links.append(
            {
                "frames": int(b - a),
                "zoom": local_scale(M, centre),
                "rotation_deg": describe(M, size)["rotation_deg"],
            }
        )
    ratio, valid = fe["q_c2_inlier_ratio"][1:], fe["q_c2_valid"][1:]
    zoom = np.array([abs(math.log(x["zoom"])) for x in links]) if links else np.array([])
    rot = np.array([abs(x["rotation_deg"]) for x in links]) if links else np.array([])
    return {
        "keyframes": len(keys),
        "frames_per_keyframe_median": r3(np.median([x["frames"] for x in links]))
        if links
        else None,
        "link_zoom_abs_log_max": r3(zoom.max()) if len(zoom) else None,
        "link_rotation_deg_max": r3(rot.max()) if len(rot) else None,
        "c2_inlier_ratio_median": pct(ratio, 50),
        "c2_inlier_ratio_p10": pct(ratio, 10),
        "c2_links_below_0_5": int(np.sum(ratio < 0.5)),
        "c2_invalid": int(np.sum(valid == 0)),
        "frames": int(len(ratio)),
    }


def speed_timeline_local(t, res: dict, kmh: float) -> list[dict]:
    rows = []
    for s in np.arange(0, t[-1] + 1e-9, 1.0):
        i = int(np.argmin(np.abs(t - s)))
        v = res["speed_s"][i]
        if np.isfinite(v):
            kv = round(v * kmh) if kmh is not None else None
            rows.append({"t_s": round(float(s), 1), "cs_s": round(float(v), 2), "kmh": kv})
    return rows


def event_speeds(events: list[dict], t, frame0: dict, local: dict, kmh0, kmh_cs) -> list[dict]:
    """Median speed (RTS) inside each annotated event, frame 0 (C2, px_ref/s) vs local (C1, car
    sizes/s), and as uncalibrated ~km/h when those are on (task B-4); plus
    the stretch before the first event, over measured frames only (a filter restart's first frame
    has no velocity yet); and the share of the event's frames each has measured."""
    n = len(t)
    spans = []
    if events:
        first = min(int(e["start_frame"]) for e in events)
        spans.append(("before", "before the first event", 0, first - 1))
    spans += [
        (e["event_id"], e["type"], int(e["start_frame"]), int(e["end_frame"])) for e in events
    ]
    m_loc = local["filter"].status == MEASURED
    m_f0 = frame0["filter"].status == MEASURED
    rows = []
    for eid, kind, a, b in spans:
        sl = slice(max(a, 0), min(b, n - 1) + 1)
        loc = local["speed_s"][sl][m_loc[sl]]
        f0 = frame0["speed_s"][sl][m_f0[sl]]
        loc, f0 = loc[np.isfinite(loc)], f0[np.isfinite(f0)]
        rows.append(
            {
                "event": eid,
                "type": kind,
                "frames": f"{a}-{b}",
                "local_measured_fraction": r3(m_loc[sl].mean()) if b >= a else None,
                "local_cs_s_median": r3(np.median(loc)) if len(loc) else None,
                "local_cs_s_min": r3(loc.min()) if len(loc) else None,
                "frame0_px_s_median": r3(np.median(f0)) if len(f0) else None,
                "local_kmh_median": r3(np.median(loc) * kmh_cs)
                if len(loc) and kmh_cs is not None
                else None,
                "local_kmh_min": r3(loc.min() * kmh_cs)
                if len(loc) and kmh_cs is not None
                else None,
                "frame0_measured_fraction": r3(m_f0[sl].mean()) if b >= a else None,
                "frame0_kmh_median": r3(np.median(f0) * kmh0)
                if len(f0) and kmh0 is not None
                else None,
                "frame0_restarts": int(np.sum(frame0["filter"].status[sl] == INIT)),
            }
        )
    return rows


def plot_local(t, results, cands, grey_spans, kmh: float, reviewed, title: str, path: Path):
    """Speed per local condition (car sizes / s, ~km/h) and the car-size track; ``reviewed``
    marks the frames with a reviewer's (re-)init box."""
    order = ("C1", "C2", "C0")
    fig, axes = plt.subplots(
        len(order) + 1,
        1,
        figsize=(11, 2.4 * (len(order) + 1)),
        sharex=True,
        facecolor=SURFACE,
        gridspec_kw={"hspace": 0.5},
    )
    top = max(
        np.nanmax(results[c]["speed_s"]) for c in order if np.isfinite(results[c]["speed_s"]).any()
    )
    for ax, c in zip(axes, order, strict=False):
        r, col = results[c], CONDITION_COLOURS[c]
        for k, (a, b) in enumerate(grey_spans):
            ax.axvspan(
                a, b, color=GRID, alpha=0.9, lw=0, label="car not measured" if k == 0 else None
            )
        for k, x in enumerate(cands[c]["smoothed"]):
            ax.axvspan(
                x.start_s,
                x.end_s,
                color=CRITICAL,
                alpha=0.18,
                lw=0,
                label="stop candidate (smoothed)" if k == 0 else None,
            )
        ax.plot(
            t, r["raw_speed"], ".", ms=2, color=MUTED, alpha=0.6, label="raw (consecutive frames)"
        )
        ax.plot(t, r["speed_f"], color=col, lw=1, alpha=0.45, label="filtered (causal)")
        measured = r["filter"].valid
        ax.plot(t, r["speed_s"], color=col, lw=1, ls="--", alpha=0.6, label="RTS, prediction only")
        ax.plot(t, np.where(measured, r["speed_s"], np.nan), color=col, lw=2, label="RTS-smoothed")
        ax.set_title(LOCAL_NAMES[c], loc="left", color=INK, fontsize=10)
        ax.set_ylim(0, top * 1.25)
        style_axes(ax, "car sizes / s")
        if kmh is not None:
            sec = ax.secondary_yaxis("right", functions=(lambda v: v * kmh, lambda v: v / kmh))
            sec.tick_params(colors=MUTED, labelsize=8)
            sec.set_ylabel("≈ km/h (uncalibrated)", color=MUTED, fontsize=8)
            sec.spines["right"].set_color(GRID)
    ax = axes[-1]
    r = results["C1"]
    size, sd = r["size_px"], r["size_log_std"]
    ax.fill_between(t, size * np.exp(-sd), size * np.exp(sd), color=INK_2, alpha=0.15, lw=0)
    ax.plot(t, size, color=INK, lw=1.6, label="car-size track (±1σ)")
    ax.plot(t, r["box_size_px"], ".", ms=2.5, color=MUTED, label="tracked box sqrt(w h)")
    fe_re = np.flatnonzero(np.isfinite(r["box_size_px"]) & reviewed)
    if len(fe_re):
        ax.plot(t[fe_re], r["box_size_px"][fe_re], "o", ms=5, color=CRITICAL, label="reviewer box")
    ax.set_yscale("log")
    ax.set_title("Car size in each frame's px (zoom-aware)", loc="left", color=INK, fontsize=10)
    ax.legend(loc="upper left", frameon=False, fontsize=7, labelcolor=INK_2, ncol=3)
    style_axes(ax, "px")
    axes[0].legend(loc="upper right", frameon=False, fontsize=7, labelcolor=INK_2, ncol=5)
    axes[0].text(0.0, 1.35, title, transform=axes[0].transAxes, color=INK, fontsize=11)
    axes[-1].set_xlabel("time (s)", color=INK_2, fontsize=9)
    axes[-1].set_xlim(t[0], t[-1])
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def plot_compare(t, fe, frame0, local, cands, kmh0, kmh_cs, grey_spans, events, title, path):
    """~km/h of the core frame-0 (C2) and local (C1) trajectories on one axis, with annotated
    events; below, what the chain into frame 0 does (scale and rotation of H_{0<-t}, C2)."""
    fig, (ax, ax2) = plt.subplots(
        2,
        1,
        figsize=(11, 6.4),
        sharex=True,
        facecolor=SURFACE,
        gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.35},
    )
    for k, (a, b) in enumerate(grey_spans):
        ax.axvspan(a, b, color=GRID, alpha=0.9, lw=0, label="car not measured" if k == 0 else None)
    for k, x in enumerate(cands["C1"]["smoothed"]):
        ax.axvspan(
            x.start_s,
            x.end_s,
            color=CRITICAL,
            alpha=0.15,
            lw=0,
            label="local stop candidate" if k == 0 else None,
        )
    v_loc = local["speed_s"] * kmh_cs
    v0 = np.where(frame0["filter"].status == MEASURED, frame0["speed_s"] * kmh0, np.nan)
    col = CONDITION_COLOURS["C1"]
    ax.plot(t, local["raw_speed"] * kmh_cs, ".", ms=2, color=MUTED, alpha=0.6, label="local raw")
    ax.plot(t, v0, color=CONDITION_COLOURS["C2"], lw=1.4, alpha=0.8, label="frame 0 (C2, RTS)")
    ax.plot(t, v_loc, color=col, lw=1, ls="--", alpha=0.6, label="local, prediction only")
    ax.plot(
        t,
        np.where(local["filter"].valid, v_loc, np.nan),
        color=col,
        lw=2.2,
        label="local (C1, RTS)",
    )
    top = np.nanmax(v_loc) * 1.35 if np.isfinite(v_loc).any() else 1.0
    ax.set_ylim(0, top)
    for e in events:
        if e["type"] == "accident_merged":
            continue
        a, b = float(e["start_s"]), float(e["end_s"])
        ax.axvline(a, color=INK_2, lw=0.8, ls=":")
        ax.text(
            a,
            top * 0.97,
            f" {e['event_id']} {e['type']}",
            rotation=90,
            va="top",
            fontsize=7,
            color=INK_2,
        )
        ax.plot([a, b], [top * 0.99] * 2, color=INK_2, lw=2, solid_capstyle="butt")
    style_axes(ax, "≈ km/h (RTS, uncalibrated)")
    ax.legend(
        loc="upper right",
        frameon=False,
        fontsize=7,
        labelcolor=INK_2,
        ncol=5,
        bbox_to_anchor=(1.0, 1.12),
    )
    ax.set_title(title, loc="left", color=INK, fontsize=10, pad=22)
    size = tuple(int(v) for v in fe["frame_size"])
    d = [describe(H, size) if np.all(np.isfinite(H)) else None for H in fe["H_C2"]]
    sc = np.array([x["scale"] if x else np.nan for x in d])
    rot = np.array([x["rotation_deg"] if x else np.nan for x in d])
    ax2.plot(t, sc, color=INK, lw=1.4, label="scale")
    ax2.set_yscale("log")
    style_axes(ax2, "H_{0<-t} scale")
    ax3 = ax2.twinx()
    ax3.plot(t, rot, color=CONDITION_COLOURS["C3"], lw=1.2, label="rotation (deg)")
    ax3.tick_params(colors=MUTED, labelsize=8)
    ax3.set_ylabel("rotation (deg)", color=MUTED, fontsize=8)
    for side in ("top", "left", "bottom"):
        ax3.spines[side].set_visible(False)
    ax3.spines["right"].set_color(GRID)
    ax2.set_title(
        "Chain into frame 0 (C2): what the frame-0 speeds rest on",
        loc="left",
        color=INK,
        fontsize=9,
    )
    ax2.set_xlabel("time (s)", color=INK_2, fontsize=9)
    ax2.set_xlim(t[0], t[-1])
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def write_local_report(path: Path, s: dict, naive: dict | None) -> None:
    loc, kal, sz = s["local"], s["local"]["kalman"], s["local"]["size"]
    if s["reference"] == "local":
        role = "**Core result for this shot** (`reference: local`)."
    else:
        role = "Comparison only: this shot's core result is in frame-0 px (`reference: frame0`)."
    lines = [
        f"# Local reference: {s['shot']} ({s['video']})",
        "",
        role
        + " Each frame is its own reference: the ground point of frame t-1 is mapped into frame t "
        "with the frame-to-frame homography H_{t<-t-1}, so displacements are measured in frame "
        "t's pixels and divided by the car's size there (sqrt(w h) of its box). Speeds in car "
        + "sizes / s; "
        + kmh_note(loc["kmh_per_cs"], loc["car_size_m"], "m car size")
        + " "
        + "Nothing is mapped into frame 0.",
        "",
        "## Kalman parameters",
        f"Constant-velocity Kalman + RTS on a locally re-based track (state re-based into each "
        f"frame through the step's Jacobian). q and R from `{kal['tuning']}` (M-auto) divided by "
        f"the synthetic dev car's size^2 ({kal['synthetic_car_size_px']} px): R = "
        f"{g3(kal['r_cs2'])} car sizes^2 (sigma {math.sqrt(kal['r_cs2']):.3f}); q = "
        + ", ".join(f"{c} {g3(q)}" for c, q in kal["q"].items() if c in LOCAL)
        + " car sizes^2/s^3. Residuals imply R ~ "
        + ", ".join(f"{c} {loc['conditions'][c]['r_empirical_cs2']}" for c in LOCAL)
        + " (MAD of measurement - RTS); mean NIS (2 if consistent): "
        + ", ".join(f"{c} {loc['conditions'][c]['nis_mean']}" for c in LOCAL)
        + ".",
        "",
        "## Car size",
        f"Track = Kalman + RTS on log size: the frame-to-frame zoom at the car as the process, "
        f"tracked boxes (log-std {loc['size_params']['box_std']}) and reviewer boxes "
        f"({loc['size_params']['reinit_box_std']}) as measurements, zoom error "
        f"{loc['size_params']['zoom_std']} per frame. Track vs box: median |log ratio| "
        f"{sz['track_vs_box_median_abs_log']}, p95 {sz['track_vs_box_p95_abs_log']}; "
        f"size {sz['size_px']['min']}-{sz['size_px']['max']} px.",
    ]
    pairs = loc["size"]["reinit_pairs"]
    if pairs:
        lines += [
            "",
            "Between reviewer boxes: the earlier box carried by the registration's zoom alone, "
            "against the reviewer's next box and CSRT's box one frame before it.",
            "",
            "| from -> to | s | box from | zoom-propagated | reviewer | reviewer / propagated | "
            "CSRT before | reviewer / CSRT |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for p in pairs:
            lines.append(
                f"| {p['from']} -> {p['to']} | {p['seconds']} | {p['box_from_px']} | "
                f"{p['zoom_propagated_px']} | {p['reviewer_box_px']} | "
                f"{p['reviewer_vs_propagated']} | {p['csrt_before_px']} | {p['reviewer_vs_csrt']} |"
            )
    kf = loc["keyframes"]
    lines += [
        "",
        "## Keyframes (C2)",
        f"{kf['keyframes']} keyframes (median {kf['frames_per_keyframe_median']} frames apart; "
        f"largest link zoom |log| {kf['link_zoom_abs_log_max']}, rotation "
        f"{kf['link_rotation_deg_max']} deg). Frame -> keyframe registration: inlier ratio median "
        f"{kf['c2_inlier_ratio_median']} (p10 {kf['c2_inlier_ratio_p10']}), "
        f"{kf['c2_links_below_0_5']} of {kf['frames']} frames below 0.5, {kf['c2_invalid']} "
        "invalid (any quality check failed; C2 then falls back to the C1 prediction).",
        "",
        "## Conditions",
        "| condition | valid frames | segments | gated | speed median / min / max (car sizes/s) | "
        + ("~km/h median / min / max (uncalibrated) | " if loc["kmh_per_cs"] else "")
        + "speed vs C1 RMS (car sizes/s) |",
        "|---|---|---|---|---|---|" + ("---|" if loc["kmh_per_cs"] else ""),
    ]
    for c in LOCAL:
        r = loc["conditions"][c]
        sp, kh = r.get("speed_cs_s", {}), r.get("speed_kmh") or {}
        kmh_cell = (
            f"{kh.get('median')} / {kh.get('min')} / {kh.get('max')} | "
            if loc["kmh_per_cs"]
            else ""
        )
        lines.append(
            f"| {LOCAL_NAMES[c]} | {r['valid_frames']} | {r['segments']} | {r['gated_frames']} | "
            f"{sp.get('median')} / {sp.get('min')} / {sp.get('max')} | {kmh_cell}"
            f"{r.get('speed_vs_C1_rms_cs_s', '-')} |"
        )
    lines += [
        "",
        "## Speed profile (C1, RTS-smoothed)",
        ", ".join(f"{r['t_s']:.0f} s {r['kmh']}" for r in loc["speed_timeline"])
        + " km/h (uncalibrated)."
        if loc["kmh_per_cs"]
        else ", ".join(f"{r['t_s']:.0f} s {r['cs_s']}" for r in loc["speed_timeline"])
        + " car sizes/s.",
    ]
    if loc["events"]:
        lines += [
            "",
            "## Against the annotated events",
            "Median RTS speed inside each event (draft annotation), over frames with a measurement "
            "that passed the gate. Frame 0 restarts: segments the frame-0 filter had to restart "
            "there (its gate rejects the degenerate frame-0 positions).",
            "",
            "| event | type | frames | local measured | "
            + (
                "local ~km/h median / min (uncalibrated) | frame 0 measured | "
                "frame 0 ~km/h median (uncalibrated) | frame 0 restarts |"
                if loc["kmh_per_cs"]
                else "local car sizes/s median / min | frame 0 measured | "
                "frame 0 px_ref/s median | frame 0 restarts |"
            ),
            "|---|---|---|---|---|---|---|---|",
        ]
        for e in loc["events"]:
            km = loc["kmh_per_cs"]
            lo = (e["local_kmh_median"], e["local_kmh_min"]) if km else (
                e.get("local_cs_s_median"), e.get("local_cs_s_min"))  # fmt: skip
            f0 = e["frame0_kmh_median"] if km else e.get("frame0_px_s_median")
            lines.append(
                f"| {e['event']} | {e['type']} | {e['frames']} | {e['local_measured_fraction']} | "
                f"{lo[0]} / {lo[1]} | {e['frame0_measured_fraction']} | {f0} | "
                f"{e['frame0_restarts']} |"
            )
    lines += ["", "## Stop candidates (car sizes / s)"]
    for label, summ in (("Guarded", s), ("Naive (every CSRT success measured)", naive)):
        if summ is None:
            continue
        lines.append(f"**{label}:**")
        for c in LOCAL:
            cs = summ["local"]["stops"][c]
            if not cs["smoothed"] and not cs["filtered"]:
                lines.append(f"- {c}: none")
                continue
            for traj in ("filtered", "smoothed"):
                for x in cs[traj]:
                    g = x["background_check"]
                    lines.append(
                        f"- {c} {traj}: {x['start_s']:.2f}-{x['end_s']:.2f} s, v_min "
                        f"{x['v_min_cs_s']} vs v_ref {x['v_ref_cs_s']} car sizes/s; box at edge "
                        f"{g['edge_at_start']}, colour dist. {g['appearance_median']}, empty-scene "
                        f"NCC {g['background_ncc']} -> **{g['verdict']}**"
                    )
        lines.append("")
    lines += [
        "## Caveats",
        "- One box size per frame: an axis-aligned box of a car heading diagonally is up to ~1.5x "
        "larger than one heading along an image axis, so speeds read lower there.",
        "- Oblique view: motion towards / away from the camera is foreshortened more than the "
        "car's size, so those speeds read low (braking into a bend heading down the image).",
        "- km/h use one assumed car size in metres, not a calibration; treat them as +-30 %."
        if loc["kmh_per_cs"]
        else "- No km/h: speeds stay in car sizes / s (no metric calibration).",
        "",
        "## Files",
        "speed_curves.png (local speeds + car-size track), speed_frame0_vs_local.png, "
        "trajectory_<C>.csv, stops.json, summary.json; naive/ without the guards.",
    ]
    path.write_text("\n".join(lines) + "\n")


def local_candidate_rows(cands, guards, first_id: int = 0) -> list[dict]:
    rows = []
    for i, x in enumerate(cands, start=first_id):
        rows.append(
            {
                "id": i,
                "start_s": round(x.start_s, 3),
                "peak_s": round(x.peak_s, 3),
                "end_s": round(x.end_s, 3),
                "v_ref_cs_s": round(x.v_ref, 3),
                "v_min_cs_s": round(x.v_min, 4),
                "score": round(x.score, 3),
                "quality_valid_fraction": round(x.q_v, 3),
                "background_check": guards[i - first_id],
            }
        )
    return rows


# ---------------------------------------------------------------- main


def back_end(fe, kcfg, r, qs, stop_p, rc, monitor, video, kmh, loc, how, zones=()):
    """Frame-0 and local back ends, guarded and naive, with background checks of every stop
    candidate. ``loc``: local-reference settings {r, q, cfg, car_size_m, kmh}; ``how``: the
    ground-point proxy (``reference.ground_point``); ``zones``: stop-exclusion zones (task D-1),
    tested on each mode's smoothed C2 position and applied to every condition."""
    t = fe["t"]
    out = {}
    for mode in ("guarded", "naive"):
        results = condition_results(fe, kcfg, r, qs, naive=mode == "naive", how=how)
        tables = {c: trajectory_px(t, results[c]) for c in ALL}
        in_zone = zone_frames(results, zones)
        out[mode] = {
            "results": results,
            "tables": tables,
            "in_zone": in_zone,
            "cands": {c: stop_candidates(tables[c], stop_p, in_zone) for c in ALL},
            "conditions": condition_summary(t, results, tables, kmh),
            "speed_timeline": speed_timeline(t, results["C2"], kmh),
        }
        naive = mode == "naive"
        lres = local_results(fe, kcfg, loc["r"], loc["q"], loc["cfg"], naive=naive, how=how)
        size_m = loc["car_size_m"] if loc["car_size_m"] is not None else np.nan
        ltables = {c: trajectory_local(t, lres[c], size_m) for c in LOCAL}
        out[mode]["local"] = {
            "results": lres,
            "tables": ltables,
            "cands": {c: stop_candidates(ltables[c], stop_p, in_zone) for c in LOCAL},
            "conditions": local_condition_summary(lres, loc["kmh"]),
            "speed_timeline": speed_timeline_local(t, lres["C1"], loc["kmh"]),
        }
    # background check of every candidate, in one pass over the video
    items, where = [], []
    for mode in out:
        boxes = fe["naive_boxes"] if mode == "naive" else fe["boxes"]
        for c in ALL:
            for traj, lst in out[mode]["cands"][c].items():
                for x in lst:
                    items.append((x, boxes))
                    where.append((mode, c, traj))
    checks = check_candidates(items, fe, video, rc["stop_guard"], monitor)
    for mode in out:
        out[mode]["stops"] = {c: {traj: [] for traj in TRAJECTORIES} for c in ALL}
    for (x, _), (mode, c, traj), g in zip(items, where, checks, strict=True):
        rows = out[mode]["stops"][c][traj]
        rows.extend(candidate_rows([x], [g], first_id=len(rows)))
    # local candidates: the empty scene through the frame-to-frame chain, nearby frames only
    items, where = [], []
    for mode in out:
        boxes = fe["naive_boxes"] if mode == "naive" else fe["boxes"]
        for c in LOCAL:
            for traj, lst in out[mode]["local"]["cands"][c].items():
                for x in lst:
                    items.append((x, boxes))
                    where.append((mode, c, traj))
    checks = check_candidates(
        items,
        fe,
        video,
        rc["stop_guard"],
        monitor,
        chain="C1",
        max_chain_frames=loc["cfg"]["background_max_chain_frames"],
    )
    for mode in out:
        out[mode]["local"]["stops"] = {c: {traj: [] for traj in TRAJECTORIES} for c in LOCAL}
    for (x, _), (mode, c, traj), g in zip(items, where, checks, strict=True):
        rows = out[mode]["local"]["stops"][c][traj]
        rows.extend(local_candidate_rows([x], [g], first_id=len(rows)))
    return out


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    ap.add_argument("--shot", default="shot01", help="entry of real_shots in the config")
    ap.add_argument("--reuse", action="store_true", help="reuse the cached front end if unchanged")
    ap.add_argument(
        "--on-event",
        choices=("continue", "stop"),
        default="continue",
        help="stop = end the run at the first flagged frame while tracking (for review)",
    )
    ap.add_argument("--max-frames", type=int, default=None, help="stop early (quick test)")
    ap.add_argument("--no-video", action="store_true", help="skip review.mp4")
    ap.add_argument(
        "--no-clips", action="store_true", help="candidate packages without clip.mp4 (task D-2)"
    )
    ap.add_argument(
        "--test-shot",
        action="store_true",
        help="the video is a test shot (configs/splits.yaml) and the parameters are frozen; "
        "the run is logged in data/test_runs.csv",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    runinfo.configure(cfg, config_path=args.config, args=args)
    rc, shot = cfg["real"], cfg["real_shots"][args.shot]
    try:  # task 0-7: a test shot only with frozen parameters, and every such run logged
        registry_shot = use_shot(load_shots(), shot["video"], "evaluate", "run_real_shot", cfg,
                                 allow_test=args.test_shot)  # fmt: skip
    except ShotRegistryError as e:
        raise SystemExit(f"real_shots.{args.shot}: {e}") from None
    if shot.get("init_box") is None or shot.get("init_frame") is None:
        cfg_arg = f"--config {args.config} " if args.config else ""
        raise SystemExit(
            f"real_shots.{args.shot}: init_frame / init_box are empty (a draft without a target). "
            f"Draw the box first: python scripts/pick_box.py {cfg_arg}--shot {args.shot} --write"
        )
    video = resolve(shot["video"])
    info = probe(video)
    n = info.frame_count
    if shot.get("end_frame") is not None:
        n = min(n, int(shot["end_frame"]) + 1)
    n = min(n, args.max_frames or n)
    # task A-2: the shot's single-shot segments (configs/splits.yaml); frames after the last are
    # not run, and Stage A also masks the shot's overlay_mask (with any overlay_boxes)
    segments = shot_segments(registry_shot, n)
    n = segments[-1][1] + 1
    overlay = None if registry_shot is None else registry_shot.overlay
    target = {
        "init_frame": int(shot["init_frame"]),
        "init_box": [float(v) for v in shot["init_box"]],
        "reinit_boxes": parse_boxes(shot.get("reinit_boxes")),
        "overlay_boxes": [list(map(float, b)) for b in shot.get("overlay_boxes") or []],
        "hidden_spans": [[int(x) for x in sp] for sp in shot.get("hidden_spans") or []],
        "segments": [list(sg) for sg in segments],
        "overlay_mask": None if overlay is None else overlay.spec(),
    }
    stop_mode = args.on_event == "stop"  # partial run: keep it apart from the full one
    out = resolve(cfg["paths"]["outputs"]) / "real" / (args.shot + ("_stop" if stop_mode else ""))
    (out / "naive").mkdir(parents=True, exist_ok=True)

    reg = deep_merge(cfg["registration"], shot.get("registration"))  # per-shot overrides
    kcfg = cfg["tracking"]["kalman"]
    tuning_path = rc["kalman"]["tuning"]
    tuning = json.loads(resolve(tuning_path).read_text())
    car_len = float(shot.get("car_length_px", rc["kalman"]["car_length_px"]))
    r, qs, k2 = scaled_kalman(
        tuning, car_len, rc["kalman"]["synthetic_car_length_px"], rc["kalman"].get("q_from")
    )
    try:  # tasks C-2 / C-3: R from repeated annotations, q tuned on real dev shots (car sizes)
        kal_ov = kalman_overrides(rc)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    init_size_px = float(np.sqrt(shot["init_box"][2] * shot["init_box"][3]))
    r, qs = apply_overrides(r, qs, init_size_px, kal_ov)
    try:  # task C-6: real_shots.<shot>.monitor / .reacquire override the global settings
        mon_cfg, reacq_cfg = shot_tracker_settings(rc, shot, args.shot)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    monitor = MonitorParams.from_config(mon_cfg)
    guide = GuideParams.from_config(rc.get("tracker"))
    reacquire = ReacquireParams.from_config(reacq_cfg)
    gate = params(kcfg, qs["C2"], r)
    stop_p = StopRuleParams.from_config(cfg["stop_rule"])
    px_per_m = shot.get("approx_px_per_m", rc["approx_px_per_m"])  # null = scale unknown
    px_per_m = None if px_per_m is None else float(px_per_m)
    show_kmh = bool(rc.get("uncalibrated_kmh", False))  # task B-4: off without a calibration
    kmh = 3.6 / px_per_m if px_per_m is not None and show_kmh else None
    reference = shot.get("reference", "frame0")
    if reference not in ("frame0", "local"):
        raise SystemExit(f"real_shots.{args.shot}.reference: frame0 or local, not {reference!r}")
    lc = rc["local"]
    car_size_m = shot.get("car_size_m", lc["car_size_m"])  # null = car size in m unknown
    car_size_m = None if car_size_m is None else float(car_size_m)
    lr, lq = local_kalman(tuning, lc["synthetic_car_size_px"], rc["kalman"].get("q_from"))
    if kal_ov["r_cs2"] is not None:  # the local reference measures in car sizes already
        lr = float(kal_ov["r_cs2"])
    if kal_ov["q_cs"] is not None:
        lq = {c: float(kal_ov["q_cs"].get(c, kal_ov["q_cs"].get("C2"))) for c in lq}
    loc_kmh = 3.6 * car_size_m if car_size_m is not None and show_kmh else None
    loc = {"r": lr, "q": lq, "cfg": lc, "car_size_m": car_size_m, "kmh": loc_kmh}
    (out / "local" / "naive").mkdir(parents=True, exist_ok=True)

    fe = front_end(video, out, n, info.fps, target, reg, monitor, gate, args, guide, reacquire)
    t, n_done = fe["t"], len(fe["t"])
    if fe["stopped_at"] >= 0:
        i = fe["stopped_at"]
        kinds = [k for k in EVENT_KINDS if fe[f"flag_{k}"][i]]
        snap = stop_snapshot(video, fe, i, out / f"stopped_at_{i}.jpg")
        print(
            f"\nSTOPPED at frame {i} (t={t[i]:.2f} s): {', '.join(kinds)}. See {snap.name}; if "
            f"the car is still in view, add a re-init box (scripts/pick_box.py --shot {args.shot} "
            f"--frame {i} --reinit --write) and run again, or use --on-event continue."
        )
    tracker_table(fe, fe["H_C2"]).round(4).to_csv(out / "tracker.csv", index=False)
    w = watched(fe["state"])
    ev = episodes(t, {k: fe[f"flag_{k}"] & w for k in EVENT_KINDS})
    pd.DataFrame(
        [{**{k: v for k, v in e.items() if k != "kinds"}, "kinds": e["kinds"]} for e in ev]
    ).to_csv(out / "events.csv", index=False)

    try:  # task D-1: real_shots.<shot>.stop_zones = a race-area YAML with stop_exclusion
        zones = load_stop_zones(shot.get("stop_zones"))
    except RaceAreaError as e:
        raise SystemExit(f"real_shots.{args.shot}.stop_zones: {e}") from None
    how = ground_point_setting(cfg)
    be = back_end(fe, kcfg, r, qs, stop_p, rc, monitor, video, kmh, loc, how, zones)
    for c in ALL:
        be["guarded"]["tables"][c].round(5).to_csv(out / f"trajectory_{c}.csv", index=False)
        be["naive"]["tables"][c].round(5).to_csv(out / "naive" / f"trajectory_{c}.csv", index=False)
    for mode, sub in (("guarded", out / "local"), ("naive", out / "local" / "naive")):
        for c in LOCAL:
            be[mode]["local"]["tables"][c].round(6).to_csv(sub / f"trajectory_{c}.csv", index=False)

    lost_spans = spans(t, (fe["state"] == LOST) & ~w)
    frame0 = next(iter_frames(video, stop=1))[2]
    lost_marks = []
    for f, why in zip(fe["lost_frames"], fe["lost_reasons"], strict=True):
        b = fe["csrt_boxes"][f]
        p = apply(fe["H_C2"][f], b[:2] + b[2:] / 2)[0]
        what = "left the view" if why == "at_border" else "CSRT failed"
        lost_marks.append((p[0], p[1], f"lost: {what} ({t[f]:.1f} s)"))
    shot_name = f"{args.shot}, {Path(shot['video']).name}"
    for mode, sub in (("guarded", out), ("naive", out / "naive")):
        b = be[mode]
        tag = (
            "guarded" if mode == "guarded" else "naive: every box CSRT calls a success is measured"
        )
        plot_speed(
            t,
            b["results"],
            b["cands"],
            lost_spans,
            kmh,
            f"Speed of the target in frame-0 pixels ({shot_name}; {tag}); grey = car out of view "
            "(guarded loss)",
            sub / "speed_curves.png",
        )
        plot_map(
            frame0,
            t,
            b["results"],
            lost_marks,
            f"Trajectory on frame 0, RTS-smoothed per condition ({tag}); white dots every 1 s",
            sub / "trajectory_frame0.png",
        )
    plot_diagnostics(fe, monitor, kcfg["gate_chi2"], out / "diagnostics.png")
    reviewed = fe["reinit"].copy()
    reviewed[fe["init_frame"]] = True
    for mode, sub in (("guarded", out / "local"), ("naive", out / "local" / "naive")):
        b = be[mode]["local"]
        plot_local(
            t,
            b["results"],
            b["cands"],
            lost_spans,
            loc["kmh"],
            reviewed,
            f"Speed of the target, each frame its own reference ({shot_name}; {mode}); "
            + (
                f"~km/h for a {car_size_m} m car size (uncalibrated)"
                if loc["kmh"] is not None
                else "car sizes / s"
            ),
            sub / "speed_curves.png",
        )
    events = load_events(shot.get("events"))
    if kmh is None or loc["kmh"] is None:  # the two references share no unit without a scale
        print("speed_frame0_vs_local.png skipped: the two references share no unit without km/h")
    else:
        plot_compare(
            t,
            fe,
            be["guarded"]["results"]["C2"],
            be["guarded"]["local"]["results"]["C1"],
            be["guarded"]["local"]["cands"],
            kmh,
            loc["kmh"],
            lost_spans,
            events,
            f"Frame-0 vs local reference ({shot_name}, guarded; uncalibrated ~km/h from "
            f"{px_per_m} px/m in frame 0 and a {car_size_m} m car size)"
            + ("; dotted: annotated events" if events else ""),
            out / "local" / "speed_frame0_vs_local.png",
        )

    summary = {
        "shot": args.shot,
        "video": shot["video"],
        "split": split_info(registry_shot),
        "shot_setup": shot_setup(registry_shot, segments, (info.width, info.height), True),
        "frames": n_done,
        "duration_s": float(t[-1] - t[0] + 1 / info.fps),
        "frame_size": [int(v) for v in fe["frame_size"]],
        "fps": info.fps,
        "target": {k: target[k] for k in ("init_frame", "init_box")},
        "approx_px_per_m": px_per_m,
        "kmh_per_px_s": kmh,  # null: no km/h (task B-4; real.uncalibrated_kmh)
        "runtime_front_end_s": r3(fe.get("runtime_s", np.nan)),
        "kalman": {
            "tuning": tuning_path,
            "car_length_px": car_len,
            "synthetic_car_length_px": rc["kalman"]["synthetic_car_length_px"],
            "k2": k2,
            "r_px2": r,
            "q": qs,
            "q_from": rc["kalman"].get("q_from") or {},
            "sources": kal_ov["sources"],  # tasks C-2 / C-3
        },
        "tracker": tracker_summary(fe),
        "events": ev,
        "registration": registration_summary(fe, kcfg),
    }
    if zones:  # recorded only when set, so shots without zones keep their summaries
        iz = be["guarded"]["in_zone"]
        summary["stop_zones"] = {
            "file": shot["stop_zones"],
            "zones": [{"name": z.name, "status": z.status} for z in zones],
            "frames_in_zone": int(iz.sum()),
            "unconfirmed": [z.name for z in zones if z.status != "confirmed"],
        }
    overrides = {k: shot[k] for k in ("monitor", "reacquire") if shot.get(k)}
    if overrides:  # recorded only when set, so shots without them keep their summaries
        summary["tracker_overrides"] = overrides | {
            "monitor_used": asdict(monitor),
            "reacquire_used": asdict(reacquire),
        }
    summaries = {}
    for mode, sub in (("guarded", out), ("naive", out / "naive")):
        b = be[mode]
        summaries[mode] = summary | {
            "mode": mode,
            "conditions": b["conditions"],
            "speed_timeline": b["speed_timeline"],
            "stops": b["stops"],
        }
        (sub / "summary.json").write_text(json.dumps(summaries[mode], indent=2))

    local_summaries = {}
    for mode, sub in (("guarded", out / "local"), ("naive", out / "local" / "naive")):
        b = be[mode]["local"]
        local_summaries[mode] = {
            k: summary[k] for k in ("shot", "video", "frames", "duration_s", "fps", "target")
        } | {
            "mode": mode,
            "reference": reference,
            "local": {
                "car_size_m": car_size_m,
                "kmh_per_cs": loc["kmh"],
                "kalman": {
                    "tuning": tuning_path,
                    "synthetic_car_size_px": lc["synthetic_car_size_px"],
                    "r_cs2": lr,
                    "q": lq,
                    "init_speed_std_cs_s": lc["init_speed_std_cs_s"],
                },
                "size_params": asdict(SizeParams.from_config(lc.get("size"))),
                "size": size_summary(fe, b["results"]["C1"]),
                "keyframes": keyframe_summary(fe),
                "registration_overrides": shot.get("registration") or {},
                "conditions": b["conditions"],
                "speed_timeline": b["speed_timeline"],
                "events": event_speeds(
                    events, t, be[mode]["results"]["C2"], b["results"]["C1"], kmh, loc["kmh"]
                ),
                "stops": b["stops"],
            },
        }
        (sub / "summary.json").write_text(json.dumps(local_summaries[mode], indent=2))
    write_local_report(
        out / "local" / "report.md", local_summaries["guarded"], local_summaries["naive"]
    )
    (out / "local" / "stops.json").write_text(
        json.dumps(
            {
                "shot": args.shot,
                "units": "car sizes / s (local reference: each frame's own pixels / car size)",
                "rule": asdict(stop_p),
                "guard": rc["stop_guard"]
                | {"chain": "C1", "max_chain_frames": lc["background_max_chain_frames"]},
                "guarded": be["guarded"]["local"]["stops"],
                "naive": be["naive"]["local"]["stops"],
            },
            indent=2,
        )
    )

    if reference == "local":
        core = be[LOCAL_CORE[0]]["local"]["stops"][LOCAL_CORE[1]][LOCAL_CORE[2]]
        package_cfg = "guarded / local C1 / RTS-smoothed"
    else:
        core = be[CORE[0]]["stops"][CORE[1]][CORE[2]]
        package_cfg = "guarded / C2 / RTS-smoothed"
    stops = {
        "shot": args.shot,
        "units": "px_ref/s (full-resolution pixels of frame 0 per second)",
        "rule": asdict(stop_p),
        "guard": rc["stop_guard"],
        "review_package": {
            "configuration": package_cfg,
            "candidates": [
                x | {"reviewer_label": None, "apparent_cause": x["background_check"]["verdict"]}
                for x in core
            ],
        },
        "guarded": be["guarded"]["stops"],
        "naive": be["naive"]["stops"],
    }
    if reference == "local":  # frame0 shots keep the file as before
        stops["reference"] = "local"
        stops["units"] = "review_package: car sizes / s (local); guarded / naive: px_ref/s"
        stops["local"] = {m: be[m]["local"]["stops"] for m in ("guarded", "naive")}
    (out / "stops.json").write_text(json.dumps(stops, indent=2))
    note = None
    if reference == "local":
        note = (
            "**Core result: local reference** (`reference: local`, see `local/report.md`). On "
            "this shot the chain into frame 0 degenerates, so the frame-0 trajectories, speeds "
            "and gating below are kept for comparison only and are not meaningful."
        )
    write_report(out / "report.md", summaries["guarded"], summaries["naive"], note)

    if reference == "local":
        res_v, cands_v, kmh_v = (
            be["guarded"]["local"]["results"],
            be["guarded"]["local"]["cands"],
            loc["kmh"],
        )
    else:
        res_v, cands_v, kmh_v = be["guarded"]["results"], be["guarded"]["cands"], kmh
    reviewer = Reviewer(
        fe,
        res_v,
        cands_v,
        kmh_v,
        rc["review_video_width"],
        tuple(int(v) for v in fe["frame_size"]),
        lost_spans,
        local=reference == "local",
    )
    render(video, n_done, fe, reviewer, out, make_video=not args.no_video)

    # task D-2: one review package per candidate of the configuration a reviewer receives
    cond = "C1" if reference == "local" else "C2"
    valid = registration_valid(fe) if has_quality(fe) else None
    items = make_items(
        args.shot,
        package_cfg,
        core,
        fe["t"][:n_done],
        "car sizes/s" if reference == "local" else "px_ref/s",
        invalid=None if valid is None else ~valid[cond][:n_done],
        flags={k: fe[f"flag_{k}"][:n_done] for k in EVENT_KINDS},
        in_zone=be["guarded"]["in_zone"],
    )
    table = make_package(
        out / "candidates", items, video, info.fps, reviewer.video_frame, n_done,
        clips=not args.no_clips,
    )  # fmt: skip
    print(f"candidate packages: {len(table)} in {out / 'candidates'}")

    tr = summary["tracker"]
    print(f"\nKalman: k^2 = {k2:.3f}, R = {r:.2f} px^2, q = {qs}")
    print(f"Tracker: {json.dumps({k: tr[k] for k in ('measured_frames', 'lost', 'reinits')})}")
    print(f"Flags while tracking: {tr['flag_frames_while_tracking']}")
    for mode in ("guarded", "naive"):
        n_c = {c: len(be[mode]["cands"][c]["smoothed"]) for c in ALL}
        print(f"Stop candidates ({mode}, smoothed): {n_c}")
    for mode in ("guarded", "naive"):
        n_c = {c: len(be[mode]["local"]["cands"][c]["smoothed"]) for c in LOCAL}
        print(f"Stop candidates (local, {mode}, smoothed): {n_c}")
    print(f"Core reference: {reference}")
    print(f"\nOutputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
