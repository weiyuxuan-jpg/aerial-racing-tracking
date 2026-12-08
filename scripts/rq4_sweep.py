"""RQ4 on synthetic shots: which conditions break which stage first, and do quality signals tell?

One difficulty factor at a time (``rq4.factors``: sensor noise, motion blur, zoom rate, camera
jitter, camera roll, occlusion under a bridge, a passing twin car), at increasing levels, on top
of the Stage C shots: the test shot (follow_car, ``seeds`` noise / jitter realisations per level)
and the development shot (follow_car_dev). Every shot is rendered in memory (lossless) with
exact ground truth and goes through the same code as Stage C and D (aerialrace.pipeline):

  front end   CSRT (re-init from ground truth when lost and visible: the reviewer's
              interventions) + C1 / C2 / C3 registration, with per-frame quality signals
  back end    Kalman + RTS per condition and source; q and R tuned once on the nominal dev shot
  Stage D     stop rule with the proposal's alpha / beta / T_d, and with a rule re-tuned on the
              dev shots of all levels (never on the test shots that are reported)

Per shot: tracker re-inits per minute (and switches to the rival), registration corner error
against the true H_{0<-t}, position / speed error (M-auto = CSRT box centre, M-GT = true ground
point = registration only), precision / recall / onset error, and per frame the signals a
deployed pipeline has without ground truth: RANSAC inlier ratio and residual of the
frame-to-frame (C1) and frame-to-keyframe (C2) fits, their quality flags, CSRT's success flag,
Kalman NIS and gating. Then
  * error vs. level per factor and condition, and the first level at which each stage breaks
    (``rq4.break_thresholds``);
  * whether the signals predict failures (``rq4.failure_labels``): per-frame ROC AUC of each
    signal for each failure (0.5 = chance), and the rank correlation of per-shot signal
    summaries with per-shot errors.

Outputs (outputs/rq4/; runs with --max-frames go to outputs/rq4_quick/):
  shots/<shot>/            front_end.npz, truth.npz, spec.json (cache; --reuse)
  shots.csv                every shot: role, factor, level, seed, runtime
  metrics.csv              per shot x source x condition x trajectory: Stage C errors
  stops.csv                per shot x rule x source x condition x trajectory: Stage D counts
  tracking.csv             per shot: tracker interventions, registration errors, signal summaries
  levels.csv               test shots pooled over seeds per factor x level (x source / condition)
  breakpoints.csv          first breaking level per factor and stage
  frames.csv.gz            per frame of every test shot: signals and failure labels
  signal_auc.csv           AUC per signal x failure (all test frames, and per factor)
  signal_spearman.csv      per-shot signal summaries vs. errors
  stop_rule_tuning.json    the re-tuned stop rule and its grid
  error_vs_level.png, stops_vs_level.png, signals_vs_level.png, signal_auc.png,
  signal_scatter.png, report.md, summary.json

Usage:  python scripts/rq4_sweep.py [--factors F ...] [--workers N] [--reuse] [--analyse-only]
                                    [--no-dev] [--max-frames N]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from scipy.stats import spearmanr
from tqdm import tqdm

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.evaluation.predictors import auc  # task E-3: shared with rq4_real.py
from aerialrace.events.stop_rule import StopRuleParams
from aerialrace.pipeline.stage_c import (
    ALL,
    QUALITY,
    SOURCES,
    breaks_for,
    invalid_fractions,
    measurements,
    params,
    registration_errors,
    run_condition,
    run_front_end,
    score,
    split_masks,
    tracker_jitter_r,
    trajectory_table,
    truth_from_sequence,
    tune,
)
from aerialrace.pipeline.stage_d import CORE, evaluate_shot, pooled
from aerialrace.reference.ground_point import setting as ground_point_setting
from aerialrace.registration.chains import CONDITIONS
from aerialrace.registration.homography import corner_error
from aerialrace.synthetic.difficulty import apply_factor, blur_length_px, resolve_scenario
from aerialrace.synthetic.generator import SyntheticSequence, load_background
from aerialrace.viz import (
    CONDITION_COLOURS,
    DIVERGING_MID,
    DIVERGING_NEG,
    DIVERGING_POS,
    INK,
    INK_2,
    MUTED,
    SERIES,
    SURFACE,
    style_axes,
)

FACTOR_NAMES = {
    "noise_sigma": "sensor noise σ (grey levels)",
    "blur_px": "motion blur (px at peak speed)",
    "zoom_rate": "zoom rate (ln zoom / s)",
    "jitter_scale": "camera jitter (× nominal)",
    "rotation_deg_s": "camera roll (deg / s)",
    "occlusion_s": "under a bridge (s)",
    "rival_offset_m": "twin car passing (m aside)",
}
# per-frame signals, oriented so that larger = worse (what a monitor would threshold)
SIGNALS = {
    "c1_outliers": "1 - inlier ratio, frame-to-frame (C1)",
    "c1_residual": "RANSAC residual, frame-to-frame (C1)",
    "c1_flagged": "quality flag, frame-to-frame (C1)",
    "c2_outliers": "1 - inlier ratio, frame-to-keyframe (C2)",
    "c2_residual": "RANSAC residual, frame-to-keyframe (C2)",
    "c2_flagged": "quality flag, frame-to-keyframe (C2)",
    "c2_correction": "keyframe correction size (C2)",
    "csrt_failed": "CSRT reports failure",
    "nis": "Kalman NIS (M-auto, C2)",
    "gated": "Kalman gate rejects (NIS > gate, M-auto, C2)",
}
LABELS = {
    "reg_step": "frame-to-frame fit off",
    "reg": "C2 registration off",
    "track": "tracker lost",
    "track_soon": "tracker lost within 0.5 s",
    "pos": "position off (M-auto C2)",
}
WARNING_S = 0.5  # early-warning horizon for "track_soon"
SHORT_LABELS = {
    "reg_step": "frame-to-frame\nfit off",
    "reg": "C2 registration\noff",
    "track": "tracker\nlost",
    "track_soon": "tracker lost\nwithin 0.5 s",
    "pos": "position off\n(M-auto C2)",
}


# ---------------------------------------------------------------- shot list


@dataclass
class Shot:
    id: str
    role: str  # "test" | "dev"
    seed: int  # realisation index k (scenario seed + k * seed_stride)
    scenario: dict


def level_label(factor: str, level, base: dict, fps: float) -> str:
    """Display value of a level; None shows the base scenario's own setting."""
    if level is not None:
        return f"{level:g}"
    if factor == "blur_px":
        return f"{blur_length_px(base, fps):.1f}"
    if factor == "rotation_deg_s":
        return f"{base['segments'][0].get('rot_deg_s', 0.0):g}"
    return "none"


def build_shots(cfg: dict, factors: list[str], with_dev: bool):
    """Unique shots and the (factor, level index, role, seed) -> shot id table."""
    syn, rq = cfg["synthetic"], cfg["rq4"]
    fps, px_per_m = syn["fps"], cfg["stage_c"]["world_px_per_m"]
    shots: dict[str, Shot] = {}
    grid = []
    for role, spec in rq["shots"].items():
        base = resolve_scenario(syn["scenarios"], spec["scenario"], fps, px_per_m)
        for factor in factors:
            for li, level in enumerate(rq["factors"][factor]):
                sc = apply_factor(
                    base,
                    factor,
                    level,
                    fps=fps,
                    px_per_m=px_per_m,
                    occlusion_start_s=spec.get("occlusion_start_s"),
                    rival_pass_s=spec.get("rival_pass_s"),
                )
                nominal = sc == base
                if role == "dev" and not (with_dev or nominal):
                    continue
                for k in spec["seeds"]:
                    tag = (
                        "nominal"
                        if nominal
                        else f"{factor}_{level_label(factor, level, base, fps)}"
                    )
                    sid = f"{role}_{tag}_s{k}"
                    seed = base.get("seed", 0) + k * rq["seed_stride"]
                    shots.setdefault(sid, Shot(sid, role, k, sc | {"seed": seed}))
                    grid.append(
                        {
                            "factor": factor,
                            "level_idx": li,
                            "level": level,
                            "level_label": level_label(factor, level, base, fps),
                            "role": role,
                            "seed": k,
                            "shot": sid,
                            "nominal": nominal,
                        }
                    )
    return shots, pd.DataFrame(grid)


# ---------------------------------------------------------------- front ends (parallel)

_WORKER: dict = {}


def _init_worker(config_path) -> None:
    cv2.setNumThreads(1)  # one shot per process; avoid oversubscribing the cores
    cfg = load_config(config_path)
    _WORKER["cfg"] = cfg
    _WORKER["bg"] = load_background(cfg["synthetic"]["background"])


def settings(cfg: dict, max_frames) -> dict:
    """Everything besides the scenario that a cached front end depends on."""
    reg = cfg["registration"] | cfg["stage_c"]["registration"]
    for key in ("direct_valid", "quality_valid"):  # null = same as direct / quality, the setting
        if reg.get(key, "unset") is None:  # before it existed: caches made then still match
            reg = {k: v for k, v in reg.items() if k != key}
    return {
        "registration": reg,
        "tracking": {k: v for k, v in cfg["tracking"].items() if k != "kalman"},
        "frame_size": cfg["synthetic"]["frame_size"],
        "fps": cfg["synthetic"]["fps"],
        "max_frames": max_frames,
    }


def run_shot(sid: str, scenario: dict, out_dir: str, max_frames) -> dict:
    cfg, bg = _WORKER["cfg"], _WORKER["bg"]
    syn, st = cfg["synthetic"], settings(cfg, max_frames)
    t0 = time.perf_counter()
    seq = SyntheticSequence(
        bg,
        scenario,
        syn["frame_size"],
        syn["fps"],
        centre_line=syn.get("track_centre_line"),
        stop_alpha=cfg["stop_rule"]["alpha"],
    )
    truth = truth_from_sequence(seq)
    n = min(seq.n_frames, max_frames or seq.n_frames)
    frames = ((f.idx, f.t, f.image) for f in map(seq.render, range(n)))
    fe = run_front_end(
        frames, truth, st["registration"], cfg["tracking"], seq.fps, n, progress=False
    )
    fe["runtime_s"] = time.perf_counter() - t0
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "front_end.npz", **fe)
    keep = {k: v for k, v in truth.items() if k != "stops" and v is not None}
    np.savez_compressed(out / "truth.npz", **keep, stops_json=json.dumps(truth["stops"]))
    (out / "spec.json").write_text(json.dumps({"scenario": scenario, **st}, indent=1))
    return {"shot": sid, "runtime_s": round(fe["runtime_s"], 1), "frames": n}


def load_shot(out: Path) -> tuple[dict, dict]:
    runinfo.note_input(out / "front_end.npz")
    runinfo.note_input(out / "truth.npz")
    with np.load(out / "front_end.npz") as d:
        fe = {k: d[k] for k in d.files}
    fe["fps"] = float(fe["fps"])
    with np.load(out / "truth.npz") as d:
        truth = {k: d[k] for k in d.files}
    truth["stops"] = json.loads(str(truth.pop("stops_json")))
    truth.setdefault("rival_box", None)
    return fe, truth


def cached(out: Path, scenario: dict, st: dict) -> bool:
    spec = out / "spec.json"
    if not ((out / "front_end.npz").exists() and spec.exists()):
        return False
    want = json.loads(json.dumps({"scenario": scenario, **st}))  # same normalisation as on disk
    return json.loads(spec.read_text()) == want


def run_front_ends(shots: dict[str, Shot], root: Path, cfg, args) -> None:
    st = settings(cfg, args.max_frames)
    todo = [s for s in shots.values() if not (args.reuse and cached(root / s.id, s.scenario, st))]
    print(f"{len(shots)} shots, {len(shots) - len(todo)} cached, {len(todo)} to run")
    if not todo:
        return
    workers = max(1, min(args.workers, len(todo)))
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(workers, ctx, _init_worker, (args.config,)) as pool:
        futures = {
            pool.submit(run_shot, s.id, s.scenario, str(root / s.id), args.max_frames): s.id
            for s in sorted(todo, key=lambda s: -s.scenario.get("blur_samples", 1))  # slow first
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="shots", unit="shot"):
            fut.result()


# ---------------------------------------------------------------- per-shot analysis


def step_errors(fe: dict, truth: dict) -> np.ndarray:
    """Corner error (px) of C1's frame-to-frame step H_{t-1<-t} against the true step."""
    n, size = len(fe["t"]), tuple(int(v) for v in fe["frame_size"])
    H1, Ht = fe["H_C1"], truth["H_ref"]
    err = np.full(n, np.nan)
    for i in range(1, n):
        est = np.linalg.solve(H1[i - 1], H1[i])
        true = np.linalg.solve(Ht[i - 1], Ht[i])
        err[i] = corner_error(est / est[2, 2], true / true[2, 2], size)
    return err


def outside_world(fe: dict, truth: dict, world_size) -> np.ndarray:
    """Frames whose footprint leaves the background (its border is mirrored in): an artifact."""
    w, h = (int(v) for v in fe["frame_size"])
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64).reshape(-1, 1, 2)
    G0_inv = np.linalg.inv(truth["G0"])
    out = np.zeros(len(fe["t"]), bool)
    for i in range(len(out)):  # world <- frame i = G_i^-1 = G_0^-1 . H_{0<-i}
        pts = cv2.perspectiveTransform(corners, G0_inv @ truth["H_ref"][i]).reshape(-1, 2)
        out[i] = not ((pts >= 0) & (pts <= world_size)).all()
    return out


def _finite(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    return x[np.isfinite(x)]


def _stat(x, fn, default=math.nan) -> float:
    v = _finite(x)
    return float(fn(v)) if len(v) else default


def switch_events(fe: dict) -> int:
    """Frames where CSRT's box sits on the rival more than on the target (rising edges)."""
    on = (fe["rival_iou"] >= 0.3) & (fe["rival_iou"] > fe["raw_iou"])
    return int(np.sum(on & ~np.r_[False, on[:-1]]))


def analyse_shot(shot: Shot, fe, truth, tuned, rules, cfg, frame_rows: bool, world_size):
    kcfg, px_per_m = cfg["tracking"]["kalman"], cfg["stage_c"]["world_px_per_m"]
    lab = cfg["rq4"]["failure_labels"]
    t, n = fe["t"], len(fe["t"])
    G0_inv = np.linalg.inv(truth["G0"])
    minutes = (t[-1] - t[0] + 1 / fe["fps"]) / 60
    valid = split_masks(fe, kcfg)
    results, rows = {}, []
    for src in SOURCES:
        z_all = measurements(fe, truth, src, valid, ground_point_setting(cfg))
        for c in ALL:
            q = tuned["q"][f"{src}/{c}"]["q"]
            kp = params(kcfg, q, tuned["r_px2"][src])
            res = run_condition(t, z_all[c], kp, G0_inv, px_per_m, breaks_for(valid, c))
            results[(src, c)] = res
            for row in score(res, truth, t, px_per_m):
                rows.append({"shot": shot.id, "source": f"M-{src}", "condition": c, **row})
    tables = {k: trajectory_table(t, r) for k, r in results.items()}
    stops = []
    for rule_name, rule in rules.items():
        _, _, m_rows, _ = evaluate_shot(
            shot.id,
            truth["stops"],
            fe["fps"],
            tables,
            rule,
            cfg["evaluation"]["event_iou_threshold"],
            {"rule": rule_name},
        )
        stops += m_rows

    reg = registration_errors(fe, truth)
    step = step_errors(fe, truth)
    core = results[("auto", "C2")]
    f = core["filter"]
    # gate rejections from the innovations: the filter's own status loses the rejected frames
    # it trims when three rejections in a row restart it
    rejected = np.where(np.isfinite(core["nis"]), core["nis"] > kcfg["gate_chi2"], np.nan)
    q = {k: fe[f"q_{k}"] for k in QUALITY}
    tracking = {
        "shot": shot.id,
        "frames": n,
        "reinits": int(fe["reinit"].sum()),
        "reinits_per_min": float(fe["reinit"].sum() / minutes),
        "switches_per_min": switch_events(fe) / minutes,
        "raw_iou_mean": _stat(fe["raw_iou"], np.mean),
        "lost_fraction": float(np.mean(fe["raw_iou"][1:] < lab["track_iou"])),
        "measured_fraction": float(np.all(np.isfinite(fe["boxes"]), axis=1).mean()),
        "hidden_frames": int((~fe["reviewable"]).sum()),
        **{f"corner_err_{c}_p95_px": _stat(reg[c], lambda v: np.percentile(v, 95)) for c in ALL},
        "step_err_C1_p95_px": _stat(step, lambda v: np.percentile(v, 95)),
        "C3_coverage": float(np.isfinite(fe["H_C3"][:, 0, 0]).mean()),
        **{f"reg_invalid_{c}_fraction": v for c, v in (invalid_fractions(fe) or {}).items()},
        "outside_world_fraction": float(outside_world(fe, truth, world_size).mean()),
        # signal summaries (what a monitor could compute without ground truth)
        "c1_inlier_ratio_median": _stat(q["c1_inlier_ratio"], np.median),
        "c1_inlier_ratio_p05": _stat(q["c1_inlier_ratio"], lambda v: np.percentile(v, 5)),
        "c1_rms_px_p95": _stat(q["c1_rms_px"], lambda v: np.percentile(v, 95)),
        "c1_flagged_fraction": _stat(1 - q["c1_valid"], np.mean),
        "c2_inlier_ratio_median": _stat(q["c2_inlier_ratio"], np.median),
        "c2_rms_px_p95": _stat(q["c2_rms_px"], lambda v: np.percentile(v, 95)),
        "c2_flagged_fraction": _stat(1 - q["c2_valid"], np.mean),
        "c2_correction_px_p95": _stat(q["c2_correction_px"], lambda v: np.percentile(v, 95)),
        "csrt_failed_fraction": float(np.mean(~fe["tracker_ok"][1:])),
        "gated_per_min": float(np.nansum(rejected) / minutes),
        "nis_median": _stat(core["nis"], np.median),
        "nis_p95": _stat(core["nis"], lambda v: np.percentile(v, 95)),
        "segments": len(np.unique(f.segment[f.segment >= 0])),
        "runtime_s": float(fe.get("runtime_s", math.nan)),
    }
    frames = None
    if frame_rows:
        true_pos = truth["world"][:n] / px_per_m
        frames = pd.DataFrame(
            {
                "shot": shot.id,
                "frame": np.arange(n),
                "t_s": t,
                "occluded_fraction": truth["occluded"][:n],
                # signals: larger = worse
                "c1_outliers": 1 - q["c1_inlier_ratio"],
                "c1_residual": q["c1_rms_px"],
                "c1_flagged": 1 - q["c1_valid"],
                "c2_outliers": 1 - q["c2_inlier_ratio"],
                "c2_residual": q["c2_rms_px"],
                "c2_flagged": 1 - q["c2_valid"],
                "c2_correction": q["c2_correction_px"],
                "csrt_failed": (~fe["tracker_ok"]).astype(float),
                "nis": core["nis"],
                "gated": rejected,
                # truth
                "step_err_px": step,
                "corner_err_C2_px": reg["C2"],
                "raw_iou": fe["raw_iou"],
                "pos_err_f_m": np.linalg.norm(core["pos_f"] - true_pos, axis=1),
            }
        )
        frames["c1_residual"] = frames["c1_residual"].replace(np.inf, 1e3)  # failed fit
        frames["c2_residual"] = frames["c2_residual"].replace(np.inf, 1e3)
        frames.loc[0, ["csrt_failed"]] = np.nan
        for k, col, thr, worse in (
            ("reg_step", "step_err_px", lab["reg_step_px"], np.greater),
            ("reg", "corner_err_C2_px", lab["reg_corner_px"], np.greater),
            ("track", "raw_iou", lab["track_iou"], np.less),
            ("pos", "pos_err_f_m", lab["pos_err_m"], np.greater),
        ):  # 1 = failure, 0 = fine, NaN = undefined (first frame, no estimate)
            x = frames[col]
            frames[k] = worse(x, thr).astype(float).where(x.notna())
        # early warning: frames still on the car whose box is lost within WARNING_S. At a lost
        # frame the oracle re-init itself moves the measurement, so "track" partly rewards NIS
        # for seeing the correction; this label asks whether a signal fires before the loss.
        lost = frames["track"].fillna(0).to_numpy() > 0
        h = int(round(WARNING_S * fe["fps"]))
        ahead = np.array([lost[i + 1 : i + 1 + h].any() for i in range(n)])
        frames["track_soon"] = np.where(lost, np.nan, ahead.astype(float))
    return rows, stops, tracking, frames, tables


# ---------------------------------------------------------------- stop-rule tuning (dev only)


def tune_stop_rule(dev_tables: dict, dev_stops: dict, base: StopRuleParams, cfg) -> dict:
    """Grid search alpha / beta / T_d on the dev shots (M-auto, C2, smoothed): best pooled F1."""
    grid, fps = cfg["rq4"]["stop_rule_grid"], cfg["synthetic"]["fps"]
    iou_thr = cfg["evaluation"]["event_iou_threshold"]
    rows = []
    for alpha, beta, dwell in itertools.product(grid["alpha"], grid["beta"], grid["dwell_s"]):
        p = StopRuleParams(**(vars(base) | {"alpha": alpha, "beta": beta, "dwell_s": dwell}))
        metrics = []
        for sid, tables in dev_tables.items():
            core = {CORE[:2]: tables[CORE[:2]]}
            _, _, m, _ = evaluate_shot(sid, dev_stops[sid], fps, core, p, iou_thr)
            metrics += [r for r in m if r["trajectory"] == CORE[2]]
        pool = pooled(pd.DataFrame(metrics), by=("condition",)).iloc[0]
        rows.append(
            {
                "alpha": alpha,
                "beta": beta,
                "dwell_s": dwell,
                "f1": pool["f1"],
                "tp": int(pool["tp"]),
                "fp": int(pool["fp"]),
                "fn": int(pool["fn"]),
                "onset_mean_abs_s": pool["onset_mean_abs_s"],
                # tie-break: closest to the proposal's values
                "distance": abs(math.log(alpha / base.alpha))
                + abs(math.log(beta / base.beta))
                + abs(math.log(dwell / base.dwell_s)),
            }
        )
    table = pd.DataFrame(rows)
    ranked = table.sort_values(
        ["f1", "onset_mean_abs_s", "distance"], ascending=[False, True, True]
    )
    best = ranked.iloc[0]
    at_proposal = table[np.isclose(table["distance"], 0.0)]
    return {
        "chosen": {k: float(best[k]) for k in ("alpha", "beta", "dwell_s")},
        "dev_f1": float(best["f1"]),
        "dev_counts": {k: int(best[k]) for k in ("tp", "fp", "fn")},
        "proposal_dev_f1": float(at_proposal["f1"].iloc[0]) if len(at_proposal) else None,
        "proposal_dev_counts": {k: int(at_proposal[k].iloc[0]) for k in ("tp", "fp", "fn")}
        if len(at_proposal)
        else None,
        "dev_shots": len(dev_tables),
        "grid": table.round(4).to_dict(orient="records"),
    }


# ---------------------------------------------------------------- predictive check


def signal_auc(frames: pd.DataFrame) -> pd.DataFrame:
    """AUC per signal and label over all test frames (the nominal shot once) and per factor."""
    rows = []
    unique = frames.drop_duplicates(["shot", "frame"])
    groups = [("all", unique)] + list(frames.groupby("factor", sort=False))
    for group, g in groups:
        for lab in LABELS:
            y = g[lab].to_numpy(float)
            for sig in SIGNALS:
                rows.append(
                    {
                        "factor": group,
                        "label": lab,
                        "signal": sig,
                        "auc": auc(g[sig].to_numpy(float), y),
                        "failure_frames": int(np.nansum(y)),
                        "frames": int(np.isfinite(y).sum()),
                    }
                )
    return pd.DataFrame(rows)


def per_shot_errors(tracking, metrics, stops) -> pd.DataFrame:
    """Signal summaries next to the errors of the core configuration (C2, smoothed)."""
    sm = metrics[(metrics["trajectory"] == "smoothed") & (metrics["condition"] == "C2")]
    reg = sm[sm["source"] == "M-gt"][["shot", "pos_rmse_m"]]
    auto = sm[sm["source"] == "M-auto"][["shot", "pos_rmse_m", "speed_rmse_ms"]]
    core = stops[
        (stops["rule"] == "proposal")
        & (stops["source"] == "M-auto")
        & (stops["condition"] == "C2")
        & (stops["trajectory"] == "smoothed")
    ][["shot", "f1"]]
    out = (
        tracking.merge(reg.rename(columns={"pos_rmse_m": "reg_pos_rmse_m"}), on="shot")
        .merge(auto, on="shot")
        .merge(core, on="shot")
    )
    out["nominal"] = out["shot"].str.contains("_nominal_")
    return out


SHOT_SIGNALS = (
    "c1_inlier_ratio_median",
    "c1_rms_px_p95",
    "c1_flagged_fraction",
    "c2_inlier_ratio_median",
    "c2_rms_px_p95",
    "c2_flagged_fraction",
    "csrt_failed_fraction",
    "gated_per_min",
    "nis_p95",
)
SHOT_ERRORS = ("reinits_per_min", "reg_pos_rmse_m", "pos_rmse_m", "speed_rmse_ms", "f1")


def signal_spearman(per_shot: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sig in SHOT_SIGNALS:
        for err in SHOT_ERRORS:
            d = per_shot[[sig, err]].dropna()
            varied = len(d) > 3 and d[sig].nunique() > 1 and d[err].nunique() > 1
            rho, p = spearmanr(d[sig], d[err]) if varied else (math.nan, math.nan)
            rows.append({"signal": sig, "error": err, "rho": rho, "p": p, "shots": len(d)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- aggregation


def per_level(grid: pd.DataFrame, metrics, stops, tracking) -> pd.DataFrame:
    """Test shots pooled over seeds: one row per factor x level x source x condition."""
    test = grid[grid["role"] == "test"]
    sm = metrics[metrics["trajectory"] == "smoothed"]
    rows = []
    keys = ["factor", "level_idx", "level_label"]
    for (factor, li, label), g in test.groupby(keys, sort=False):
        ids = g["shot"].tolist()
        tr = tracking.set_index("shot").loc[ids]
        base = {
            "factor": factor,
            "level_idx": li,
            "level_label": label,
            "shots": len(ids),
            **{
                k: float(tr[k].mean())
                for k in tracking.columns
                if k not in ("shot", "frames") and pd.api.types.is_numeric_dtype(tracking[k])
            },
        }
        for src in ("M-auto", "M-gt"):
            for c in ALL:
                m = sm[sm["shot"].isin(ids) & (sm["source"] == src) & (sm["condition"] == c)]
                row = {
                    **base,
                    "source": src,
                    "condition": c,
                    "pos_rmse_m": m["pos_rmse_m"].mean(),
                    "pos_rmse_m_max": m["pos_rmse_m"].max(),
                    "speed_rmse_ms": m["speed_rmse_ms"].mean(),
                    "coverage": m["coverage"].mean(),
                    "gated_frames": m["gated_frames"].mean(),
                }
                for rule in stops["rule"].unique():
                    s = stops[
                        stops["shot"].isin(ids)
                        & (stops["rule"] == rule)
                        & (stops["source"] == src)
                        & (stops["condition"] == c)
                        & (stops["trajectory"] == "smoothed")
                    ]
                    p = pooled(s, by=("condition",)).iloc[0]
                    for k in ("stops", "tp", "fp", "fn", "precision", "recall", "f1"):
                        row[f"{rule}_{k}"] = p[k]
                    row[f"{rule}_fa_per_min"] = p["false_alarms_per_min"]
                    row[f"{rule}_onset_mean_abs_s"] = p["onset_mean_abs_s"]
                    row[f"{rule}_excluded"] = p["excluded_stops"]
                rows.append(row)
    return pd.DataFrame(rows)


BREAKS = (  # stage, metric column in levels (M-auto unless stated), source, direction
    ("A registration (M-GT pos RMSE)", "pos_rmse_m", "M-gt", "reg_pos_rmse_m", ">"),
    ("C tracker (re-inits / min)", "reinits_per_min", "M-auto", "reinits_per_min", ">"),
    ("C trajectory (pos RMSE)", "pos_rmse_m", "M-auto", "pos_rmse_m", ">"),
    ("C trajectory (speed RMSE)", "speed_rmse_ms", "M-auto", "speed_rmse_ms", ">"),
    ("D stops (F1, proposal rule)", "proposal_f1", "M-auto", "f1", "<"),
)


def breakpoints(levels: pd.DataFrame, thr: dict, conditions=("C1", "C2", "C3")) -> pd.DataFrame:
    rows = []
    for factor, g in levels.groupby("factor", sort=False):
        for c in conditions:
            for stage, col, src, key, sense in BREAKS:
                s = g[(g["source"] == src) & (g["condition"] == c)].sort_values("level_idx")
                vals = s[col].to_numpy(float)
                broken = vals > thr[key] if sense == ">" else vals < thr[key]
                first = int(np.argmax(broken)) if broken.any() else None
                rows.append(
                    {
                        "factor": factor,
                        "condition": c,
                        "stage": stage,
                        "threshold": f"{sense} {thr[key]:g}",
                        "nominal": vals[0],
                        "breaks_at": None if first is None else s["level_label"].iloc[first],
                        "breaks_at_idx": first,
                        "value_there": None if first is None else vals[first],
                        "worst": _stat(vals, np.max if sense == ">" else np.min),
                        "values": ", ".join(f"{v:.3g}" for v in vals),
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- plots


def _level_axes(ax, labels, factor: str, bottom: bool) -> None:
    ax.set_xticks(range(len(labels)), labels if bottom else [""] * len(labels))
    ax.set_xlim(-0.3, len(labels) - 0.7)
    if bottom:
        ax.set_xlabel(FACTOR_NAMES[factor], color=INK_2, fontsize=8)


HEADER_IN = 1.15  # inches above the panels: two-line title, legend, factor titles


def _grid_figure(n_rows: int, factors: list[str], height=2.0):
    fig_h = height * n_rows + HEADER_IN + 0.6
    fig, axes = plt.subplots(
        n_rows,
        len(factors),
        figsize=(max(2.35 * len(factors), 7.0), fig_h),
        sharey="row",
        squeeze=False,
        facecolor=SURFACE,
        gridspec_kw={"hspace": 0.35, "wspace": 0.12, "top": 1 - HEADER_IN / fig_h},
    )
    return fig, axes


def log_axis(ax) -> None:
    """Log scale with plain tick labels (0.01, 0.1, 1 ... and 2, 5 in between)."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def _labels(levels: pd.DataFrame, factor: str) -> list[str]:
    g = levels[levels["factor"] == factor].drop_duplicates("level_idx").sort_values("level_idx")
    return g["level_label"].tolist()


def _series(levels, factor, col, src, c):
    g = levels[(levels["factor"] == factor) & (levels["source"] == src)]
    g = g[g["condition"] == c].sort_values("level_idx")
    return g["level_idx"].to_numpy(), g[col].to_numpy(float)


@dataclass
class Row:
    """One row of small multiples: lines = (legend name, column, source, condition, colour)."""

    ylabel: str
    lines: list[tuple[str, str, str, str, str]]
    threshold: float | None = None
    log: bool = False


def by_condition(col: str, src: str = "M-auto") -> list[tuple[str, str, str, str, str]]:
    names = {"C1": "C1 frame-to-frame", "C2": "C2 keyframe chain", "C3": "C3 anchored"}
    return [(names[c], col, src, c, CONDITION_COLOURS[c]) for c in CONDITIONS]


def by_signal(col: str) -> list[tuple[str, str, str, str, str]]:
    """A quality signal of the frame-to-frame fit (C1) and of the frame-to-keyframe one (C2)."""
    return [
        ("frame-to-frame fit (C1)", f"c1_{col}", "M-auto", "C2", CONDITION_COLOURS["C1"]),
        ("frame-to-keyframe (C2)", f"c2_{col}", "M-auto", "C2", CONDITION_COLOURS["C2"]),
    ]


def plot_rows(levels, factors, rows: list[Row], title: str, path: Path) -> None:
    """Small multiples: one row per metric (shared y), one column per factor."""
    fig, axes = _grid_figure(len(rows), factors)
    legend = {}
    for r, row in enumerate(rows):
        for j, factor in enumerate(factors):
            ax = axes[r, j]
            style_axes(ax, row.ylabel if j == 0 else "")
            for name, col, src, c, colour in row.lines:
                x, y = _series(levels, factor, col, src, c)
                (h,) = ax.plot(
                    x,
                    y,
                    color=colour,
                    linewidth=2,
                    marker="o",
                    markersize=4.5,
                    markeredgecolor=SURFACE,
                    markeredgewidth=1,
                )
                if len(row.lines) > 1:
                    legend.setdefault(name, h)
            if row.threshold is not None:
                ax.axhline(row.threshold, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
            if row.log:
                log_axis(ax)
            _level_axes(ax, _labels(levels, factor), factor, r == len(rows) - 1)
            if r == 0:
                ax.set_title(FACTOR_NAMES[factor].split(" (")[0], loc="left", color=INK, fontsize=9)
    fig_h = fig.get_figheight()
    x0 = axes[0, 0].get_position().x0
    fig.text(x0, 1 - 0.1 / fig_h, title, color=INK, fontsize=10, va="top", linespacing=1.4)
    if legend:
        fig.legend(
            legend.values(),
            legend.keys(),
            loc="upper left",
            bbox_to_anchor=(x0 - 0.01, 1 - 0.5 / fig_h),
            ncol=len(legend),
            frameon=False,
            fontsize=8,
            labelcolor=INK_2,
            handlelength=1.6,
        )
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def plot_auc(aucs: pd.DataFrame, frames: pd.DataFrame, path: Path) -> None:
    a = aucs[aucs["factor"] == "all"].pivot(index="signal", columns="label", values="auc")
    a = a.loc[list(SIGNALS), list(LABELS)]
    cmap = LinearSegmentedColormap.from_list("auc", [DIVERGING_NEG, DIVERGING_MID, DIVERGING_POS])
    fig, ax = plt.subplots(figsize=(9.6, 6.0), facecolor=SURFACE)
    ax.imshow(a.to_numpy(float), cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    for i, j in itertools.product(range(a.shape[0]), range(a.shape[1])):
        v = a.iat[i, j]
        ax.text(
            j,
            i,
            "n/a" if np.isnan(v) else f"{v:.2f}",
            ha="center",
            va="center",
            color=INK if np.isnan(v) or 0.25 < v < 0.8 else SURFACE,
            fontsize=9,
        )
    rates = [f"{SHORT_LABELS[k]}\n{np.nanmean(frames[k]):.1%} of frames" for k in LABELS]
    ax.set_xticks(range(len(LABELS)), rates, fontsize=8, color=INK_2)
    ax.set_yticks(range(len(SIGNALS)), [SIGNALS[s] for s in a.index], fontsize=8, color=INK_2)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, a.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, a.shape[0]), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title(
        "Does the signal rank failure frames above good ones? ROC AUC over all test frames\n"
        "(0.5 = chance, 1 = perfect, < 0.5 = backwards; signals oriented so larger = worse)",
        loc="left",
        color=INK,
        fontsize=9,
        pad=46,
    )
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def plot_scatter(per_shot: pd.DataFrame, rho: pd.DataFrame, path: Path) -> None:
    reg, auto = "M-GT C2 pos RMSE (m)", "M-auto C2 pos RMSE (m)"
    pairs = (
        ("c1_inlier_ratio_median", "reg_pos_rmse_m", "median inlier ratio (C1)", reg),
        ("c2_flagged_fraction", "reg_pos_rmse_m", "flagged frames (C2)", reg),
        ("gated_per_min", "pos_rmse_m", "gate rejects / min (M-auto C2)", auto),
        ("csrt_failed_fraction", "reinits_per_min", "CSRT failure flags", "re-inits / min"),
    )
    fig, axes = plt.subplots(1, len(pairs), figsize=(3.3 * len(pairs), 3.3), facecolor=SURFACE)
    for ax, (sx, sy, xl, yl) in zip(axes, pairs, strict=True):
        d = per_shot[[sx, sy, "nominal"]].dropna()
        style_axes(ax, yl)
        ax.scatter(d[sx], d[sy], s=26, color=SERIES, edgecolor=SURFACE, linewidth=0.8, zorder=3)
        nom = d[d["nominal"]]
        ax.scatter(
            nom[sx],
            nom[sy],
            s=40,
            facecolor=SURFACE,
            edgecolor=INK,
            linewidth=1.2,
            zorder=4,
            label="nominal",
        )
        if sy != "reinits_per_min" and (d[sy] > 0).all():
            log_axis(ax)
        r = rho[(rho["signal"] == sx) & (rho["error"] == sy)]["rho"]
        ax.set_title(
            f"Spearman ρ = {r.iloc[0]:.2f}" if len(r) else "", loc="left", color=INK_2, fontsize=9
        )
        ax.set_xlabel(xl, color=INK_2, fontsize=9)
    axes[0].legend(loc="upper right", frameon=False, fontsize=8, labelcolor=INK_2)
    fig.text(
        0.01,
        1.02,
        "Per test shot: quality-signal summary vs. error (every factor and level)",
        color=INK,
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- report


def markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [f"{v:.3g}" if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(path: Path, summary: dict, breaks: pd.DataFrame, aucs: pd.DataFrame) -> None:
    c2 = breaks[breaks["condition"] == "C2"][
        ["factor", "stage", "threshold", "nominal", "breaks_at", "value_there", "values"]
    ]
    top = aucs[aucs["factor"] == "all"].pivot(index="signal", columns="label", values="auc")
    top = top.loc[list(SIGNALS), list(LABELS)].reset_index()
    text = [
        "# RQ4 difficulty sweep (generated by scripts/rq4_sweep.py)",
        "",
        f"Test shots: {summary['test_shots']} ({summary['seeds']} seeds per level); "
        f"dev shots: {summary['dev_shots']}. Kalman q / R tuned on {summary['tuned_on']}. "
        + (
            "Frames with invalid registration give no measurement and split the trajectory "
            "(tracking.kalman.split_on_invalid)."
            if summary["split_on_invalid"]
            else "Frames with invalid registration are mapped and bridged (split_on_invalid off)."
        ),
        "",
        "## First breaking level per factor and stage (core condition C2)",
        "",
        markdown_table(c2),
        "",
        "## Signal AUC for per-frame failures (all test frames)",
        "",
        markdown_table(top),
        "",
        f"Stop rule re-tuned on dev shots: {summary.get('stop_rule_tuned')}",
    ]
    path.write_text("\n".join(text) + "\n")


# ---------------------------------------------------------------- main


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    ap.add_argument("--factors", nargs="+", default=None, help="subset of rq4.factors")
    ap.add_argument("--workers", type=int, default=None, help="parallel shots (default: config)")
    ap.add_argument("--reuse", action="store_true", help="reuse cached front ends that match")
    ap.add_argument("--analyse-only", action="store_true", help="only cached shots, no rendering")
    ap.add_argument(
        "--no-dev", action="store_true", help="dev shot at nominal only (no rule tuning)"
    )
    ap.add_argument("--max-frames", type=int, default=None, help="stop early (quick test)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    runinfo.configure(cfg, config_path=args.config, args=args)
    rq = cfg["rq4"]
    args.workers = args.workers or rq["workers"]
    factors = args.factors or list(rq["factors"])
    # quick (truncated) runs get their own folder so they never overwrite the full sweep's cache
    root = resolve(cfg["paths"]["outputs"]) / ("rq4" if args.max_frames is None else "rq4_quick")
    shot_root = root / "shots"
    shot_root.mkdir(parents=True, exist_ok=True)

    shots, grid = build_shots(cfg, factors, with_dev=not args.no_dev)
    t0 = time.perf_counter()
    if args.analyse_only:
        args.reuse = True
        st = settings(cfg, args.max_frames)
        missing = [s for s in shots if not cached(shot_root / s, shots[s].scenario, st)]
        if missing:
            sys.exit(
                f"{len(missing)} shots not cached (e.g. {missing[0]}): run without --analyse-only"
            )
    else:
        run_front_ends(shots, shot_root, cfg, args)
    loaded = {sid: load_shot(shot_root / sid) for sid in shots}

    # Kalman q / R tuned once on the nominal development shot (as Stage C does)
    kcfg, px_per_m = cfg["tracking"]["kalman"], cfg["stage_c"]["world_px_per_m"]
    dev_nominal = f"dev_nominal_s{rq['shots']['dev']['seeds'][0]}"
    fe_d, tr_d = loaded[dev_nominal]
    how = ground_point_setting(cfg)
    r_px2 = {"auto": tracker_jitter_r(fe_d, tr_d, how), "gt": kcfg["r_gt_px"] ** 2}
    q = tune(fe_d, tr_d, kcfg, r_px2, px_per_m, how)
    tuned = {"shot": dev_nominal, "r_px2": r_px2, "q": q}
    proposal = StopRuleParams.from_config(cfg["stop_rule"])
    world = load_background(cfg["synthetic"]["background"]).shape[1::-1]

    # optional: stop rule re-tuned on every dev shot (M-auto C2 smoothed), never on test shots
    rules = {"proposal": proposal}
    dev_ids = [s for s in shots if shots[s].role == "dev"]
    analysed = {}
    for sid in tqdm(dev_ids, desc="analyse dev", unit="shot"):
        fe, tr = loaded[sid]
        analysed[sid] = analyse_shot(shots[sid], fe, tr, tuned, rules, cfg, False, world)
    tuning = None
    if len(dev_ids) > 1:
        dev_tables = {sid: analysed[sid][4] for sid in dev_ids}
        dev_stops = {sid: loaded[sid][1]["stops"] for sid in dev_ids}
        tuning = tune_stop_rule(dev_tables, dev_stops, proposal, cfg)
        rules["tuned"] = StopRuleParams(**(vars(proposal) | tuning["chosen"]))
        (root / "stop_rule_tuning.json").write_text(json.dumps(tuning, indent=2))
        for sid in dev_ids:  # dev rows with both rules, for completeness
            fe, tr = loaded[sid]
            analysed[sid] = analyse_shot(shots[sid], fe, tr, tuned, rules, cfg, False, world)
    test_ids = [s for s in shots if shots[s].role == "test"]
    for sid in tqdm(test_ids, desc="analyse test", unit="shot"):
        fe, tr = loaded[sid]
        analysed[sid] = analyse_shot(shots[sid], fe, tr, tuned, rules, cfg, True, world)

    metrics = pd.DataFrame([r for sid in shots for r in analysed[sid][0]])
    stops = pd.DataFrame([r for sid in shots for r in analysed[sid][1]])
    tracking = pd.DataFrame([analysed[sid][2] for sid in shots])
    shots_table = grid.merge(tracking[["shot", "frames", "runtime_s"]], on="shot").sort_values(
        ["role", "factor", "level_idx", "seed"]
    )
    shots_table.to_csv(root / "shots.csv", index=False)
    metrics.round(5).to_csv(root / "metrics.csv", index=False)
    stops.drop(columns=["onset_errors_s", "end_errors_s"]).round(4).to_csv(
        root / "stops.csv", index=False
    )
    tracking.round(5).to_csv(root / "tracking.csv", index=False)

    levels = per_level(grid, metrics, stops, tracking)
    levels.round(5).to_csv(root / "levels.csv", index=False)
    thr = rq["break_thresholds"]
    breaks = breakpoints(levels, thr)
    breaks.to_csv(root / "breakpoints.csv", index=False)

    # do quality signals predict the failures? (test shots only)
    test_grid = grid[grid["role"] == "test"]
    frames = []
    for factor, g in test_grid.groupby("factor", sort=False):
        for sid, li in zip(g["shot"], g["level_idx"], strict=True):
            frames.append(analysed[sid][3].assign(factor=factor, level_idx=li))
    frames = pd.concat(frames, ignore_index=True)
    frames.round(5).to_csv(root / "frames.csv.gz", index=False)
    aucs = signal_auc(frames)
    aucs.round(4).to_csv(root / "signal_auc.csv", index=False)

    per_shot = per_shot_errors(tracking, metrics, stops)
    per_shot = per_shot[per_shot["shot"].isin(test_ids)]
    rho = signal_spearman(per_shot)
    rho.round(4).to_csv(root / "signal_spearman.csv", index=False)

    # plots
    n_seeds = len(rq["shots"]["test"]["seeds"])
    plot_rows(
        levels,
        factors,
        [
            Row(
                "re-inits / min",
                [("", "reinits_per_min", "M-auto", "C2", INK_2)],
                thr["reinits_per_min"],
            ),
            Row(
                "M-GT pos RMSE (m)",
                by_condition("pos_rmse_m", "M-gt"),
                thr["reg_pos_rmse_m"],
                log=True,
            ),
            Row("M-auto pos RMSE (m)", by_condition("pos_rmse_m"), thr["pos_rmse_m"], log=True),
            Row(
                "M-auto speed RMSE (m/s)",
                by_condition("speed_rmse_ms"),
                thr["speed_rmse_ms"],
                log=True,
            ),
        ],
        f"Error vs. difficulty, one factor at a time (test shots, RTS-smoothed, mean of {n_seeds}"
        " seeds; dashed = break threshold)\nRow 1: reviewer re-inits of CSRT; row 2: "
        "registration alone (true ground point); rows 3-4: the full pipeline (CSRT box centre)",
        root / "error_vs_level.png",
    )
    stop_rows = [
        Row("recall", by_condition("proposal_recall")),
        Row("precision", by_condition("proposal_precision")),
        Row("|onset error| (s)", by_condition("proposal_onset_mean_abs_s")),
    ]
    if "tuned" in rules:
        stop_rows.append(Row("F1, re-tuned rule", by_condition("tuned_f1"), thr["f1"]))
    plot_rows(
        levels,
        factors,
        stop_rows,
        "Stop candidates vs. difficulty (test shots, M-auto, RTS-smoothed, pooled over seeds)\n"
        "Rows 1-3: the proposal's rule; C3 counts only the stops it observes",
        root / "stops_vs_level.png",
    )
    plot_rows(
        levels,
        factors,
        [
            Row("median inlier ratio", by_signal("inlier_ratio_median")),
            Row("residual p95 (px)", by_signal("rms_px_p95"), log=True),
            Row("flagged frames", by_signal("flagged_fraction")),
            Row(
                "gate rejects / min",
                [("", "gated_per_min", "M-auto", "C2", CONDITION_COLOURS["C2"])],
            ),
            Row("CSRT failure flags", [("", "csrt_failed_fraction", "M-auto", "C2", INK_2)]),
        ],
        "Quality signals vs. difficulty (test shots, mean of seeds)\nRows 1-3: RANSAC fits of "
        "Stage A; row 4: Kalman gate on M-auto C2; row 5: frames where CSRT reports failure",
        root / "signals_vs_level.png",
    )
    plot_auc(aucs, frames, root / "signal_auc.png")
    plot_scatter(per_shot, rho, root / "signal_scatter.png")

    summary = {
        "test_shots": len(test_ids),
        "dev_shots": len(dev_ids),
        "seeds": len(rq["shots"]["test"]["seeds"]),
        "factors": {f: rq["factors"][f] for f in factors},
        "tuned_on": dev_nominal,
        "kalman": tuned,
        "split_on_invalid": bool(kcfg.get("split_on_invalid", False)),
        "stop_rule_proposal": vars(proposal),
        "stop_rule_tuned": None if tuning is None else tuning["chosen"],
        "break_thresholds": thr,
        "breakpoints_C2": breaks[breaks["condition"] == "C2"]
        .drop(columns=["condition"])
        .to_dict(orient="records"),
        "auc_all": aucs[aucs["factor"] == "all"]
        .pivot(index="signal", columns="label", values="auc")
        .round(3)
        .to_dict(),
        "runtime_s": round(time.perf_counter() - t0, 1),
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_report(root / "report.md", summary, breaks, aucs)

    pd.set_option("display.width", 160)
    show = breaks[breaks["condition"] == "C2"][
        ["factor", "stage", "nominal", "breaks_at", "values"]
    ]
    print("\nFirst breaking level (C2, test shots):")
    print(show.to_string(index=False))
    print("\nSignal AUC (all test frames; rows: signal, columns: failure):")
    print(pd.DataFrame(summary["auc_all"]).loc[list(SIGNALS), list(LABELS)].to_string())
    if tuning is not None:
        print(f"\nStop rule re-tuned on {len(dev_ids)} dev shots: {tuning['chosen']}")
    print(f"\nOutputs in {root}  ({summary['runtime_s']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
