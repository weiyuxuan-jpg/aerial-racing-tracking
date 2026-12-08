"""Calibrate which C1 frames count as registered (registration.quality_valid) on dev shots (A-5).

C1 always chains its frame-to-frame fit H_{t-1<-t}, whatever its quality: ``registration.quality``
never decides which fit is used. Its flags only mark a frame invalid, and with
tracking.kalman.split_on_invalid (A-1) an invalid frame gives no measurement and splits the
trajectory. A split cannot remove that step's error from the chain (every later H_{0<-t} carries
it); it only keeps the Kalman filter from reading the jump as motion, at the cost of the frame's
measurement and a restart.

Everything C1's bounds test is in the cached Stage C front ends (inliers, inlier ratio, RMS
residual, and the step H_{t-1<-t} = H_{0<-t-1}^-1 H_{0<-t} for scale / rotation), so nothing is
rendered. Dev shots only (``c1_calibration.front_ends``: the RQ4 dev shot at every level of every
factor, the RQ3 dev seeds nominal and with ``rq3.stress``; never a test shot):

  per frame   the true step error (corner error of H_{t-1<-t} vs. the truth, rq4_sweep.step_errors),
              which bound flags it, AUC of each signal for steps worse than ``bad_step_px``
  screening   every candidate (``registration.quality`` with ``min_inlier_ratio`` from ``grid``)
              re-decides C1's validity from the cached signals and goes through the back end
              (A-1 split on, Kalman q / R tuned per set on its first plain / nominal dev shot,
              C1 only, RTS-smoothed, proposal stop rule). Per set: stop counts (a stop excluded
              for too few valid frames counts as a miss), and the M-GT position / speed error on
              the frames every candidate measures, so that a candidate is not credited or blamed
              for which frames get scored.
  choice      the best dev stop F1 (M-auto), among candidates whose M-GT position and speed
              error on those common frames is at most ``max_regression`` above the current
              bounds' in every dev set; ties: fewer flagged frames, then nearest the current.

Outputs (outputs/c1_calibration/): frames.csv.gz, signal_auc.csv, flagged.csv, screen.csv,
screen_per_shot.csv, chosen.yaml, report.md, summary.json.

Usage:  python scripts/calibrate_c1_quality.py [--config FILE] [--workers N]
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rq4_sweep as R4
import yaml

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.evaluation.trajectory import error_stats, position_error
from aerialrace.events.stop_rule import StopRuleParams
from aerialrace.pipeline.stage_c import (
    SOURCES,
    breaks_for,
    measurements,
    params,
    run_condition,
    split_masks,
    tracker_jitter_r,
    trajectory_table,
)
from aerialrace.pipeline.stage_d import evaluate_shot
from aerialrace.reference.ground_point import setting as ground_point_setting
from aerialrace.registration.homography import describe
from aerialrace.synthetic.stop_events import label_stops

# bound -> (signal, the side that flags); the order of frame2frame.quality_flags
BOUNDS = {
    "min_inliers": ("inliers", "below"),
    "min_inlier_ratio": ("inlier_ratio", "below"),
    "max_rms_px": ("rms_px", "above"),
    "max_scale_change": ("scale_change", "above"),
    "max_rotation_deg": ("rotation_deg", "above"),
}


def signals(fe: dict) -> pd.DataFrame:
    """Per frame (from frame 1) the signals C1's bounds test, from a cached front end."""
    n, size = len(fe["t"]), tuple(int(v) for v in fe["frame_size"])
    H1 = fe["H_C1"]
    scale, rot = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(1, n):  # C1 always uses its fit: the chain's step is the fit (I if it failed)
        step = np.linalg.solve(H1[i - 1], H1[i])
        m = describe(step / step[2, 2], size)
        scale[i], rot[i] = abs(m["scale"] - 1), abs(m["rotation_deg"])
    return pd.DataFrame(
        {
            "frame": np.arange(n),
            "inliers": np.asarray(fe["q_c1_inliers"], float),
            "inlier_ratio": np.asarray(fe["q_c1_inlier_ratio"], float),
            "rms_px": np.asarray(fe["q_c1_rms_px"], float),  # inf = the fit failed
            "scale_change": scale,
            "rotation_deg": rot,
            "cached_valid": np.asarray(fe["q_c1_valid"], float),
        }
    ).iloc[1:]


def flag_table(sig: pd.DataFrame, bounds: dict) -> pd.DataFrame:
    """Which check flags each frame (``fit_failed`` alone when the fit failed)."""
    failed = ~np.isfinite(sig["rms_px"].to_numpy(float))
    out = {"fit_failed": failed}
    for name, (col, side) in BOUNDS.items():
        if bounds.get(name) is None:
            out[name] = np.zeros(len(sig), bool)
            continue
        x = sig[col].to_numpy(float)
        out[name] = ~failed & ((x < bounds[name]) if side == "below" else (x > bounds[name]))
    return pd.DataFrame(out, index=sig.index)


def flagged(sig: pd.DataFrame, bounds: dict) -> np.ndarray:
    return flag_table(sig, bounds).any(axis=1).to_numpy()


def revalidate(fe: dict, bounds: dict) -> dict:
    """``fe`` with C1's validity under ``bounds`` (frame 0: NaN, the reference)."""
    v = np.full(len(fe["t"]), np.nan)
    v[1:] = (~flagged(signals(fe), bounds)).astype(float)
    return fe | {"q_c1_valid": v}


def cache_bounds(shot_dir: Path) -> dict:
    """The C1 validity bounds a cached front end ran with (quality, merged with quality_valid)."""
    reg = json.loads((shot_dir / "spec.json").read_text())["registration"]
    return reg["quality"] | (reg.get("quality_valid") or {})


# ---------------------------------------------------------------- per frame


def frame_records(sets: dict[str, tuple[Path, list[str]]], current: dict) -> pd.DataFrame:
    rows = []
    for name, (root, ids) in sets.items():
        for sid in ids:
            fe, truth = R4.load_shot(root / sid)
            sig = signals(fe)
            ran = flagged(sig, cache_bounds(root / sid))
            if not np.array_equal(ran, sig["cached_valid"].to_numpy() == 0):
                raise AssertionError(f"{name}/{sid}: recomputed C1 validity differs from cache")
            ft = flag_table(sig, current)
            rows.append(
                sig.assign(
                    set=name,
                    shot=sid,
                    step_err_px=R4.step_errors(fe, truth)[1:],
                    flagged=ft.any(axis=1),
                    **{f"flag_{k}": v for k, v in ft.items()},
                )
            )
    return pd.concat(rows, ignore_index=True)


def signal_auc(frames: pd.DataFrame, labels: list[float]) -> pd.DataFrame:
    """AUC of each signal (oriented so that higher = worse) for steps worse than each label."""
    rows = []
    ok = frames[np.isfinite(frames["rms_px"])]
    for name, g in [("all", ok)] + list(ok.groupby("set", sort=False)):
        for px in labels:
            bad = (g["step_err_px"] > px).to_numpy(float)
            for col, side in BOUNDS.values():
                x = g[col].to_numpy(float)
                rows.append(
                    {
                        "set": name,
                        "bad_step_px": px,
                        "signal": col,
                        "auc": round(R4.auc(-x if side == "below" else x, bad), 3),
                        "bad_steps": int(bad.sum()),
                        "frames": len(g),
                    }
                )
    return pd.DataFrame(rows)


def flagged_summary(frames: pd.DataFrame, labels: list[float]) -> pd.DataFrame:
    """Per set: what the current bounds flag, and the true step error of flagged / passed frames."""
    rows = []
    for name, g in [("all", frames)] + list(frames.groupby("set", sort=False)):
        f, e = g["flagged"].to_numpy(bool), g["step_err_px"].to_numpy(float)
        row = {"set": name, "frames": len(g), "flagged": round(float(f.mean()), 4)}
        for k in ("fit_failed", *BOUNDS):
            row[f"by_{k}"] = round(float(g[f"flag_{k}"].mean()), 4)
        for tag, m in (("passed", ~f), ("flagged", f)):
            v = e[m]
            row |= {
                f"{tag}_err_median_px": round(float(np.median(v)), 3) if len(v) else math.nan,
                f"{tag}_err_p95_px": round(float(np.percentile(v, 95)), 3) if len(v) else math.nan,
                f"{tag}_err_max_px": round(float(v.max()), 3) if len(v) else math.nan,
            }
        for px in labels:
            bad = e > px
            row[f"caught_{px:g}px"] = round(float(f[bad].mean()), 4) if bad.any() else math.nan
            row[f"false_flags_{px:g}px"] = (
                round(float(f[~bad].mean()), 4) if (~bad).any() else math.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- screening (back end, C1)


def _tune_c1(fe, truth, kcfg, r_px2, px_per_m, how) -> dict:
    """stage_c.tune for C1 only: q per source, minimum filtered speed error on the dev shot."""
    t, G0_inv = fe["t"], np.linalg.inv(truth["G0"])
    true_speed = truth["speed_world"][: len(t)] / px_per_m
    valid = split_masks(fe, kcfg)
    out = {}
    for src in SOURCES:
        z, best = measurements(fe, truth, src, valid, how)["C1"], None
        for q in kcfg["q_grid"]:
            kp = params(kcfg, q, r_px2[src])
            res = run_condition(t, z, kp, G0_inv, px_per_m, breaks_for(valid, "C1"))
            rmse = error_stats(res["speed_f"] - true_speed)["rmse"]
            if np.isfinite(rmse) and (best is None or rmse < best[1]):
                best = (q, rmse)
        out[src] = best[0]
    return out


def screen_one(label: str, bounds: dict, name: str, root: str, ids: list[str], config_path):
    """One candidate on one dev set: per shot and source, stop counts and per-frame errors."""
    cv2.setNumThreads(1)
    cfg = load_config(config_path)
    kcfg, px_per_m = cfg["tracking"]["kalman"], cfg["stage_c"]["world_px_per_m"]
    rule = StopRuleParams.from_config(cfg["stop_rule"])
    iou, fps = cfg["evaluation"]["event_iou_threshold"], cfg["synthetic"]["fps"]
    dwell = cfg["rq3"]["definition_dwell_s"]

    def load(sid):
        fe, tr = R4.load_shot(Path(root) / sid)
        if name != "rq4":  # RQ3: a stop lasts T_d (label_stops); RQ4 takes every stop
            tr = tr | {"stops": label_stops(tr["stops"], dwell)[0]}
        return revalidate(fe, bounds), tr

    first = next(s for s in ids if s.startswith(("dev_plain", "dev_nominal")))
    fe_d, tr_d = load(first)
    how = ground_point_setting(cfg)
    r_px2 = {"auto": tracker_jitter_r(fe_d, tr_d, how), "gt": kcfg["r_gt_px"] ** 2}
    q = _tune_c1(fe_d, tr_d, kcfg, r_px2, px_per_m, how)
    rows, errors = [], {}
    for sid in ids:
        fe, tr = load(sid)
        t, G0_inv = fe["t"], np.linalg.inv(tr["G0"])
        valid = split_masks(fe, kcfg)
        true_pos = tr["world"][: len(t)] / px_per_m
        true_speed = tr["speed_world"][: len(t)] / px_per_m
        tables = {}
        for src in SOURCES:
            z = measurements(fe, tr, src, valid, how)["C1"]
            kp = params(kcfg, q[src], r_px2[src])
            res = run_condition(t, z, kp, G0_inv, px_per_m, breaks_for(valid, "C1"))
            tables[(src, "C1")] = trajectory_table(t, res)
            errors[(sid, src)] = (
                position_error(res["pos_s"], true_pos),
                res["speed_s"] - true_speed,
            )
        cands, stops, _, _ = evaluate_shot(sid, tr["stops"], fps, tables, rule, iou)
        cands, stops = pd.DataFrame(cands), pd.DataFrame(stops)

        def sel(df, src):  # a shot without candidates gives an empty frame without columns
            if df.empty:
                return df
            return df[(df["source"] == f"M-{src}") & (df["trajectory"] == "smoothed")]

        for src in SOURCES:
            s, c = sel(stops, src), sel(cands, src)
            rows.append(
                {
                    "candidate": label,
                    "set": name,
                    "shot": sid,
                    "source": f"M-{src}",
                    "q": q[src],
                    "c1_invalid": round(float(np.mean(fe["q_c1_valid"][1:] == 0)), 4),
                    "stops": len(s),
                    "counted": int(s["counted"].sum()) if len(s) else 0,
                    "tp": int(s["matched"].sum()) if len(s) else 0,
                    "fp": int(c["matched_stop"].isna().sum()) if len(c) else 0,
                }
            )
    return label, name, rows, errors


def f1_all(tp: int, fp: int, stops: int) -> float:
    """F1 with every stop in the denominator (one excluded for too few valid frames = a miss)."""
    return 2 * tp / (2 * tp + fp + (stops - tp)) if stops + fp else math.nan


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2))) if len(x) else math.nan


def common_errors(errors: dict, labels: list[str], name: str, ids: list[str]) -> dict:
    """M-auto / M-GT RMS position and speed error of each candidate on the frames that every
    candidate measures (smoothed), pooled over the set's shots."""
    out = {lab: {} for lab in labels}
    for src in SOURCES:
        pos = {lab: [] for lab in labels}
        spd = {lab: [] for lab in labels}
        for sid in ids:
            per = {lab: errors[(lab, name)][(sid, src)] for lab in labels}
            both_p = np.logical_and.reduce([np.isfinite(p) for p, _ in per.values()])
            both_s = np.logical_and.reduce([np.isfinite(s) for _, s in per.values()])
            for lab, (p, s) in per.items():
                pos[lab].append(p[both_p])
                spd[lab].append(s[both_s])
        for lab in labels:
            out[lab][f"M-{src}_pos_rms_m"] = round(_rms(np.concatenate(pos[lab])), 3)
            out[lab][f"M-{src}_speed_rms_ms"] = round(_rms(np.concatenate(spd[lab])), 3)
    return out


def screen(cands: dict, sets: dict, args) -> tuple[pd.DataFrame, pd.DataFrame]:
    jobs = [(lab, b, name, str(root), ids) for lab, b in cands.items()
            for name, (root, ids) in sets.items()]  # fmt: skip
    ctx = mp.get_context("spawn")
    rows, errors = [], {}
    with ProcessPoolExecutor(min(args.workers, len(jobs)), ctx) as pool:
        futures = [pool.submit(screen_one, *job, args.config) for job in jobs]
        for fut in futures:
            label, name, r, e = fut.result()
            rows += r
            errors[(label, name)] = e
    per_shot = pd.DataFrame(rows)
    labels = list(cands)
    common = {name: common_errors(errors, labels, name, ids) for name, (_, ids) in sets.items()}
    table = []
    for lab in labels:
        g = per_shot[per_shot["candidate"] == lab]
        row = {"candidate": lab, "min_inlier_ratio": cands[lab]["min_inlier_ratio"]}
        for name, h in [("all", g)] + list(g.groupby("set", sort=False)):
            for src, k in h.groupby("source", sort=False):
                tp, fp, n = int(k["tp"].sum()), int(k["fp"].sum()), int(k["stops"].sum())
                row |= {
                    f"{name}_{src}_excluded": n - int(k["counted"].sum()),
                    f"{name}_{src}_tp": tp,
                    f"{name}_{src}_fp": fp,
                    f"{name}_{src}_f1": round(f1_all(tp, fp, n), 3),
                }
            row[f"{name}_c1_invalid"] = round(float(h["c1_invalid"].mean()), 4)
            if name in common:
                row |= {f"{name}_{k}": v for k, v in common[name][lab].items()}
        table.append(row)
    return per_shot, pd.DataFrame(table)


def choose(table: pd.DataFrame, sets: list[str], max_regression: float) -> str:
    """Best dev M-auto stop F1 among candidates without an M-GT error regression on the common
    frames of any set; ties: fewer invalid frames, then the candidate nearest the current."""
    cur = table[table["candidate"] == "current"].iloc[0]
    keys = [f"{s}_M-gt_{m}" for s in sets for m in ("pos_rms_m", "speed_rms_ms")]
    ok = table[
        np.logical_and.reduce([table[k] <= cur[k] * (1 + max_regression) + 1e-9 for k in keys])
    ]
    best = ok[ok["all_M-auto_f1"] == ok["all_M-auto_f1"].max()]
    best = best[best["all_c1_invalid"] == best["all_c1_invalid"].min()]
    gap = (best["min_inlier_ratio"] - cur["min_inlier_ratio"]).abs()
    return str(best.loc[gap.idxmin(), "candidate"])


# ---------------------------------------------------------------- report


def write_report(path: Path, s: dict, flagged_df, auc_df, table) -> None:
    md = R4.markdown_table
    auc_wide = auc_df.pivot_table(
        index=["bad_step_px", "signal"], columns="set", values="auc", sort=False
    ).reset_index()
    per_set = ", ".join(f"{k} {v}" for k, v in s["shots_per_set"].items())
    lines = [
        "# C1 validity bounds from dev shots (generated by scripts/calibrate_c1_quality.py)",
        "",
        f"Dev shots: {s['dev_shots']} ({per_set}), "
        f"{s['frames']} frame-to-frame fits. Current bounds (`registration.quality`): "
        f"`{s['current']}`. Chosen C1 validity bounds: `{s['chosen']}` ({s['chosen_label']}).",
        "",
        "## What the current bounds flag, and the true step error (px, corner error)",
        "",
        md(flagged_df),
        "",
        "## AUC of each signal for steps worse than bad_step_px (0.5 = chance)",
        "",
        md(auc_wide),
        "",
        "## Screening on the dev back ends (A-1 split on, C1 smoothed, proposal rule)",
        "",
        "Errors (`*_pos_rms_m`, `*_speed_rms_ms`) on the frames every candidate measures. "
        "F1 counts a stop excluded for too few valid frames as a miss.",
        "",
        md(table),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    runinfo.configure(cfg, config_path=args.config, args=args)
    cc = cfg["c1_calibration"]
    args.workers = args.workers or cc["workers"]
    out = resolve(cfg["paths"]["outputs"]) / "c1_calibration"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    sets = {}
    for name, root in cc["front_ends"].items():
        root = resolve(root)
        ids = sorted(p.name for p in root.iterdir() if p.name.startswith("dev_"))
        if not ids:
            sys.exit(f"no dev front ends in {root}")
        sets[name] = (root, ids)  # dev_ only: never a test shot
    current = dict(cfg["registration"]["quality"])
    labels = cc["bad_step_px"]

    frames = frame_records(sets, current)
    frames.to_csv(out / "frames.csv.gz", index=False)
    flagged_df = flagged_summary(frames, labels)
    flagged_df.to_csv(out / "flagged.csv", index=False)
    auc_df = signal_auc(frames, labels)
    auc_df.to_csv(out / "signal_auc.csv", index=False)

    cands = {"current": current}
    for r in cc["grid"]["min_inlier_ratio"]:
        if r != current["min_inlier_ratio"]:
            cands[f"ratio {r:g}"] = current | {"min_inlier_ratio": r}
    per_shot, table = screen(cands, sets, args)
    per_shot.to_csv(out / "screen_per_shot.csv", index=False)
    table.to_csv(out / "screen.csv", index=False)
    label = choose(table, list(sets), cc["max_regression"])
    chosen = {k: v for k, v in cands[label].items() if v != current.get(k)}

    s = {
        "generated_s": round(time.perf_counter() - t0, 1),
        "front_ends": {k: str(v[0]) for k, v in sets.items()},
        "dev_shots": int(sum(len(v[1]) for v in sets.values())),
        "shots_per_set": {k: len(v[1]) for k, v in sets.items()},
        "frames": len(frames),
        "current": current,
        "chosen_label": label,
        "chosen": chosen,
        "max_regression": cc["max_regression"],
        "flagged": flagged_df.to_dict(orient="records"),
        "screen": table.to_dict(orient="records"),
    }
    (out / "summary.json").write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")
    (out / "chosen.yaml").write_text(
        yaml.safe_dump({"registration": {"quality_valid": chosen}}, sort_keys=False)
    )
    write_report(out / "report.md", s, flagged_df, auc_df, table)
    print(flagged_df[["set", "flagged", "passed_err_median_px", "flagged_err_median_px"]])
    cols = ["candidate", "all_c1_invalid", "all_M-auto_excluded", "all_M-auto_tp",
            "all_M-auto_fp", "all_M-auto_f1", "rq3_stress_M-gt_pos_rms_m",
            "rq3_stress_M-gt_speed_rms_ms"]  # fmt: skip
    print(table[cols].to_string(index=False))
    print(f"chose {label}: {chosen}  ({s['generated_s']} s)\nreport: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    cv2.setNumThreads(1)
    sys.exit(main())
