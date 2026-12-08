"""Calibrate the C2 / C3 direct-registration quality bounds on dev shots only (task A-4).

``registration.direct`` decides twice per frame: whether the frame -> keyframe fit (C2) is
used or the chained prediction is kept, and, with tracking.kalman.split_on_invalid (A-1),
whether the frame gives a measurement at all. Under noise and blur its inlier-ratio bound flagged
most frames of the RQ3 stress shots although they were as accurate as the frames it passed.

This script measures what each bound catches. Every dev shot (``direct_calibration.dev_sets``:
the RQ4 dev shot at every level of every factor, the RQ3 dev seeds nominal and with
``rq3.stress``; never a test shot) is rendered in memory and registered once with permissive
bounds (every fit that succeeds is used), recording per frame the signals the bounds test
(inliers, inlier ratio, RMS residual, overlap, correction) and the true corner error of the fit
H_{k<-t} and of the prediction it started from. A fit is bad when its error exceeds
``bad_fit_px``. Every combination in ``grid`` is then scored on those frames: the share of bad
fits it flags (caught) and of good fits it flags (false flags). The chosen bounds catch the most
bad fits with at most ``max_false_flag`` false flags (ties: fewer false flags, then the grid
point nearest the current bounds). Keyframe -> reference fits (C3 anchors) are scored too.

Outputs (outputs/direct_calibration/; --max-frames runs go to outputs/direct_calibration_quick/):
  shots/<set>/<shot>.npz, .json   per-frame records and their spec (cache; --reuse)
  frames.csv.gz, anchors.csv.gz    every frame -> keyframe fit and keyframe -> reference fit
  signal_auc.csv                   AUC of each signal for bad fits, per dev set
  grid.csv                         every combination: caught / false flags, per dev set
  chosen.yaml                      the chosen registration.direct block
  report.md, summary.json

Usage:  python scripts/calibrate_direct_quality.py [--workers N] [--reuse] [--analyse-only]
                                                   [--max-frames N]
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
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rq3_synthetic as R3
import rq4_sweep as R4
import yaml
from tqdm import tqdm

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.events.stop_rule import StopRuleParams
from aerialrace.pipeline.stage_c import tracker_jitter_r, truth_from_sequence, tune
from aerialrace.pipeline.stage_d import evaluate_shot
from aerialrace.reference.ground_point import setting as ground_point_setting
from aerialrace.registration.chains import ChainedRegistrar, _norm
from aerialrace.registration.homography import corner_error
from aerialrace.synthetic.generator import SyntheticSequence
from aerialrace.synthetic.stop_events import label_stops
from aerialrace.tracking.tracker import car_mask

SIGNALS = ("n_inliers", "inlier_ratio", "rms_px", "overlap", "correction_px")
BOUNDS = {  # bound -> (signal, the side that flags)
    "min_inliers": ("n_inliers", "below"),
    "min_inlier_ratio": ("inlier_ratio", "below"),
    "max_rms_px": ("rms_px", "above"),
    "min_overlap": ("overlap", "below"),
    "max_correction_px": ("correction_px", "above"),
}
PERMISSIVE = {
    "min_overlap": 0.0,
    "min_inliers": 0,
    "min_inlier_ratio": 0.0,
    "max_rms_px": 1e9,
    "max_correction_px": 1e9,
}


def dev_shots(cfg: dict, sets: list[str]) -> dict[str, tuple[str, R4.Shot]]:
    """Dev shots of the requested sets, keyed ``<set>/<shot id>``."""
    out = {}
    for name in sets:
        if name == "rq4":
            shots, _ = R4.build_shots(cfg, list(cfg["rq4"]["factors"]), with_dev=True)
        elif name in ("rq3", "rq3_stress"):
            shots, _ = R3.build_shots(cfg, stress=name == "rq3_stress")
        else:
            raise ValueError(f"unknown dev set {name!r}: rq4 | rq3 | rq3_stress")
        for sid, shot in shots.items():
            if shot.role == "dev":
                out[f"{name}/{sid}"] = (name, shot)
    return out


def settings(cfg: dict, max_frames) -> dict:
    reg = cfg["registration"] | cfg["stage_c"]["registration"]
    validity = ("direct_valid", "quality_valid")  # not recorded here
    reg = {k: v for k, v in reg.items() if k not in validity}
    return {
        "registration": reg | {"direct": PERMISSIVE},
        "car_mask_dilation_px": reg["car_mask_dilation_px"],
        "frame_size": cfg["synthetic"]["frame_size"],
        "fps": cfg["synthetic"]["fps"],
        "max_frames": max_frames,
    }


# ---------------------------------------------------------------- records (parallel)


def _fit_record(res, err_fit: float, err_pred: float) -> dict:
    return {
        "fit_ok": res.fit_ok,
        "n_inliers": res.n_inliers,
        "inlier_ratio": res.inlier_ratio,
        "rms_px": res.rms_px,
        "overlap": res.overlap,
        "correction_px": res.correction_px,
        "err_fit_px": err_fit,
        "err_pred_px": err_pred,
    }


def _file(root: Path, key: str, suffix: str) -> Path:
    """``root/<key><suffix>``; not with_suffix, which takes the "0.05" of a level for one."""
    return root / f"{key}{suffix}"


def record_shot(key: str, scenario: dict, out_dir: str, max_frames) -> dict:
    """Register one shot with permissive bounds; per frame the fit's signals and true errors."""
    cfg, bg = R4._WORKER["cfg"], R4._WORKER["bg"]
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
    H_ref = truth["H_ref"]
    n = min(seq.n_frames, max_frames or seq.n_frames)
    chain = ChainedRegistrar(st["registration"], seq.fps)
    frames, anchors = [], []
    for i in range(n):
        img = seq.render(i).image
        size = (img.shape[1], img.shape[0])
        mask = car_mask(img.shape, tuple(truth["box"][i]), st["car_mask_dilation_px"])
        if i == 0:
            chain.start(img, mask)
            continue
        H_kt, key = chain.H_kt.copy(), chain.key_idx
        step = chain.step(img, mask)
        res = step.to_key
        true_kt = _norm(np.linalg.inv(H_ref[key]) @ H_ref[i])
        pred = _norm(H_kt @ step.pair.H)
        err_fit = corner_error(res.H, true_kt, size) if res.fit_ok else math.nan
        rec = _fit_record(res, err_fit, corner_error(pred, true_kt, size))
        frames.append({"frame": i, "keyframe": key, "is_keyframe": step.is_keyframe, **rec})
        if step.anchor is not None:
            a = step.anchor
            err = corner_error(a.H, H_ref[i], size) if a.fit_ok else math.nan
            anchors.append({"frame": i, **_fit_record(a, err, math.nan)})
    out = Path(out_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(frames).to_csv(_file(out.parent, out.name, ".csv.gz"), index=False)
    pd.DataFrame(anchors).to_csv(_file(out.parent, out.name, ".anchors.csv.gz"), index=False)
    spec = json.dumps({"scenario": scenario, **st}, indent=1)
    _file(out.parent, out.name, ".json").write_text(spec)
    return {"shot": key, "runtime_s": round(time.perf_counter() - t0, 1), "frames": n}


def cached(out: Path, scenario: dict, st: dict) -> bool:
    spec = _file(out.parent, out.name, ".json")
    if not (_file(out.parent, out.name, ".csv.gz").exists() and spec.exists()):
        return False
    want = json.loads(json.dumps({"scenario": scenario, **st}))
    return json.loads(spec.read_text()) == want


def record_all(shots: dict, root: Path, cfg: dict, args) -> None:
    st = settings(cfg, args.max_frames)
    todo = [
        k for k, (_, s) in shots.items() if not (args.reuse and cached(root / k, s.scenario, st))
    ]
    print(f"{len(shots)} dev shots, {len(shots) - len(todo)} cached, {len(todo)} to run")
    if not todo:
        return
    ctx = mp.get_context("spawn")
    workers = max(1, min(args.workers, len(todo)))
    with ProcessPoolExecutor(workers, ctx, R4._init_worker, (args.config,)) as pool:
        slow_first = sorted(todo, key=lambda k: -shots[k][1].scenario.get("blur_samples", 1))
        futures = {
            pool.submit(record_shot, k, shots[k][1].scenario, str(root / k), args.max_frames): k
            for k in slow_first
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="shots", unit="shot"):
            fut.result()


def load_records(shots: dict, root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames, anchors = [], []
    for k, (name, _) in shots.items():
        meta = {"set": name, "shot": k.split("/", 1)[1]}
        frames.append(pd.read_csv(_file(root, k, ".csv.gz")).assign(**meta))
        a = _file(root, k, ".anchors.csv.gz")
        try:
            anchors.append(pd.read_csv(a).assign(**meta))
        except pd.errors.EmptyDataError:  # a short quick run may have no new keyframe
            pass
    return pd.concat(frames, ignore_index=True), pd.concat(anchors, ignore_index=True)


# ---------------------------------------------------------------- calibration


def flags(df: pd.DataFrame, bounds: dict) -> np.ndarray:
    """Which fits these bounds reject (a failed fit always is)."""
    out = ~df["fit_ok"].to_numpy(bool)
    for name, value in bounds.items():
        if value is None:
            continue
        sig, side = BOUNDS[name]
        x = df[sig].to_numpy(float)
        out |= (x < value) if side == "below" else (x > value)
    return out


def bad_fits(df: pd.DataFrame, bad_px: float) -> np.ndarray:
    err = df["err_fit_px"].to_numpy(float)
    return ~df["fit_ok"].to_numpy(bool) | ~np.isfinite(err) | (err > bad_px)


def rates(flag: np.ndarray, bad: np.ndarray) -> dict:
    n_bad, n_good = int(bad.sum()), int((~bad).sum())
    return {
        "flagged": round(float(flag.mean()), 4) if len(flag) else math.nan,
        "caught": round(float(flag[bad].mean()), 4) if n_bad else math.nan,
        "false_flags": round(float(flag[~bad].mean()), 4) if n_good else math.nan,
        "bad_fits": n_bad,
        "fits": len(flag),
    }


def grid_points(grid: dict) -> list[dict]:
    names = list(grid)
    return [dict(zip(names, vals, strict=True)) for vals in itertools.product(*grid.values())]


def score_grid(frames: pd.DataFrame, grid: dict, bad_px: float) -> pd.DataFrame:
    bad = bad_fits(frames, bad_px)
    sets = {name: (frames["set"] == name).to_numpy() for name in frames["set"].unique()}
    rows = []
    for point in grid_points(grid):
        f = flags(frames, point)
        row = {**{k: ("none" if v is None else v) for k, v in point.items()}, **rates(f, bad)}
        for name, m in sets.items():
            r = rates(f[m], bad[m])
            row |= {f"{name}_caught": r["caught"], f"{name}_false_flags": r["false_flags"]}
        rows.append(row)
    return pd.DataFrame(rows)


def _distance(point: dict, current: dict, grid: dict) -> int:
    """Grid steps between ``point`` and the current bounds (a value off the grid: its nearest)."""

    def idx(name, v):
        vals = grid[name]
        if v in vals:
            return vals.index(v)
        num = [(abs(x - v), i) for i, x in enumerate(vals) if x is not None]
        return min(num)[1] if num and v is not None else len(vals) - 1

    return sum(abs(idx(k, point[k]) - idx(k, current.get(k))) for k in grid)


def choose(scored: pd.DataFrame, grid: dict, current: dict, max_false: float) -> dict:
    ok = scored[scored["false_flags"] <= max_false]
    if ok.empty:
        raise SystemExit(f"no grid point flags at most {max_false:.1%} of good fits")
    best = ok["caught"].max()
    top = ok[ok["caught"] == best]
    top = top[top["false_flags"] == top["false_flags"].min()]
    points = [{k: (None if r[k] == "none" else r[k]) for k in grid} for _, r in top.iterrows()]
    pick = min(points, key=lambda p: _distance(p, current, grid))
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in pick.items()}


def signal_auc(frames: pd.DataFrame, bad_px: float) -> pd.DataFrame:
    """AUC of each signal (oriented so that higher = worse) for bad fits, per dev set."""
    rows = []
    ok = frames[frames["fit_ok"].astype(bool)]
    for name, g in [("all", ok)] + list(ok.groupby("set", sort=False)):
        bad = bad_fits(g, bad_px).astype(float)
        for sig in SIGNALS:
            side = next(s for b, (x, s) in BOUNDS.items() if x == sig)
            x = g[sig].to_numpy(float)
            rows.append(
                {
                    "set": name,
                    "signal": sig,
                    "auc": round(R4.auc(-x if side == "below" else x, bad), 3),
                    "bad_fits": int(bad.sum()),
                    "fits": len(g),
                }
            )
    return pd.DataFrame(rows)


def by_level(frames: pd.DataFrame, bounds: dict[str, dict], bad_px: float) -> pd.DataFrame:
    """Per dev shot: bad fits, and what each set of bounds flags."""
    rows = []
    for (name, shot), g in frames.groupby(["set", "shot"], sort=False):
        bad = bad_fits(g, bad_px)
        row = {
            "set": name,
            "shot": shot,
            "bad_fit_share": round(float(bad.mean()), 4),
            "err_fit_median_px": round(float(g["err_fit_px"].median()), 3),
            "inlier_ratio_median": round(float(g["inlier_ratio"].median()), 3),
        }
        for label, b in bounds.items():
            f = flags(g, b)
            row[f"{label}_flagged"] = round(float(f.mean()), 4)
            row[f"{label}_caught"] = rates(f, bad)["caught"]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- screening on dev back ends


def revalidate(fe: dict, bounds: dict, before: dict) -> dict:
    """``fe`` with C2's validity under ``bounds``, from the signals cached with ``before``.

    The overlap is not cached: both must use the same ``min_overlap``, and a frame that failed
    before for a reason the cached signals do not explain (low overlap) still fails. The front
    end itself (which fits it used) stays as run with ``before``."""
    if bounds["min_overlap"] != before["min_overlap"]:
        raise ValueError("revalidate needs the min_overlap the front end ran with")
    ins, ratio, rms, corr = (
        np.asarray(fe[f"q_c2_{k}"], float)
        for k in ("inliers", "inlier_ratio", "rms_px", "correction_px")
    )

    def passes(b):
        ok = np.isfinite(rms)  # a failed fit has an infinite residual
        for name, x, side in (
            ("min_inliers", ins, "below"),
            ("min_inlier_ratio", ratio, "below"),
            ("max_rms_px", rms, "above"),
            ("max_correction_px", corr, "above"),
        ):
            if b.get(name) is not None:
                ok &= (x >= b[name]) if side == "below" else (x <= b[name])
        return ok

    old = np.asarray(fe["q_c2_valid"], float)
    unexplained = (old == 0) & passes(before)
    new = (passes(bounds) & ~unexplained).astype(float)
    new[~np.isfinite(old)] = np.nan  # frame 0: no fit
    return fe | {"q_c2_valid": new}


def screen_one(label: str, bounds: dict, config_path, sets: dict) -> list[dict]:
    """Dev stop counts (M-auto, C2, smoothed, proposal rule) with A-1's split under ``bounds``.

    ``sets``: dev set -> (front-end root, dev shot ids). Kalman q / R are tuned per set on its
    first plain / nominal dev shot, as rq3_synthetic.py and rq4_sweep.py do."""
    cv2.setNumThreads(1)
    cfg = load_config(config_path)
    before = cfg["registration"]["direct"]
    kcfg, px_per_m = cfg["tracking"]["kalman"], cfg["stage_c"]["world_px_per_m"]
    rule = StopRuleParams.from_config(cfg["stop_rule"])
    iou, fps = cfg["evaluation"]["event_iou_threshold"], cfg["synthetic"]["fps"]
    dwell = cfg["rq3"]["definition_dwell_s"]
    rows = []
    for name, (root, ids) in sets.items():
        loaded = {}
        for sid in ids:
            fe, tr = R4.load_shot(Path(root) / sid)
            if name != "rq4":  # RQ3: a stop lasts T_d (label_stops); RQ4 takes every stop
                tr = tr | {"stops": label_stops(tr["stops"], dwell)[0]}
            loaded[sid] = (revalidate(fe, bounds, before), tr)
        first = next(s for s in ids if s.startswith(("dev_plain", "dev_nominal")))
        fe_d, tr_d = loaded[first]
        how = ground_point_setting(cfg)
        r_px2 = {"auto": tracker_jitter_r(fe_d, tr_d, how), "gt": kcfg["r_gt_px"] ** 2}
        tuned = {"r_px2": r_px2, "q": tune(fe_d, tr_d, kcfg, r_px2, px_per_m, how)}
        for sid, (fe, tr) in loaded.items():
            tables = R3.tables_for(fe, tr, tuned, cfg)
            core = {("auto", "C2"): tables[("auto", "C2")]}
            cands, stops, metrics, _ = evaluate_shot(sid, tr["stops"], fps, core, rule, iou)
            cands, stops = pd.DataFrame(cands), pd.DataFrame(stops)
            sel = lambda df: df[df["trajectory"] == "smoothed"] if len(df) else df  # noqa: E731
            cands, stops = sel(cands), sel(stops)
            valid = np.asarray(fe["q_c2_valid"], float)[1:]
            rows.append(
                {
                    "candidate": label,
                    "set": name,
                    "shot": sid,
                    "stops": len(stops),
                    "counted": int(stops["counted"].sum()) if len(stops) else 0,
                    "tp": int(stops["matched"].sum()) if len(stops) else 0,
                    "fp": int(cands["matched_stop"].isna().sum()) if len(cands) else 0,
                    "c2_invalid": round(float(np.mean(valid == 0)), 4),
                }
            )
    return rows


def f1_all(tp: int, fp: int, stops: int) -> float:
    """F1 with every stop in the denominator (one excluded for too few valid frames = a miss)."""
    return 2 * tp / (2 * tp + fp + (stops - tp)) if stops + fp else math.nan


def screen(cands: dict[str, dict], cfg: dict, args) -> pd.DataFrame:
    sc, sets = cfg["direct_calibration"]["screen"], {}
    for name, root in sc["front_ends"].items():
        root = resolve(root)
        ids = sorted(p.name for p in root.iterdir() if p.name.startswith("dev_"))
        sets[name] = (str(root), ids)
    ctx = mp.get_context("spawn")
    rows = []
    with ProcessPoolExecutor(min(args.workers, len(cands)), ctx) as pool:
        futures = [pool.submit(screen_one, k, b, args.config, sets) for k, b in cands.items()]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="screen", unit="bounds"):
            rows += fut.result()
    return pd.DataFrame(rows)


def screen_table(per_shot: pd.DataFrame, cands: dict, frames: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, g in per_shot.groupby("candidate", sort=False):
        row = {"candidate": label, **{k: ("none" if v is None else v) for k, v in
                                      cands[label].items()}}  # fmt: skip
        row["flagged_fits"] = round(float(flags(frames, cands[label]).mean()), 4)
        for name, h in [("all", g)] + list(g.groupby("set", sort=False)):
            tp, fp, n = int(h["tp"].sum()), int(h["fp"].sum()), int(h["stops"].sum())
            row |= {
                f"{name}_stops": n,
                f"{name}_excluded": n - int(h["counted"].sum()),
                f"{name}_tp": tp,
                f"{name}_fp": fp,
                f"{name}_f1": round(f1_all(tp, fp, n), 3),
            }
        rows.append(row)
    return pd.DataFrame(rows)


def write_report(path: Path, s: dict, auc_df, levels, anchors_tab) -> None:
    md = R4.markdown_table
    cur, new = s["current"], s["chosen"]
    lines = [
        "# registration.direct bounds from dev shots (generated by "
        "scripts/calibrate_direct_quality.py)",
        "",
        f"Dev shots: {s['dev_shots']} "
        f"({', '.join(f'{k} {v}' for k, v in s['shots_per_set'].items())}), "
        f"{s['fits']} frame -> keyframe fits. A fit is bad when its corner error vs. the true "
        f"H_(k<-t) exceeds {s['bad_fit_px']} px: {s['bad_fits']} bad fits. "
        + (
            "Chosen by the dev back ends (screening below): the best dev stop F1 with A-1's "
            "split, excluded stops counted as misses; ties: fewer flagged fits, then nearest "
            "the current bounds. Keyframe -> reference rows come from the permissive pass, "
            "where every anchor was used, so later anchors start from poor seeds."
            if s["chosen_by"] != "per-frame rule"
            else f"Chosen = most bad fits caught with at most {s['max_false_flag']:.1%} of good "
            "fits flagged."
        ),
        "",
        f"Current bounds: `{cur['bounds']}`",
        f"Chosen bounds:  `{new['bounds']}`",
        "",
        "| bounds | set | flagged | caught (bad fits flagged) | false flags (good fits flagged) |",
        "|---|---|---|---|---|",
    ]
    for label in ("current", "chosen"):
        for name, r in s[label]["by_set"].items():
            lines.append(
                f"| {label} | {name} | {r['flagged']:.3f} | {r['caught']:.3f} | "
                f"{r['false_flags']:.3f} |"
            )
    lines += [
        "",
        "## Screening on the dev back ends (A-1 split on, M-auto C2 smoothed, proposal rule)",
        "",
        s["screen_md"] or "(not run: --screen)",
        "",
        "## AUC of each signal for bad fits (0.5 = chance)",
        "",
        md(auc_df.pivot(index="signal", columns="set", values="auc").reset_index()),
        "",
        "## The choice for other bad-fit labels",
        "",
        md(pd.DataFrame(s["label_sweep"])) if s["label_sweep"] else "(no label_sweep_px)",
        "",
        "## Keyframe -> reference fits (C3 anchors)",
        "",
        md(anchors_tab),
        "",
        "## Per dev shot",
        "",
        md(levels),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--reuse", action="store_true", help="reuse cached records that match")
    ap.add_argument("--analyse-only", action="store_true", help="only cached records")
    ap.add_argument("--max-frames", type=int, default=None, help="stop early (quick test)")
    ap.add_argument("--screen", action="store_true", help="choose by the dev back ends")
    args = ap.parse_args()
    cfg = load_config(args.config)
    runinfo.configure(cfg, config_path=args.config, args=args)
    dc = cfg["direct_calibration"]
    args.workers = args.workers or dc["workers"]
    name = "direct_calibration" + ("_quick" if args.max_frames is not None else "")
    root = resolve(cfg["paths"]["outputs"]) / name
    shot_root = root / "shots"
    shot_root.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    shots = dev_shots(cfg, dc["dev_sets"])
    if any(s.role != "dev" for _, s in shots.values()):  # never calibrate on test shots
        raise AssertionError("a test shot in the calibration set")
    st = settings(cfg, args.max_frames)
    if args.analyse_only:
        missing = [k for k, (_, s) in shots.items() if not cached(shot_root / k, s.scenario, st)]
        if missing:
            sys.exit(f"{len(missing)} shots not recorded (e.g. {missing[0]}): run without it")
    else:
        record_all(shots, shot_root, cfg, args)
    frames, anchors = load_records(shots, shot_root)
    frames.to_csv(root / "frames.csv.gz", index=False)
    anchors.to_csv(root / "anchors.csv.gz", index=False)

    bad_px, grid = dc["bad_fit_px"], dc["grid"]
    current = {k: cfg["registration"]["direct"][k] for k in grid}
    scored = score_grid(frames, grid, bad_px)
    scored.to_csv(root / "grid.csv", index=False)
    chosen = choose(scored, grid, current, dc["max_false_flag"])
    bad = bad_fits(frames, bad_px)

    def summary_of(bounds):
        f = flags(frames, bounds)
        by_set = {"all": rates(f, bad)}
        for nm in frames["set"].unique():
            m = (frames["set"] == nm).to_numpy()
            by_set[nm] = rates(f[m], bad[m])
        fb = flags(frames, bounds) & bad
        pred_better = frames["err_pred_px"].to_numpy(float) < frames["err_fit_px"].to_numpy(float)
        return {
            "bounds": bounds,
            "by_set": by_set,
            # a flagged fit falls back to the prediction: how often that is the better H
            "prediction_better_when_flagged_bad": round(float(pred_better[fb].mean()), 4)
            if fb.any()
            else math.nan,
        }

    sweep = []  # how the choice depends on where "bad" starts
    for px in dc.get("label_sweep_px", []):
        b = bad_fits(frames, px)
        pick = choose(score_grid(frames, grid, px), grid, current, dc["max_false_flag"])
        sweep.append({"bad_fit_px": px, "bad_fits": int(b.sum()), **pick,
                      **{k: v for k, v in rates(flags(frames, pick), b).items()
                         if k in ("flagged", "caught", "false_flags")}})  # fmt: skip
    screen_md, screened = "", None
    if args.screen:
        cands = {"current": current}
        for px in dc.get("label_sweep_px", []):
            for budget in dc["screen"]["budgets"]:
                pick = choose(score_grid(frames, grid, px), grid, current, budget)
                if pick not in cands.values():
                    cands[f"{px:g}px/{budget:.0%}"] = pick
        per_shot = screen(cands, cfg, args)
        per_shot.to_csv(root / "screen_per_shot.csv", index=False)
        screened = screen_table(per_shot, cands, frames)
        screened.to_csv(root / "screen.csv", index=False)
        screen_md = R4.markdown_table(screened)
        best = screened[screened["all_f1"] == screened["all_f1"].max()]
        best = best[best["flagged_fits"] == best["flagged_fits"].min()]
        label = min(best["candidate"], key=lambda k: _distance(cands[k], current, grid))
        chosen = cands[label]
        print(f"screen: chose {label} {chosen}")
    auc_df = signal_auc(frames, bad_px)
    auc_df.to_csv(root / "signal_auc.csv", index=False)
    levels = by_level(frames, {"current": current, "chosen": chosen}, bad_px)  # final choice
    abad = bad_fits(anchors, bad_px)
    anchors_tab = pd.DataFrame(
        [{"bounds": lab, **rates(flags(anchors, b), abad)} for lab, b in
         (("current", current), ("chosen", chosen))]
    )  # fmt: skip
    s = {
        "generated_s": round(time.perf_counter() - t0, 1),
        "dev_sets": dc["dev_sets"],
        "dev_shots": len(shots),
        "shots_per_set": frames.groupby("set")["shot"].nunique().to_dict(),
        "fits": len(frames),
        "bad_fit_px": bad_px,
        "bad_fits": int(bad.sum()),
        "max_false_flag": dc["max_false_flag"],
        "grid": grid,
        "current": summary_of(current),
        "chosen": summary_of(chosen),
        "anchors": anchors_tab.to_dict(orient="records"),
        "label_sweep": sweep,
        "chosen_by": "dev back-end screening" if screened is not None else "per-frame rule",
        "screen_md": screen_md,
        "max_frames": args.max_frames,
    }
    (root / "summary.json").write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")
    keep = {k: v for k, v in cfg["registration"]["direct"].items() if k not in chosen}
    (root / "chosen.yaml").write_text(
        yaml.safe_dump({"registration": {"direct": keep | chosen}}, sort_keys=False)
    )
    write_report(root / "report.md", s, auc_df, levels, anchors_tab)
    print(json.dumps({k: s[k] for k in ("fits", "bad_fits")}, indent=1))
    print("current", json.dumps(s["current"]["by_set"]["all"]))
    print("chosen ", json.dumps(chosen), json.dumps(s["chosen"]["by_set"]["all"]))
    print(f"report: {root / 'report.md'}")
    return 0


if __name__ == "__main__":
    cv2.setNumThreads(1)
    sys.exit(main())
