"""Compare Stage C errors of two runs that differ only in which frames count as registered (A-5).

A validity change (A-1's split) changes which frames are measured, so a run's position RMSE also
changes with which frames get scored. For every test shot of each set (``<root>/<set>/shots``,
cached front ends of rq3_synthetic.py / rq4_sweep.py) both runs go through the same back end as
their scripts (Kalman q / R tuned on that run's first plain / nominal dev shot, A-1 split per
the config) and the RTS-smoothed errors are compared on each run's own frames and on the frames
both runs measure. Positions in m, speeds in m/s (synthetic world).

Outputs: ``--out``/compare.csv (per set, source, condition and, for RQ4, factor and level) and a
markdown table on stdout.

Usage:  python scripts/compare_validity_runs.py BASE_ROOT NEW_ROOT --out DIR
            [--sets rq3_stress rq3 rq4] [--conditions C1 C2 C3] [--config FILE]
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rq4_sweep as R4

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.evaluation.trajectory import position_error
from aerialrace.pipeline.stage_c import (
    SOURCES,
    breaks_for,
    invalid_fractions,
    measurements,
    params,
    run_condition,
    split_masks,
    tracker_jitter_r,
    tune,
)
from aerialrace.reference.ground_point import setting as ground_point_setting


def errors_of(root: Path, ids: list[str], conditions, config_path) -> dict:
    """(shot, source, condition) -> (position error, speed error, invalid fraction) per frame."""
    cfg = load_config(config_path)
    kcfg, px_per_m = cfg["tracking"]["kalman"], cfg["stage_c"]["world_px_per_m"]
    first = sorted(
        p.name for p in root.iterdir() if p.name.startswith(("dev_plain", "dev_nominal"))
    )
    fe_d, tr_d = R4.load_shot(root / first[0])
    how = ground_point_setting(cfg)
    r_px2 = {"auto": tracker_jitter_r(fe_d, tr_d, how), "gt": kcfg["r_gt_px"] ** 2}
    q = tune(fe_d, tr_d, kcfg, r_px2, px_per_m, how)
    out = {}
    for sid in ids:
        fe, tr = R4.load_shot(root / sid)
        t, G0_inv = fe["t"], np.linalg.inv(tr["G0"])
        valid = split_masks(fe, kcfg)
        inv = invalid_fractions(fe) or {}
        true_pos = tr["world"][: len(t)] / px_per_m
        true_speed = tr["speed_world"][: len(t)] / px_per_m
        for src in SOURCES:
            z_all = measurements(fe, tr, src, valid, how)
            for c in conditions:
                kp = params(kcfg, q[f"{src}/{c}"]["q"], r_px2[src])
                res = run_condition(t, z_all[c], kp, G0_inv, px_per_m, breaks_for(valid, c))
                out[(sid, src, c)] = (
                    position_error(res["pos_s"], true_pos),
                    res["speed_s"] - true_speed,
                    inv.get(c, math.nan),
                )
    return out


def _job(root: str, ids: list[str], conditions, config_path) -> dict:
    cv2.setNumThreads(1)
    return errors_of(Path(root), ids, conditions, config_path)


def _rms(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return round(float(np.sqrt(np.mean(x**2))), 3) if len(x) else math.nan


def group_of(set_name: str, sid: str) -> tuple[str, str]:
    """RQ4: (factor, level) of a test shot id ``test_<factor>_<level>_s<k>``; RQ3: the family."""
    body = sid.split("_", 1)[1].rsplit("_s", 1)[0]
    if set_name != "rq4":
        return "all", "all"
    if body == "nominal":
        return "nominal", "nominal"
    for f in R4.FACTOR_NAMES:
        if body.startswith(f + "_"):
            return f, body[len(f) + 1 :]
    return body, ""


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=["rq3_stress", "rq3", "rq4"])
    ap.add_argument("--conditions", nargs="+", default=["C1"])
    ap.add_argument("--config", default=None, help="back-end settings (kalman), as both runs")
    args = ap.parse_args()
    args.out = resolve(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    runinfo.configure(
        load_config(args.config), roots=[args.out], config_path=args.config, args=args
    )
    jobs, ids_of = [], {}
    for name in args.sets:
        roots = [resolve(r) / name / "shots" for r in (args.base, args.new)]
        ids = sorted(p.name for p in roots[0].iterdir() if p.name.startswith("test_"))
        ids_of[name] = ids
        jobs += [(name, tag, str(r)) for tag, r in zip(("base", "new"), roots, strict=True)]
    with ProcessPoolExecutor(min(8, len(jobs)), mp.get_context("spawn")) as pool:
        futures = {
            (name, tag): pool.submit(_job, root, ids_of[name], args.conditions, args.config)
            for name, tag, root in jobs
        }
        res = {k: f.result() for k, f in futures.items()}
    rows = []
    for name in args.sets:
        base, new = res[(name, "base")], res[(name, "new")]
        groups: dict = {}
        for sid in ids_of[name]:
            groups.setdefault(group_of(name, sid), []).append(sid)
        for (factor, level), sids in groups.items():
            for src in SOURCES:
                for c in args.conditions:
                    acc = {k: [] for k in ("pb", "pn", "pcb", "pcn", "sb", "sn", "scb", "scn")}
                    inv_b, inv_n = [], []
                    for sid in sids:
                        pb, sb, ib = base[(sid, src, c)]
                        pn, sn, i_n = new[(sid, src, c)]
                        both_p = np.isfinite(pb) & np.isfinite(pn)
                        both_s = np.isfinite(sb) & np.isfinite(sn)
                        acc["pb"].append(pb), acc["pn"].append(pn)
                        acc["pcb"].append(pb[both_p]), acc["pcn"].append(pn[both_p])
                        acc["sb"].append(sb), acc["sn"].append(sn)
                        acc["scb"].append(sb[both_s]), acc["scn"].append(sn[both_s])
                        inv_b.append(ib), inv_n.append(i_n)
                    r = {k: _rms(np.concatenate(v)) for k, v in acc.items()}
                    rows.append(
                        {
                            "set": name,
                            "factor": factor,
                            "level": level,
                            "source": f"M-{src}",
                            "condition": c,
                            "shots": len(sids),
                            "invalid_base": round(float(np.nanmean(inv_b)), 4),
                            "invalid_new": round(float(np.nanmean(inv_n)), 4),
                            "pos_rmse_base": r["pb"],
                            "pos_rmse_new": r["pn"],
                            "pos_rmse_common_base": r["pcb"],
                            "pos_rmse_common_new": r["pcn"],
                            "speed_rmse_base": r["sb"],
                            "speed_rmse_new": r["sn"],
                            "speed_rmse_common_base": r["scb"],
                            "speed_rmse_common_new": r["scn"],
                        }
                    )
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "compare.csv", index=False)
    print(R4.markdown_table(df))
    return 0


if __name__ == "__main__":
    cv2.setNumThreads(1)
    sys.exit(main())
