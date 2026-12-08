"""RQ4 on real footage: do the quality signals predict failures? (task E-3)

    python scripts/rq4_real.py [--entries shot01 ...] [--test-shot] [--include-unreviewed]

On every annotated keyframe of a real run (``evaluation.real_keyframes``: errors and signals of
the same run of scripts/run_real_shot.py), two failure labels (config ``failures``, car sizes):

- reg: C2's landmark transfer error > ``reg_car_sizes``;
- track: the M-auto C2 smoothed position error minus the registration error at the tyre centroid
  (what tracking and the ground-point proxy add) > ``pos_car_sizes``;

and the ROC AUC of each signal of rq4_sweep.py (``evaluation.predictors.auc``: P(signal of a
failure > signal of a good keyframe)), next to the synthetic AUC of the same signal and label
(outputs/rq4/signal_auc.csv, factor "all"; "reg" there = C2 corner error, "track" = CSRT IoU <
0.3). With a dozen keyframes per shot and few failures, an AUC is a rough indication; every row
gives its numbers of failures and keyframes. ``--include-unreviewed``: a dry run (DRAFT).

Outputs (outputs/rq4_real/): keyframes.csv, auc.csv (per stratum and split role), summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.evaluation.predictors import auc
from aerialrace.evaluation.real_keyframes import keyframe_table
from aerialrace.landmarks import LandmarkSet
from aerialrace.shots import ShotRegistryError, load_shots, use_shot

SIGNALS = (
    "c1_outliers",
    "c1_residual",
    "c1_flagged",
    "c2_outliers",
    "c2_residual",
    "c2_flagged",
    "c2_correction",
    "csrt_failed",
    "nis",
    "gated",
)


def labels(df: pd.DataFrame, fc: dict) -> pd.DataFrame:
    cs = df["car_size_px"]
    out = df.copy()
    out["reg"] = (df["reg_e_C2"] / cs > fc["reg_car_sizes"]).where(df["reg_e_C2"].notna())
    track = (df["pos_e_C2"] - df["mgt_C2"]) / cs
    out["track"] = (track > fc["pos_car_sizes"]).where(track.notna())
    return out


def auc_table(df: pd.DataFrame, synthetic: pd.DataFrame | None) -> pd.DataFrame:
    rows = []
    for lab in ("reg", "track"):
        y = df[lab].astype(float)
        for sig in SIGNALS:
            x = df[sig].astype(float)
            ok = x.notna() & y.notna()
            syn = None
            if synthetic is not None:
                m = synthetic[(synthetic["label"] == lab) & (synthetic["signal"] == sig)]
                syn = float(m["auc"].iloc[0]) if len(m) else None
            rows.append(
                {
                    "label": lab,
                    "signal": sig,
                    "auc_real": auc(x[ok], y[ok]),
                    "failures": int(y[ok].sum()),
                    "keyframes": int(ok.sum()),
                    "auc_synthetic": syn,
                }
            )
    return pd.DataFrame(rows)


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--entries", nargs="+", default=None)
    ap.add_argument("--test-shot", action="store_true")
    ap.add_argument("--include-unreviewed", action="store_true", help="dry run: never a result")
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = resolve(cfg["paths"]["outputs"]) / (
        "rq4_real_draft" if args.include_unreviewed else "rq4_real"
    )
    runinfo.configure(cfg, roots=[root], config_path=args.config, args=args)
    reg = load_shots()
    entries = args.entries or [n for n in cfg["real_shots"] if n in reg.shots]
    tables = []
    for name in entries:
        shot = reg.shots.get(name)
        run = resolve(cfg["paths"]["outputs"]) / "real" / name
        if shot is None or not (run / "front_end.npz").exists():
            print(f"{name}: no run of scripts/run_real_shot.py for a shot's own target; skipped")
            continue
        if cfg["real_shots"][name].get("reference") == "local":
            print(f"{name}: local reference, no frame-0 errors; skipped")
            continue
        try:
            use_shot(reg, shot.video, "evaluate", "rq4_real", cfg, args.test_shot)
        except ShotRegistryError as e:
            raise SystemExit(str(e)) from None
        ls = LandmarkSet.load(resolve("data/annotations") / name)
        frames = ls.keyframes if args.include_unreviewed else ls.usable_frames()
        if not frames:
            print(f"{name}: no reviewed keyframe yet (task 0-6); skipped")
            continue
        tables.append(
            keyframe_table(name, run, ls, frames).assign(stratum=shot.stratum, role=shot.role)
        )
    if not tables:
        print("nothing scored: no reviewed keyframes yet (task 0-6)")
        return 0
    df = labels(pd.concat(tables, ignore_index=True), cfg["failures"])
    syn_path = resolve(cfg["paths"]["outputs"]) / "rq4" / "signal_auc.csv"
    synthetic = None
    if syn_path.exists():
        runinfo.note_input(syn_path)
        s = pd.read_csv(syn_path)
        synthetic = s[s["factor"] == "all"]
    root.mkdir(parents=True, exist_ok=True)
    df.to_csv(root / "keyframes.csv", index=False)
    # per stratum and split role: dev and test keyframes are never pooled into one AUC
    tab = pd.concat(
        [
            auc_table(g, synthetic).assign(stratum=st, role=ro)
            for (st, ro), g in df.groupby(["stratum", "role"], dropna=False)
        ],
        ignore_index=True,
    )
    tab.round(4).to_csv(root / "auc.csv", index=False)
    summary = {
        "draft": args.include_unreviewed,
        "keyframes": len(df),
        "failures": {
            "reg": int(np.nansum(df["reg"].astype(float))),
            "track": int(np.nansum(df["track"].astype(float))),
        },
        "thresholds": cfg["failures"],
        "synthetic_auc": str(syn_path) if synthetic is not None else None,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(tab.round(3).to_string(index=False))
    print(f"Outputs in {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
