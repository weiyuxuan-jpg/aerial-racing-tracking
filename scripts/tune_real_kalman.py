"""Tune the Kalman q per condition on real development shots (task C-3; proposal 5.5: "q and R
are tuned per condition on development shots with the same procedure").

    python scripts/tune_real_kalman.py [--entries shot01 ...] [--criterion nis|speed] [--write]

For each real_shots entry of a full-size development shot (default: every such entry with a
cached front end in outputs/real/<entry>/front_end.npz, from scripts/run_real_shot.py) and each
condition C0-C3, the same search as on synthetic shots (``stage_c.tune_q``) runs over ``--grid``
(q in car sizes^2/s^3, car size = sqrt(w h) of the entry's initial box; converted to px like
run_real_shot.py does):

- ``nis`` (no ground truth needed): the median NIS of the measured frames should match the
  chi-square(2) median, 1.386, if R and q fit the data; score = |ln(median NIS / 1.386)|, summed
  over the entries. The median is used because gated outliers inflate the mean.
- ``speed`` (needs reviewed keyframes with tyre points, task 0-6): the mean speed of the filtered
  trajectory between consecutive annotated keyframes against the reference from the tyre-contact
  centroids mapped into R (``evaluation.real_trajectory``); score = RMS error, over the entries.

R is the one run_real_shot.py would use (``real.kalman.r_from_annotation`` when set, task C-2;
else the scaled synthetic value): q is tuned for that R. Karts are never tuned here: they take
these q, reported as transferred parameters.

Outputs: outputs/real_kalman_tuning/{scores.csv, summary.json}; with --write also
configs/real_kalman_tuned.yaml (used once real.kalman.tuned points to it).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys

import numpy as np
import pandas as pd

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.pipeline.real import (
    apply_overrides,
    condition_results,
    kalman_overrides,
    load_front_end,
    scaled_kalman,
)
from aerialrace.pipeline.stage_c import ALL, tune_q
from aerialrace.reference.ground_point import setting
from aerialrace.shots import ShotRegistryError, load_shots, use_shot

GRID_CS = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]
CHI2_2_MEDIAN = 2 * np.log(2)  # 1.386
CONFIG_OUT = "configs/real_kalman_tuned.yaml"


def nis_score(res: dict) -> float:
    nis = res["nis"][np.isfinite(res["nis"])]
    if len(nis) < 10:
        return float("nan")
    return float(abs(np.log(np.median(nis) / CHI2_2_MEDIAN)))


def dev_entries(cfg: dict, reg) -> list[str]:
    out = []
    for name, entry in cfg["real_shots"].items():
        s = reg.find(entry["video"])
        if s is not None and s.role == "dev" and s.stratum == "full_size":
            out.append(name)
    return out


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--entries", nargs="+", default=None, help="real_shots entries (dev shots)")
    ap.add_argument("--criterion", choices=("nis", "speed"), default="nis")
    ap.add_argument("--grid", nargs="+", type=float, default=GRID_CS)
    ap.add_argument("--write", action="store_true", help=f"write {CONFIG_OUT}")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = resolve(cfg["paths"]["outputs"]) / "real_kalman_tuning"
    runinfo.configure(cfg, roots=[out_dir, resolve("configs")], config_path=args.config, args=args)
    rc, kcfg, how = cfg["real"], cfg["tracking"]["kalman"], setting(cfg)
    reg = load_shots()
    entries = args.entries or dev_entries(cfg, reg)
    tuning = json.loads(resolve(rc["kalman"]["tuning"]).read_text())
    ov = kalman_overrides(rc)
    rows, used = [], []
    for name in entries:
        entry = cfg["real_shots"][name]
        try:  # task 0-7: tuning only on development shots
            s = use_shot(reg, entry["video"], "tune", "tune_real_kalman", cfg)
        except ShotRegistryError as e:
            raise SystemExit(f"real_shots.{name}: {e}") from None
        if s is not None and s.stratum != "full_size":
            raise SystemExit(f"real_shots.{name}: q is tuned on full-size shots only")
        path = resolve(cfg["paths"]["outputs"]) / "real" / name / "front_end.npz"
        if not path.exists():
            print(
                f"{name}: no cached front end ({path}); run scripts/run_real_shot.py --shot {name}"
            )
            continue
        fe = load_front_end(path)
        if not ("q_c1_valid" in fe or not kcfg.get("split_on_invalid")):
            print(f"{name}: front end without quality signals (old cache); rerun run_real_shot.py")
            continue
        car_len = float(entry.get("car_length_px", rc["kalman"]["car_length_px"]))
        r, qs0, _ = scaled_kalman(
            tuning, car_len, rc["kalman"]["synthetic_car_length_px"], rc["kalman"].get("q_from")
        )
        size = float(np.sqrt(entry["init_box"][2] * entry["init_box"][3]))
        r, _ = apply_overrides(r, qs0, size, ov)
        if args.criterion == "speed":
            from aerialrace.evaluation.real_trajectory import keyframe_speed_score

            score_of = keyframe_speed_score(name, s, fe, cfg)
            if score_of is None:
                raise SystemExit(
                    f"{name}: no reviewed keyframes with tyre points; use --criterion nis"
                )
        cache = {}

        def run_all(q_cs, fe=fe, r=r, size=size, cache=cache):
            if q_cs not in cache:
                q = {c: q_cs * size**2 for c in ALL}
                cache[q_cs] = condition_results(fe, kcfg, r, q, how=how)
            return cache[q_cs]

        for c in ALL:
            score = nis_score if args.criterion == "nis" else score_of
            _, _, tried = tune_q(lambda q, c=c: run_all(q)[c], args.grid, score)
            rows += [{"entry": name, "condition": c, "q_cs": q, "score": sc} for q, sc in tried]
        used.append({"entry": name, "r_px2": r, "size_px": size})
        print(f"{name}: scored {len(args.grid)} q values per condition ({args.criterion})")
    if not rows:
        raise SystemExit("nothing to tune: no development entry with a current front end")
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "scores.csv", index=False)
    total = df.groupby(["condition", "q_cs"])["score"].sum(min_count=1).reset_index()
    chosen = {}
    for c in ALL:
        t = total[(total["condition"] == c) & total["score"].notna()]
        if t.empty:
            continue
        best = t.loc[t["score"].idxmin()]
        chosen[c] = {
            "q_cs": float(best["q_cs"]),
            "score": round(float(best["score"]), 4),
            "at_grid_edge": bool(best["q_cs"] in (min(args.grid), max(args.grid))),
        }
    summary = {
        "criterion": args.criterion,
        "entries": used,
        "r_source": ov["sources"]["r"],
        "chosen": chosen,
        "grid_cs": args.grid,
        "note": "q in car sizes^2/s^3 (sqrt(w h) of the initial box); development shots "
        "only; karts take these values as transferred parameters",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(chosen, indent=2))
    edge = [c for c, v in chosen.items() if v["at_grid_edge"]]
    if edge:
        print(f"note: {', '.join(edge)} chose a q at the edge of the grid; widen --grid")
    if args.write:
        names = ", ".join(u["entry"] for u in used)
        text = (
            f"# q per condition tuned on real development shots (task C-3); written by\n"
            f"# scripts/tune_real_kalman.py on {dt.date.today().isoformat()}.\n"
            "q_cs:\n"
            + "".join(f"  {c}: {v['q_cs']:.6g}\n" for c, v in chosen.items())
            + f'criterion: {args.criterion}\nsource: "{args.criterion} on {names}; R: '
            f'{ov["sources"]["r"]}"\n'
        )
        resolve(CONFIG_OUT).write_text(text, encoding="utf-8")
        print(f"wrote {CONFIG_OUT}; set real.kalman.tuned: {CONFIG_OUT} to use it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
