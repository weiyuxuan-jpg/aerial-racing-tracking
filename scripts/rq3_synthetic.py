"""RQ3 on harder, more varied synthetic stops (task D-4): stop candidates vs. ground truth.

Shots (aerialrace.synthetic.stop_events, ``rq3`` in the config): the follow-car template with a
random speed profile per seed, one or two real stops (stationary 1-5 s) and one or two
look-alikes (a stop too brief to count, a slow corner, a crawl just above alpha), in four
families: plain follow shots (H1), a stop under a shadow or braking under a bridge, a camera
zoom and roll burst during a stop, the car held near the frame edge. Test and dev seeds never
overlap. Every shot is rendered in memory and goes through the RQ4 front end (CSRT with
reviewer re-inits, C1 / C2 / C3 registration) and the Stage C / D back end of the pipeline.

Tuned on dev shots only: Kalman q / R on the first plain dev shot, as Stage C does, and the stop
rule's alpha / beta / T_d on all dev shots (grid ``rq4.stop_rule_grid``). Ground-truth stops are
the generator's stops whose slow interval lasts at least ``rq3.definition_dwell_s`` (proposal
5.6); briefer ones are look-alikes.

Reported on test shots, per rule (proposal values, dev-tuned), source (M-auto = CSRT box centre,
M-GT = true ground point), condition (C0-C3) and trajectory (filtered, RTS-smoothed): one-to-one
precision / recall / F1 (95 % intervals: Wilson for P and R, a bootstrap over shots for F1),
false alarms per minute, onset error; recall by family and stop length; false alarms by the
look-alike they fall on.

--stress renders every shot with ``rq3.stress`` on top (noise, blur, jitter below the levels at
which RQ4 saw C2 break), so the speed the rule sees is noisier; outputs go to outputs/rq3_stress/.

Margins (margins.csv): for every look-alike and stop of the test shots, the lowest v / v_ref the
rule saw and the longest time v stayed at or below alpha * v_ref: how close a look-alike came to
a false alarm (it fires at T_d), and how clearly a stop was below the threshold.

Outputs (outputs/rq3/; --max-frames runs go to outputs/rq3_quick/):
  shots/<shot>/          front_end.npz, truth.npz, spec.json (cache; --reuse)
  events.csv             every scripted event of every shot
  candidates.csv, stops.csv, metrics.csv   per shot (Stage D rows, with rule / family)
  pooled.csv             test shots pooled per rule x source x condition x trajectory, with CIs
  recall_by.csv, false_alarms_by.csv       breakdowns for the core configurations
  tuning.json            Kalman q / R and the stop-rule grid, both from dev shots
  report.md, summary.json

Usage:  python scripts/rq3_synthetic.py [--workers N] [--reuse] [--analyse-only] [--max-frames N]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rq4_sweep as R4
from tqdm import tqdm

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.events.stop_rule import StopRuleParams, reference_speed
from aerialrace.pipeline.stage_c import (
    ALL,
    SOURCES,
    breaks_for,
    measurements,
    params,
    run_condition,
    split_masks,
    tracker_jitter_r,
    trajectory_table,
    tune,
)
from aerialrace.pipeline.stage_d import evaluate_shot, pooled, speed_series
from aerialrace.reference.ground_point import setting as ground_point_setting
from aerialrace.synthetic.difficulty import apply_factor, resolve_scenario
from aerialrace.synthetic.stop_events import label_stops, make_shot

CORE = [("M-auto", "C2", "smoothed"), ("M-auto", "C0", "smoothed")]  # reviewer's view, and H1


def build_shots(
    cfg: dict, limit: int | None = None, stress: bool = False
) -> tuple[dict[str, R4.Shot], pd.DataFrame]:
    """Every (role, family, seed) shot; ``limit``: only the first seeds of each role (quick);
    ``stress``: ``rq3.stress`` difficulty knobs on every shot."""
    syn, rq = cfg["synthetic"], cfg["rq3"]
    px_per_m = cfg["stage_c"]["world_px_per_m"]
    base = resolve_scenario(
        syn["scenarios"], rq["base_scenario"], syn["fps"], cfg["stage_c"]["world_px_per_m"]
    )
    shots, rows = {}, []
    for role, seeds in (("test", rq["test_seeds"]), ("dev", rq["dev_seeds"])):
        for fam in rq["families"]:
            for k in seeds[:limit]:
                sc, events = make_shot(base, fam, int(k))
                for factor, level in (rq.get("stress") or {}).items() if stress else ():
                    sc = apply_factor(sc, factor, level, fps=syn["fps"], px_per_m=px_per_m)
                sid = f"{role}_{fam}_s{k}"
                shots[sid] = R4.Shot(sid, role, int(k), sc)
                rows += [{"shot": sid, "role": role, "seed": k, **e} for e in events]
    return shots, pd.DataFrame(rows)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval of a proportion k / n."""
    if n == 0:
        return math.nan, math.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def f1_bootstrap(per_shot: pd.DataFrame, reps: int, seed: int = 0) -> tuple[float, float]:
    """95 % interval of the pooled F1, resampling whole shots."""
    tp, fp, fn = (per_shot[c].to_numpy(float) for c in ("tp", "fp", "fn"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tp), size=(reps, len(tp)))
    a, b, c = tp[idx].sum(1), fp[idx].sum(1), fn[idx].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(a > 0, 2 * a / (2 * a + b + c), 0.0)
    return float(np.percentile(f1, 2.5)), float(np.percentile(f1, 97.5))


def tables_for(fe, truth, tuned, cfg) -> dict:
    """Stage C trajectory table per (source, condition), as the pipeline computes it."""
    kcfg, px_per_m = cfg["tracking"]["kalman"], cfg["stage_c"]["world_px_per_m"]
    t, G0_inv = fe["t"], np.linalg.inv(truth["G0"])
    valid = split_masks(fe, kcfg)
    out = {}
    for src in SOURCES:
        z_all = measurements(fe, truth, src, valid, ground_point_setting(cfg))
        for c in ALL:
            kp = params(kcfg, tuned["q"][f"{src}/{c}"]["q"], tuned["r_px2"][src])
            res = run_condition(t, z_all[c], kp, G0_inv, px_per_m, breaks_for(valid, c))
            out[(src, c)] = trajectory_table(t, res)
    return out


def attribute(cands: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Each unmatched candidate: the look-alike it overlaps most (from braking to back at
    speed), or "none" (a false alarm on plain driving)."""
    cands = cands.copy()
    cands["on_event"] = ""
    fps_ = cands["matched_stop"].isna()
    for i in cands.index[fps_]:
        r = cands.loc[i]
        ev = events[(events["shot"] == r["shot"]) & (events["kind"] != "stop")]
        ov = (np.minimum(ev["back_s"], r["end_s"]) - np.maximum(ev["brake_s"], r["start_s"])).clip(
            0
        )
        cands.loc[i, "on_event"] = (
            ev.loc[ov.idxmax(), "kind"] if len(ev) and ov.max() > 0 else "none"
        )
    return cands


def stop_labels(stops: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Ground-truth stop rows with the scripted event behind them (hold time, family effect)."""
    stops = stops.copy()
    for col in ("hold_s", "family_effect"):
        stops[col] = None
    for i, r in stops.iterrows():
        ev = events[(events["shot"] == r["shot"]) & (events["kind"] == "stop")]
        if len(ev):
            j = (ev["low_s"] - r["slow_start_s"]).abs().idxmin()
            stops.loc[i, "hold_s"] = round(ev.loc[j, "go_s"] - ev.loc[j, "low_s"], 2)
            stops.loc[i, "family_effect"] = ev.loc[j, "family_effect"] or "none"
    return stops


def margins(tables: dict, events: pd.DataFrame, rule: StopRuleParams) -> pd.DataFrame:
    """Per scripted event of the test shots and core configuration, as the rule sees it: the
    lowest v / v_ref, and the longest run that stays at or below alpha * v_ref(t0) from a start
    t0 inside the event (the rule's own test, with v_ref fixed at the start; it fires at T_d)."""
    rows = []
    for _, e in events[events["role"] == "test"].iterrows():
        for src, c, traj in CORE:
            df = tables[e["shot"]][(src.replace("M-", ""), c)]
            t, v, valid = speed_series(df, "s" if traj == "smoothed" else "f")
            v_ref = reference_speed(t, np.where(valid, v, np.nan), rule.ref_window_s)
            ok = valid & np.isfinite(v) & np.isfinite(v_ref) & (v_ref > 0)
            idx = np.flatnonzero(ok & (t >= e["low_s"] - 0.5) & (t <= e["go_s"] + 0.5))
            dt = float(np.median(np.diff(t)))
            best, lowest = 0, np.nan
            for k in idx:
                lowest = np.nanmin([lowest, v[k] / v_ref[k]])
                j = k
                while (
                    j < len(t) and valid[j] and np.isfinite(v[j]) and v[j] <= rule.alpha * v_ref[k]
                ):
                    j += 1
                best = max(best, j - k)
            rows.append({"shot": e["shot"], "family": e["family"], "kind": e["kind"],
                         "config": f"{src} {c} {traj}", "level": e["level"],
                         "min_ratio": round(float(lowest), 3) if len(idx) else np.nan,
                         "longest_below_alpha_s": round(best * dt, 3)})  # fmt: skip
    return pd.DataFrame(rows)


def margin_summary(m: pd.DataFrame, dwell_s: float) -> pd.DataFrame:
    out = []
    for (config, kind), g in m.groupby(["config", "kind"]):
        out.append({"config": config, "kind": kind, "events": len(g),
                    "min_ratio_median": round(g["min_ratio"].median(), 3),
                    "min_ratio_lowest": round(g["min_ratio"].min(), 3),
                    "below_alpha_longest_s": round(g["longest_below_alpha_s"].max(), 2),
                    "below_alpha_median_s": round(g["longest_below_alpha_s"].median(), 2),
                    "reach_T_d": int((g["longest_below_alpha_s"] >= dwell_s).sum())})  # fmt: skip
    return pd.DataFrame(out)


def pooled_with_ci(metrics: pd.DataFrame, reps: int) -> pd.DataFrame:
    by = ["rule", "source", "condition", "trajectory"]
    out = pooled(metrics, by=tuple(by))
    lo_p, hi_p, lo_r, hi_r, lo_f, hi_f = ([] for _ in range(6))
    for _, r in out.iterrows():
        g = metrics
        for k in by:
            g = g[g[k] == r[k]]
        a, b = wilson(int(r["tp"]), int(r["candidates"]))
        c, d = wilson(int(r["tp"]), int(r["stops"]))
        e, f = f1_bootstrap(g, reps)
        (
            lo_p.append(a),
            hi_p.append(b),
            lo_r.append(c),
            hi_r.append(d),
            lo_f.append(e),
            hi_f.append(f),
        )
    out = out.drop(columns=["onset_errors_s", "shot"])
    out.insert(
        out.columns.get_loc("precision") + 1, "precision_ci", list(zip(lo_p, hi_p, strict=True))
    )
    out.insert(out.columns.get_loc("recall") + 1, "recall_ci", list(zip(lo_r, hi_r, strict=True)))
    out.insert(out.columns.get_loc("f1") + 1, "f1_ci", list(zip(lo_f, hi_f, strict=True)))
    onsets = metrics.groupby(by)["onset_errors_s"].sum()
    out["onset_median_abs_s"] = [
        float(np.median(np.abs(onsets[tuple(r[k] for k in by)])))
        if onsets[tuple(r[k] for k in by)]
        else math.nan
        for _, r in out.iterrows()
    ]
    return out


def fmt_ci(v, ci) -> str:
    if not np.isfinite(v):
        return "-"
    return f"{v:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def write_report(path: Path, s: dict, pool, rec, fa, marg) -> None:
    title = "RQ3 on harder synthetic stops" + (
        " (stress: " + s["stress"] + ")" if s["stress"] else ""
    )
    lines = [f"# {title} (generated by scripts/rq3_synthetic.py)", ""]
    lines += [
        f"Test shots: {s['test_shots']} ({s['families']}), {s['test_stops']} ground-truth stops "
        f"and {s['test_lookalikes']} look-alikes; dev shots: {s['dev_shots']}. Kalman q / R tuned "
        f"on {s['kalman_tuned_on']}; stop rule tuned on the dev shots: {s['tuned_rule']} "
        f"(proposal: {s['proposal_rule']}). Registration-invalid frames split the trajectory "
        f"(split_on_invalid = {s['split_on_invalid']}).",
        "",
        "## Pooled over the test shots (precision, recall and F1 with 95 % intervals)",
        "",
        "| rule | source | condition | trajectory | stops | candidates | precision | recall | F1 | "
        "false alarms / min | onset median abs (s) | excluded stops |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in pool.iterrows():
        lines.append(
            f"| {r['rule']} | {r['source']} | {r['condition']} | {r['trajectory']} | {r['stops']} "
            f"| {r['candidates']} | {fmt_ci(r['precision'], r['precision_ci'])} "
            f"| {fmt_ci(r['recall'], r['recall_ci'])} | {fmt_ci(r['f1'], r['f1_ci'])} "
            f"| {r['false_alarms_per_min']:.2f} | {r['onset_median_abs_s']:.2f} "
            f"| {r['excluded_stops']} |"
        )
    lines += ["", "## Recall by family and stop length (core configurations)", ""]
    lines += [R4.markdown_table(rec), "", "## False alarms by the look-alike they fall on", ""]
    lines += [R4.markdown_table(fa), ""]
    lines += ["## How close events came to the threshold (proposal rule)", "",
              "min_ratio: lowest v / v_ref within the event; below_alpha: longest time at or below "
              "alpha * v_ref (the rule fires once it lasts T_d and the other conditions hold).", "",
              R4.markdown_table(marg), ""]  # fmt: skip
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--reuse", action="store_true", help="reuse cached front ends that match")
    ap.add_argument("--analyse-only", action="store_true", help="only cached shots, no rendering")
    ap.add_argument("--max-frames", type=int, default=None, help="stop early (quick test)")
    ap.add_argument("--limit-seeds", type=int, default=None, help="first N seeds per role (quick)")
    ap.add_argument("--stress", action="store_true", help="add rq3.stress to every shot")
    args = ap.parse_args()
    cfg = load_config(args.config)
    runinfo.configure(cfg, config_path=args.config, args=args)
    rq, syn = cfg["rq3"], cfg["synthetic"]
    args.workers = args.workers or rq["workers"]
    quick = args.max_frames is not None or args.limit_seeds is not None
    name = "rq3_stress" if args.stress else "rq3"
    root = resolve(cfg["paths"]["outputs"]) / (name + "_quick" if quick else name)
    shot_root = root / "shots"
    shot_root.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    shots, events = build_shots(cfg, args.limit_seeds, args.stress)
    events.to_csv(root / "events.csv", index=False)
    if args.analyse_only:
        st = R4.settings(cfg, args.max_frames)
        missing = [s for s in shots if not R4.cached(shot_root / s, shots[s].scenario, st)]
        if missing:
            sys.exit(
                f"{len(missing)} shots not cached (e.g. {missing[0]}): run without --analyse-only"
            )
    else:
        R4.run_front_ends(shots, shot_root, cfg, args)
    loaded = {sid: R4.load_shot(shot_root / sid) for sid in shots}
    dwell = rq["definition_dwell_s"]
    keep = {sid: label_stops(tr["stops"], dwell)[0] for sid, (_, tr) in loaded.items()}

    # tuning on dev shots only
    kcfg, px_per_m = cfg["tracking"]["kalman"], cfg["stage_c"]["world_px_per_m"]
    dev_ids = [s for s in shots if shots[s].role == "dev"]
    first = next(s for s in dev_ids if s.startswith("dev_plain"))
    fe_d, tr_d = loaded[first]
    tr_d = tr_d | {"stops": keep[first]}
    how = ground_point_setting(cfg)
    r_px2 = {"auto": tracker_jitter_r(fe_d, tr_d, how), "gt": kcfg["r_gt_px"] ** 2}
    tuned = {"shot": first, "r_px2": r_px2, "q": tune(fe_d, tr_d, kcfg, r_px2, px_per_m, how)}
    tables = {
        sid: tables_for(fe, tr, tuned, cfg)
        for sid, (fe, tr) in tqdm(loaded.items(), desc="back end")
    }
    proposal = StopRuleParams.from_config(cfg["stop_rule"])
    rule_tuning = R4.tune_stop_rule({s: tables[s] for s in dev_ids}, {s: keep[s] for s in dev_ids},
                                    proposal, cfg)  # fmt: skip
    rules = {"proposal": proposal,
             "dev-tuned": StopRuleParams(**(vars(proposal) | rule_tuning["chosen"]))}  # fmt: skip
    iou = cfg["evaluation"]["event_iou_threshold"]

    cand_rows, stop_rows, metric_rows = [], [], []
    for sid, sh in shots.items():
        fam = sid.split("_")[1]
        for name, rule in rules.items():
            c, s, m, _ = evaluate_shot(sid, keep[sid], syn["fps"], tables[sid], rule, iou,
                                       {"rule": name, "role": sh.role, "family": fam})  # fmt: skip
            cand_rows += c
            stop_rows += s
            metric_rows += m
    cands = attribute(pd.DataFrame(cand_rows), events)
    stops = stop_labels(pd.DataFrame(stop_rows), events)
    metrics = pd.DataFrame(metric_rows)
    cands.to_csv(root / "candidates.csv", index=False)
    stops.to_csv(root / "stops.csv", index=False)
    metrics.drop(columns=["onset_errors_s", "end_errors_s"]).to_csv(
        root / "metrics.csv", index=False
    )

    test_m = metrics[metrics["role"] == "test"]
    pool = pooled_with_ci(test_m, rq["bootstrap"])
    pool.to_csv(root / "pooled.csv", index=False)

    core_rows, fa_rows = [], []
    ts, tc = stops[stops["role"] == "test"], cands[cands["role"] == "test"]
    for rule in rules:
        for src, c, traj in CORE:
            sel = (ts["rule"] == rule) & (ts["source"] == src) & (ts["condition"] == c) & (
                ts["trajectory"] == traj) & ts["counted"]  # fmt: skip
            for by in ("family", "hold_s", "family_effect"):
                for key, g in ts[sel].groupby(by):
                    lo, hi = wilson(int(g["matched"].sum()), len(g))
                    found = int(g["matched"].sum())
                    core_rows.append({"rule": rule, "config": f"{src} {c} {traj}", "by": by,
                                      "value": key, "stops": len(g), "found": found,
                                      "recall": round(found / len(g), 3),
                                      "recall_ci": f"[{lo:.2f}, {hi:.2f}]"})  # fmt: skip
            fsel = (tc["rule"] == rule) & (tc["source"] == src) & (tc["condition"] == c) & (
                tc["trajectory"] == traj) & tc["matched_stop"].isna()  # fmt: skip
            counts = tc[fsel]["on_event"].value_counts().to_dict()
            n_ev = events[(events["role"] == "test") & (events["kind"] != "stop")][
                "kind"
            ].value_counts()
            fa_rows.append({"rule": rule, "config": f"{src} {c} {traj}",
                             **{f"on {k} ({n_ev.get(k, 0)})": counts.get(k, 0) for k in
                                ("brief_stop", "slow_corner", "crawl")},
                             "on plain driving": counts.get("none", 0)})  # fmt: skip
    rec, fa = pd.DataFrame(core_rows), pd.DataFrame(fa_rows)
    marg = margins(tables, events, rules["proposal"])
    marg.to_csv(root / "margins.csv", index=False)
    marg_sum = margin_summary(marg, proposal.dwell_s)
    rec.to_csv(root / "recall_by.csv", index=False)
    fa.to_csv(root / "false_alarms_by.csv", index=False)
    (root / "tuning.json").write_text(
        json.dumps({"kalman": tuned, "stop_rule": rule_tuning}, indent=1)
    )

    summary = {
        "test_shots": int(sum(s.role == "test" for s in shots.values())),
        "dev_shots": len(dev_ids),
        "families": ", ".join(rq["families"]),
        "test_stops": int(sum(len(keep[s]) for s in shots if shots[s].role == "test")),
        "test_lookalikes": int(((events["role"] == "test") & (events["kind"] != "stop")).sum()),
        "kalman_tuned_on": first,
        "proposal_rule": {k: getattr(proposal, k) for k in ("alpha", "beta", "dwell_s")},
        "tuned_rule": rule_tuning["chosen"],
        "split_on_invalid": bool(kcfg.get("split_on_invalid", False)),
        "stress": ", ".join(f"{k} {v}" for k, v in (rq.get("stress") or {}).items())
        if args.stress
        else "",
        "margins": marg_sum.to_dict(orient="records"),
        "core": pool[
            [
                tuple(r) in set(CORE)
                for r in pool[["source", "condition", "trajectory"]].itertuples(index=False)
            ]
        ]
        .drop(columns=["precision_ci", "recall_ci", "f1_ci"])
        .round(3)
        .to_dict(orient="records"),
        "runtime_s": round(time.perf_counter() - t0, 1),
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    write_report(root / "report.md", summary, pool, rec, fa, marg_sum)
    core = pool[(pool["source"] == "M-auto") & (pool["trajectory"] == "smoothed")]
    print(
        core[["rule", "condition", "stops", "candidates", "tp", "fp", "fn", "f1"]].to_string(
            index=False
        )
    )
    print(f"\nOutputs in {root}  ({summary['runtime_s']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
