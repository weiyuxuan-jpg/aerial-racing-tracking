"""RQ3 on real footage: the pipeline's stop candidates against the reviewed real stops (task D-5).

    python scripts/rq3_real.py [--entries shot01 solberg_crash ...] [--test-shot]

For each real_shots entry that is a shot's own target car and has a run of
scripts/run_real_shot.py, the candidates of every condition and trajectory (guarded; the local
reference's for ``reference: local`` entries) are matched one to one with the shot's reviewed
stops of task 0-3 (data/annotations/<shot>/stops.csv, the ones outside the pit lane and grid;
temporal IoU >= evaluation.event_iou_threshold, proposal 7.2). Onset error only for matched
stops whose onset is inside the clip (protocol section 8). Stops in the pit lane or on the grid
are not counted (proposal 5.6); a candidate on one is listed as such, not as a false alarm.

Task 0-3 reviewed the stops of every car in view, but a run follows one target car. A stop is
scored only when it is the target's own (``stop_identity``): the stop's box (task 0-3, at its
first sample) must overlap the run's tracked box near that frame (IoU >= IDENTITY_IOU). Stops of
other cars are listed apart ("other car's stop") and never become misses. A stop that starts while
the target is not tracked has no identity: it is not scored either, but listed apart ("stop of
unknown car") and counted, since it may be a target stop the tracker lost. A stop without a box
(event annotations, which are of the target itself) is scored.

Proposal 6.1: precision / recall / F1 are reported for a stratum only when its test shots hold
at least ``rq3_real.min_stops`` reviewed stops of their target cars (``test_stops_target``; the
count over every car is kept as ``test_stops``; a test shot without a run counts all its stops)
(with Wilson 95 % intervals); karts additionally
only when ``rq3_real.report_kart_metrics`` is true (decided 2026-12-07: false). Otherwise
every stop and every candidate is listed as a qualitative case (cases.csv), with the condition
that found it and the candidate's background-check verdict.

Outputs (outputs/rq3_real/): cases.csv, per_shot.csv, summary.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys

import pandas as pd

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.evaluation.strata import by_condition
from aerialrace.events.matching import match_events
from aerialrace.shots import ShotRegistryError, load_shots, split_info, use_shot

TRAJ = ("filtered", "smoothed")
IDENTITY_IOU = 0.3  # stop box vs the target's tracked box: same car (E-2's tracking-failure IoU)
IDENTITY_FRAMES = 15  # nearest tracked frame at most this far from the stop's first sample


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)


def reviewed_stops(shot: str) -> tuple[list[dict], list[dict]]:
    """(counted stops, pit / grid stops) of task 0-3, each with ``onset_in_clip``."""
    d = resolve("data/annotations") / shot
    path = d / "stops.csv"
    if not path.exists():
        return [], []
    runinfo.note_input(path)
    with path.open(newline="", encoding="utf-8") as fh:
        stops = list(csv.DictReader(fh))
    cands = {}
    if (d / "stop_candidates.csv").exists():
        with (d / "stop_candidates.csv").open(newline="", encoding="utf-8") as fh:
            cands = {r["cand_id"]: r for r in csv.DictReader(fh)}
    for s in stops:
        cid = s["stop_id"][2:] if s["stop_id"].startswith("s_") else None
        c = cands.get(cid) or {}
        try:
            s["box"] = tuple(float(c[k]) for k in ("x", "y", "w", "h"))
            s["box_frame"] = int(c["start_frame"])
        except (KeyError, TypeError, ValueError):
            s["box"], s["box_frame"] = None, None
        before = (
            cands[cid].get("start_evidence") == "from_first_sample"
            if cid in cands
            else float(s["start_s"]) <= 0
        )
        s["onset_in_clip"] = not before
    counted = [s for s in stops if s.get("in_pit_or_grid") != "1"]
    return counted, [s for s in stops if s.get("in_pit_or_grid") == "1"]


def _iou(a, b) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


SCORED = ("target", "unknown: no box", "unknown: no tracker.csv")


def stop_identity(stop: dict, track: pd.DataFrame | None) -> str:
    """Whose stop is it: "target", "other car", "unknown: target not tracked" (those three by
    position), or "unknown: no box" / "unknown: no tracker.csv" (scored, see module doc).
    ``track`` is the run's tracker.csv (frame, measured, csrt_x / y / w / h)."""
    if stop.get("box") is None:
        return "unknown: no box"
    if track is None:
        return "unknown: no tracker.csv"
    m = track[track["measured"].astype(bool)]
    if m.empty:
        return "unknown: target not tracked"
    near = m.iloc[(m["frame"] - stop["box_frame"]).abs().argsort()[:1]]
    if abs(int(near["frame"].iloc[0]) - stop["box_frame"]) > IDENTITY_FRAMES:
        return "unknown: target not tracked"
    r = near.iloc[0]
    box = (r["csrt_x"], r["csrt_y"], r["csrt_w"], r["csrt_h"])
    return "target" if _iou(stop["box"], box) >= IDENTITY_IOU else "other car"


def target_stops(
    gt: list[dict], pit: list[dict], track: pd.DataFrame | None
) -> tuple[list[dict], list[dict], list[dict]]:
    """(counted stops, pit / grid stops) that are scored for the target car, and the rest (other
    cars' stops and stops of unknown identity), each with ``identity``."""
    for s in gt + pit:
        s["identity"] = stop_identity(s, track)
    keep = [s for s in gt if s["identity"] in SCORED]
    keep_pit = [s for s in pit if s["identity"] in SCORED]
    other = [s for s in gt + pit if s["identity"] not in SCORED]
    return keep, keep_pit, other


def candidates(stops_json: dict, local: bool) -> dict[tuple[str, str], list[dict]]:
    src = stops_json["local"]["guarded"] if local else stops_json["guarded"]
    return {(c, tr): src[c][tr] for c in src for tr in TRAJ}


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--entries", nargs="+", default=None)
    ap.add_argument("--test-shot", action="store_true", help="allow test shots (frozen, logged)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = resolve(cfg["paths"]["outputs"]) / "rq3_real"
    runinfo.configure(cfg, roots=[root], config_path=args.config, args=args)
    rq = cfg.get("rq3_real") or {}
    min_stops, report_kart = rq.get("min_stops", 10), bool(rq.get("report_kart_metrics", False))
    iou = cfg["evaluation"]["event_iou_threshold"]
    reg = load_shots()
    entries = args.entries or [n for n in cfg["real_shots"] if n in reg.shots]
    cases, per_shot, n_target = [], [], {}
    for name in entries:
        shot = reg.shots.get(name)
        if shot is None:
            print(f"{name}: not a shot's own target car; skipped")
            continue
        try:
            use_shot(reg, shot.video, "evaluate", "rq3_real", cfg, args.test_shot)
        except ShotRegistryError as e:
            raise SystemExit(str(e)) from None
        run = resolve(cfg["paths"]["outputs"]) / "real" / name
        if not (run / "stops.json").exists():
            print(f"{name}: no run of scripts/run_real_shot.py --shot {name}; skipped")
            continue
        runinfo.note_input(run / "stops.json")
        sj = json.loads((run / "stops.json").read_text())
        local = cfg["real_shots"][name].get("reference") == "local"
        gt, pit = reviewed_stops(name)
        track = pd.read_csv(run / "tracker.csv") if (run / "tracker.csv").exists() else None
        gt, pit, other = target_stops(gt, pit, track)
        n_target[name] = len(gt)
        for s in other:
            cases.append(
                {
                    "entry": name,
                    "kind": "other car's stop"
                    if s["identity"] == "other car"
                    else "stop of unknown car",
                    "id": s["stop_id"],
                    "start_s": s["start_s"],
                    "end_s": s["end_s"],
                    "context": s["context"],
                    "condition": None,
                    "found": None,
                    "onset_in_clip": s["onset_in_clip"],
                    "verdict": None,
                    "identity": s["identity"],
                }
            )
        for (c, tr), cl in candidates(sj, local).items():
            spans = [(x["start_s"], x["end_s"]) for x in cl]
            matches, fp, fn = match_events(
                spans, [(float(s["start_s"]), float(s["end_s"])) for s in gt], iou
            )
            onset = [
                cl[i]["start_s"] - float(gt[j]["start_s"])
                for i, j, _ in matches
                if gt[j]["onset_in_clip"]
            ]
            on_pit = [
                i
                for i in fp
                if any(
                    min(spans[i][1], float(p["end_s"])) > max(spans[i][0], float(p["start_s"]))
                    for p in pit
                )
            ]
            per_shot.append(
                {
                    "entry": name,
                    "stratum": shot.stratum,
                    "role": shot.role,
                    "reference": "local" if local else "frame0",
                    "condition": c,
                    "trajectory": tr,
                    "stops": len(gt),
                    "other_car_stops": sum(s["identity"] == "other car" for s in other),
                    "unknown_car_stops": sum(s["identity"] != "other car" for s in other),
                    "candidates": len(spans),
                    "tp": len(matches),
                    "fp": len(fp) - len(on_pit),
                    "on_pit_or_grid": len(on_pit),
                    "fn": len(fn),
                    "onset_errors_s": [round(x, 3) for x in onset],
                }
            )
            if tr != "smoothed":
                continue
            hit = {j: i for i, j, _ in matches}
            for j, s in enumerate(gt):
                cases.append(
                    {
                        "entry": name,
                        "kind": "stop",
                        "id": s["stop_id"],
                        "start_s": s["start_s"],
                        "end_s": s["end_s"],
                        "context": s["context"],
                        "condition": c,
                        "found": j in hit,
                        "onset_in_clip": s["onset_in_clip"],
                        "verdict": None
                        if j not in hit
                        else (cl[hit[j]].get("background_check") or {}).get("verdict"),
                        "identity": s["identity"],
                    }
                )
            for i in fp:
                cases.append(
                    {
                        "entry": name,
                        "kind": "pit/grid stop" if i in on_pit else "false alarm",
                        "id": f"{c}#{i}",
                        "start_s": spans[i][0],
                        "end_s": spans[i][1],
                        "context": None,
                        "condition": c,
                        "found": None,
                        "onset_in_clip": None,
                        "verdict": (cl[i].get("background_check") or {}).get("verdict"),
                        "identity": None,
                    }
                )
        print(
            f"{name}: {len(gt)} reviewed stop(s) of the target outside pit / grid, {len(pit)} in"
            f" pit / grid; {len(other)} of other or unknown cars (not scored)"
        )
    if not per_shot:
        print("nothing scored: no target shot has a run_real_shot.py run")
        return 0
    root.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(per_shot)
    df.to_csv(root / "per_shot.csv", index=False)
    pd.DataFrame(cases).to_csv(root / "cases.csv", index=False)
    by_condition(df, reg, "entry").to_csv(root / "by_condition.csv", index=False)  # task E-1
    strata = {}
    for stratum in sorted({r["stratum"] for r in per_shot}):
        # proposal 6.1 counts the reviewed stops of every test shot of the stratum, run or not
        tests = reg.select("test", stratum)
        n_test = sum(len(reviewed_stops(t.name)[0]) for t in tests)
        n_tgt = sum(n_target.get(t.name, len(reviewed_stops(t.name)[0])) for t in tests)
        allowed = n_tgt >= min_stops and (stratum != "kart" or report_kart)
        entry = {
            "test_stops": n_test,
            "test_stops_target": n_tgt,
            "threshold": min_stops,
            "metrics_reported": allowed,
        }
        if allowed:
            t = df[(df["stratum"] == stratum) & (df["role"] == "test")]
            entry["metrics"] = {}
            for (c, tr), g in t.groupby(["condition", "trajectory"]):
                tp, fp, fn = int(g["tp"].sum()), int(g["fp"].sum()), int(g["fn"].sum())
                p = tp / (tp + fp) if tp + fp else None
                r = tp / (tp + fn) if tp + fn else None
                f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
                entry["metrics"][f"{c}/{tr}"] = {
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "precision": p,
                    "precision_95": wilson(tp, tp + fp),
                    "recall": r,
                    "recall_95": wilson(tp, tp + fn),
                    "f1": f1,
                }
        else:
            entry["why_not"] = (
                f"{n_tgt} test-shot stops of the target cars < {min_stops} (proposal 6.1;"
                f" {n_test} over every car): qualitative cases only"
                if n_tgt < min_stops
                else "rq3_real.report_kart_metrics is false (decided 2026-12-07: no kart metrics)"
            )
        strata[stratum] = entry
    summary = {
        "iou_threshold": iou,
        "strata": strata,
        "entries": sorted({r["entry"] for r in per_shot}),
        "split": {n: split_info(reg.shots[n]) for n in {r["entry"] for r in per_shot}},
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(strata, indent=2, default=str))
    print(f"Outputs in {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
