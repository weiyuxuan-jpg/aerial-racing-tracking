"""How many manual interventions does each real-footage front end need? (simulated reviewer)

The real front end (``pipeline.real.run_real_front_end``) runs without ground truth; a reviewer
fixes it with re-init boxes and hidden spans. ``evaluation.review.simulate`` replays that review
against a reference and counts the interventions, so front ends can be compared by number:

  baseline  CSRT alone (no rescaling, no restarts while it fails, overlays not painted out) and a
            monitor without the lock-on / occlusion / overlay checks: the front end before the
            background-guided tracker (its guarded output is identical to that version's)
  guided    the configured tracker and monitor (``real.tracker``, ``real.monitor``) without
            automatic re-acquisition: the front end before ``tracking.reacquire``
  guided + reacquire
            the configured front end: guided, plus re-acquisition after a hard loss
            (``real.reacquire``); its automatic resumes are counted apart from interventions
  ablations (``--ablations``): one piece added to or taken from these front ends at a time
            (solberg_crash; the RQ4 shots run ``guided + rescale (max_sv)`` and the
            re-acquisition ablations)
  ``--fronts`` runs only the named front ends (default: all of the above).

Shots and references:
  solberg_crash  the draft annotation (人工标注/专项事件标注/solberg_crash/frames.csv: visibility on
                 79 frames, boxes on 27), check_boxes.csv (5 boxes), visibility_corrections.csv
                 (3 frames the draft calls hidden where the car is partly out of the bushes;
                 ``--no-corrections`` leaves them out) and the reviewer's 9 re-init boxes.
                 Also: with the reviewer's own re-inits but no hidden spans, do the
                 automatic "car not visible" flags reproduce the reviewer's hidden spans and the
                 annotated visibility?
  shot01*        regression: the reviewed old front end's measured boxes every 0.5 s (checked by
                 eye, outputs/real/findings.md; copied to outputs/reinit_eval/reference/) as
                 reference; the car is not visible after the old run lost it at the frame edge.
                 The guided front end must need 0 re-inits.
  RQ4 shots      (``--synthetic``) the bridge-occlusion levels and the fastest zooms of
                 scripts/rq4_sweep.py, test seeds 0-1 (``--test-seeds``) and the dev shot, with
                 exact truth: check frames every ``--check-s``. Also Stage D (C2, smoothed) on the
                 unreviewed run: false stops from a box parked on the bridge deck. Every loss in
                 every review round is logged with the true share of the car hidden there.

Outputs (outputs/reinit_eval/, or ``--out``): summary.json, interventions.csv, flags.csv,
synthetic.csv, report.md. Footage stays local: nothing here contains frames.

Usage:  python scripts/eval_reinit.py [--shots solberg_crash shot01 ...] [--synthetic]
                                      [--ablations] [--workers N] [--check-s 0.25]
                                      [--test-seeds 0 1] [--out outputs/reinit_eval]
                                      [--fronts NAME ...] [--no-corrections]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from aerialrace import runinfo
from aerialrace.config import deep_merge, load_config, resolve
from aerialrace.evaluation.review import (
    Reference,
    ReviewParams,
    eliminate,
    judge,
    simulate,
    span_agreement,
    spans_of,
)
from aerialrace.events.stop_rule import StopRuleParams
from aerialrace.pipeline.real import (
    LOST,
    apply_overrides,
    condition_results,
    kalman_overrides,
    load_front_end,
    run_real_front_end,
    scaled_kalman,
    shot_tracker_settings,
    trajectory_px,
)
from aerialrace.pipeline.stage_c import params, truth_from_sequence
from aerialrace.pipeline.stage_d import evaluate_trajectory, speed_series
from aerialrace.reference.ground_point import setting as ground_point_setting
from aerialrace.shots import ShotRegistryError, load_shots, shot_segments, use_shot
from aerialrace.synthetic.difficulty import apply_factor, resolve_scenario
from aerialrace.synthetic.generator import SyntheticSequence, load_background
from aerialrace.tracking.guided import GuideParams
from aerialrace.tracking.monitor import MonitorParams, parse_boxes
from aerialrace.tracking.reacquire import ReacquireParams
from aerialrace.video import iter_frames, probe

ANN = Path("人工标注/专项事件标注/solberg_crash")
REFERENCE_DIR = Path("outputs/reinit_eval/reference")
AUTO_HIDDEN = ("parked", "occluded", "on_overlay")  # losses that say "the car is not visible"
OFF = {"moving_speed": None, "max_recent_dist": None, "max_overlay_overlap": None}
BASELINE_GUIDE = {"rescale": False, "fill_overlays": False, "coast_restart_frames": None}
NO_REACQUIRE = {"enabled": False}
REACQUIRE = "guided + reacquire"
ABLATIONS = {  # name: (tracker, monitor, re-acquisition overrides on the configured front end)
    "guided + rescale (max_sv)": ({"rescale": True}, {}, NO_REACQUIRE),
    "guided + rescale (area)": ({"rescale": True, "zoom": "area"}, {}, NO_REACQUIRE),
    "guided + rescale + refinement": ({"rescale": True, "refine_scale": True}, {}, NO_REACQUIRE),
    "guided + coasting": ({"coast_restart_frames": 3}, {}, NO_REACQUIRE),
    "guided, overlays not painted": ({"fill_overlays": False}, {}, NO_REACQUIRE),
    "rescale only, no new checks": ({"rescale": True, "fill_overlays": False}, OFF, NO_REACQUIRE),
    "reacquire: template only": ({}, {}, {"sources": ["template"]}),
    "reacquire: motion only": ({}, {}, {"sources": ["motion"]}),
    "reacquire, no colour check": ({}, {}, {"min_foreground": None}),
}
REACQUIRE_ABLATIONS = tuple(k for k in ABLATIONS if k.startswith("reacquire"))
SYNTHETIC_FRONTS = ("baseline", "guided", REACQUIRE)
SYNTHETIC = {"occlusion_s": [1.0, 2.0, 3.0], "zoom_rate": [0.2, 0.4]}  # RQ4 factor: levels


def front_ends(
    cfg: dict, ablations: bool, shot: str | None = None
) -> dict[str, tuple[dict, dict, dict]]:
    """name -> (GuideParams kwargs, MonitorParams kwargs, ReacquireParams kwargs). With a real
    ``shot``, its ``real_shots.<shot>.monitor`` / ``.reacquire`` entries are merged over the
    global settings first (task C-6, as run_real_shot.py); each front end's own changes apply on
    top of that."""
    rc = cfg["real"]
    guide = dict(rc.get("tracker") or {})
    if shot is None:
        mon, reacq = dict(rc["monitor"]), dict(rc.get("reacquire") or {})
    else:
        try:
            mon, reacq = shot_tracker_settings(rc, cfg["real_shots"][shot], shot)
        except ValueError as e:
            raise SystemExit(str(e)) from None
    reacq = reacq | {"enabled": True}
    out = {
        "baseline": (guide | BASELINE_GUIDE, mon | OFF, reacq | NO_REACQUIRE),
        "guided": (guide, mon, reacq | NO_REACQUIRE),
        REACQUIRE: (guide, mon, reacq),
    }
    if ablations:
        out |= {k: (guide | g, mon | m, reacq | r) for k, (g, m, r) in ABLATIONS.items()}
    return out


# ---------------------------------------------------------------- real shots


def real_setup(cfg: dict, shot_name: str) -> dict:
    rc, shot = cfg["real"], cfg["real_shots"][shot_name]
    # task 0-7: the monitor and re-acquisition thresholds are chosen on these shots
    try:
        registry_shot = use_shot(load_shots(), shot["video"], "tune", "eval_reinit", cfg)
    except ShotRegistryError as e:
        raise SystemExit(f"real_shots.{shot_name}: {e}") from None
    video = resolve(shot["video"])
    info = probe(video)
    n = info.frame_count
    if shot.get("end_frame") is not None:
        n = min(n, int(shot["end_frame"]) + 1)
    segments = shot_segments(registry_shot, n)  # task A-2, as run_real_shot
    n = segments[-1][1] + 1
    overlay = None if registry_shot is None else registry_shot.overlay
    tuning = json.loads(resolve(rc["kalman"]["tuning"]).read_text())
    car_len = float(shot.get("car_length_px", rc["kalman"]["car_length_px"]))
    r, qs, _ = scaled_kalman(
        tuning, car_len, rc["kalman"]["synthetic_car_length_px"], rc["kalman"].get("q_from")
    )
    init_size_px = float(np.sqrt(shot["init_box"][2] * shot["init_box"][3]))
    r, qs = apply_overrides(r, qs, init_size_px, kalman_overrides(rc))  # tasks C-2 / C-3
    target = {
        "init_frame": int(shot["init_frame"]),
        "init_box": [float(v) for v in shot["init_box"]],
        "reinit_boxes": parse_boxes(shot.get("reinit_boxes")),
        "overlay_boxes": [list(map(float, b)) for b in shot.get("overlay_boxes") or []],
        "hidden_spans": [[int(x) for x in sp] for sp in shot.get("hidden_spans") or []],
        "segments": [list(sg) for sg in segments],
        "overlay_mask": None if overlay is None else overlay.spec(),
    }
    return {
        "video": str(video),
        "n": n,
        "fps": info.fps,
        "target": target,
        "reg": deep_merge(cfg["registration"], shot.get("registration")),  # as run_real_shot
        "gate": params(cfg["tracking"]["kalman"], qs["C2"], r),
    }


def solberg_reference(target: dict, corrections: bool = True) -> Reference:
    """Visibility from the draft annotation (with visibility_corrections.csv on top unless
    ``corrections`` is false); boxes from it, check_boxes.csv and the reviewer."""
    ann = pd.read_csv(resolve(ANN / "frames.csv"))
    vis = {int(r.analysis_frame): r.car_visible in ("yes", "partial") for r in ann.itertuples()}
    if corrections:
        fix = pd.read_csv(resolve(ANN / "visibility_corrections.csv"))
        vis |= {
            int(r.analysis_frame): r.car_visible in ("yes", "partial") for r in fix.itertuples()
        }
    boxes = {
        int(r.analysis_frame): (r.box_x, r.box_y, r.box_w, r.box_h)
        for r in ann.itertuples()
        if np.isfinite(r.box_x)
    }
    extra = pd.read_csv(resolve(ANN / "check_boxes.csv"))
    for r in extra.itertuples():
        boxes[int(r.analysis_frame)] = (r.box_x, r.box_y, r.box_w, r.box_h)
    for f, b in target["reinit_boxes"].items():
        boxes.setdefault(int(f), tuple(b))
    vis |= dict.fromkeys(boxes, True)
    return Reference(vis, boxes)


def regression_reference(shot_name: str, step_s: float = 0.5) -> Reference:
    """The reviewed old run's measured boxes on a ``step_s`` grid; not visible after its loss.

    The old run is ``outputs/reinit_eval/reference/<shot>_front_end_v2.npz``: a copy of the
    front end checked by eye in outputs/real/findings.md (front-end version 2), kept apart
    because run_real_shot.py overwrites outputs/real/<shot>/front_end.npz."""
    path = resolve(REFERENCE_DIR) / f"{shot_name}_front_end_v2.npz"
    if not path.exists():
        live = resolve("outputs/real") / shot_name / "front_end.npz"
        fe = load_front_end(live)
        if json.loads(str(fe.get("key", "{}"))).get("version") != 2:
            raise SystemExit(f"{shot_name}: no version-2 front end to compare with ({path})")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **fe)
    fe = load_front_end(path)
    step = max(1, round(step_s * fe["fps"]))
    measured = np.all(np.isfinite(fe["boxes"]), axis=1)
    vis, boxes = {}, {}
    gone = fe["lost_frames"][0] if len(fe["lost_frames"]) else len(fe["t"])
    for f in range(fe["init_frame"], len(fe["t"]), step):
        if measured[f]:
            boxes[f] = tuple(fe["boxes"][f])
        elif f >= gone and fe["lost_reasons"][0] == "at_border":
            vis[f] = False
    return Reference(vis | dict.fromkeys(boxes, True), boxes)


def real_run(setup: dict, front: tuple, reinit: dict, hidden: list) -> dict:
    guide, mon, reacq = front
    target = setup["target"] | {"reinit_boxes": reinit, "hidden_spans": hidden}
    return run_real_front_end(
        iter_frames(setup["video"], stop=setup["n"]),
        setup["n"],
        setup["fps"],
        target,
        setup["reg"],
        MonitorParams.from_config(mon),
        setup["gate"],
        progress=False,
        guide=GuideParams.from_config(guide),
        reacquire=ReacquireParams.from_config(reacq),
    )


def auto_hidden(fe: dict) -> np.ndarray:
    """Frames the pipeline itself treats as "car not visible": from a lock-on / occlusion /
    overlay loss to the next re-init (or the end)."""
    n = len(fe["t"])
    out = np.zeros(n, bool)
    starts = np.flatnonzero(fe["reinit"])
    for f, why in zip(fe["lost_frames"], fe["lost_reasons"], strict=True):
        if why in AUTO_HIDDEN:
            nxt = starts[starts > f]
            out[f : (nxt[0] if len(nxt) else n)] = True
    return out & (fe["state"] == LOST)


def summarise_fe(fe: dict, ref: Reference | None = None) -> dict:
    """Measured frames, automatic restarts, losses; with ``ref`` also the check frames that are
    wrong (``wrong_box`` + ``measured_hidden``: bad data) or ``missed`` without any review."""
    measured = np.all(np.isfinite(fe["boxes"]), axis=1)
    out = {}
    if ref is not None:
        kinds = [x.kind for x in judge(fe, ref, ReviewParams())]
        out = {
            "wrong_measurements": kinds.count("wrong_box") + kinds.count("measured_hidden"),
            "missed_checks": kinds.count("missed"),
            "check_frames_measured": int(sum(measured[f] for f in ref.boxes if f < len(measured))),
        }
    return out | {
        "measured_frames": int(measured.sum()),
        "auto_reinits": int(fe["auto_reinit"].sum()),
        "reacquired": [
            {"first": int(f), "decided": int(d), "source": str(s)}
            for f, d, s in zip(
                fe["reacquired_frames"],
                fe["reacquired_detected"],
                fe["reacquired_sources"],
                strict=True,
            )
        ],
        "losses": [
            {"frame": int(f), "detected": int(d), "reason": str(r)}
            for f, r, d in zip(
                fe["lost_frames"], fe["lost_reasons"], fe["lost_detected_frames"], strict=True
            )
        ],
    }


def review_job(
    kind: str, shot: str, name: str, front: tuple, config: str | None, corrections: bool = True
):
    """One simulated review (runs in a worker process)."""
    cv2.setNumThreads(1)
    cfg = load_config(config)
    t0 = time.perf_counter()
    setup = real_setup(cfg, shot)
    if kind == "solberg":
        ref = solberg_reference(setup["target"], corrections)
    else:
        ref = regression_reference(shot)
    res = simulate(lambda r, h: real_run(setup, front, r, h), ref, ReviewParams())
    out = {
        "shot": shot,
        "front_end": name,
        "reinits": len(res["reinit_boxes"]),
        "hidden_spans": len(res["hidden_spans"]),
        "interventions": res["interventions"],
        "reinit_frames": sorted(res["reinit_boxes"]),
        "hidden": res["hidden_spans"],
        "given_up": {int(k): v for k, v in res["given_up"].items()},
        "log": res["log"],
        "rounds": res["rounds"],
        "check_frames": len(ref.check_frames()),
        "box_frames": len(ref.boxes),
        "unreviewed": summarise_fe(res["fe_unreviewed"], ref),
        "reviewed": summarise_fe(res["fe"]),
    }
    if kind == "solberg":  # automatic flags with the reviewer's own re-inits, no hidden spans
        tg = setup["target"]
        fe = real_run(setup, front, tg["reinit_boxes"], [])
        out["flags"] = flag_agreement(fe, tg["hidden_spans"])
        if name in ("baseline", "guided", REACQUIRE):  # which of the reviewer's fixes are needed
            out["eliminate"] = eliminate(
                lambda r, h: real_run(setup, front, r, h),
                ref,
                tg["reinit_boxes"],
                [tuple(s) for s in tg["hidden_spans"]],
                ReviewParams(),
            )
    out["runtime_s"] = round(time.perf_counter() - t0, 1)
    return out


def flag_agreement(fe: dict, reviewer_spans) -> dict:
    """Automatic "car not visible" vs the reviewer's hidden spans and the annotated visibility."""
    n = len(fe["t"])
    auto = auto_hidden(fe)
    span = np.zeros(n, bool)
    for a, b in reviewer_spans:
        span[a : b + 1] = True
    watched = np.arange(n) >= fe["init_frame"]
    ann = pd.read_csv(resolve(ANN / "frames.csv"))
    hidden_ann, labelled = np.zeros(n, bool), np.zeros(n, bool)
    for r in ann.itertuples():
        if r.analysis_frame < n:
            labelled[r.analysis_frame] = True
            hidden_ann[r.analysis_frame] = r.car_visible == "no"
    per_span = []
    for a, b in reviewer_spans:
        on = np.flatnonzero(auto[a : b + 1])
        per_span.append(
            {
                "span": [int(a), int(b)],
                "flagged_frames": int(len(on)),
                "first_flagged": int(a + on[0]) if len(on) else None,
                "onset_delay_frames": int(on[0]) if len(on) else None,
            }
        )
    return {
        "auto_spans": spans_of(auto),
        "losses": summarise_fe(fe)["losses"],
        "vs_reviewer_spans": span_agreement(auto, span, watched) | {"spans": per_span},
        "vs_annotation": span_agreement(auto, hidden_ann, labelled & watched),
    }


# ---------------------------------------------------------------- synthetic shots


def synthetic_shots(cfg: dict, seeds_test=(0, 1)) -> list[dict]:
    syn, rq = cfg["synthetic"], cfg["rq4"]
    fps, px_per_m = syn["fps"], cfg["stage_c"]["world_px_per_m"]
    out = []
    for role, spec in rq["shots"].items():
        base = resolve_scenario(syn["scenarios"], spec["scenario"], fps, px_per_m)
        seeds = list(seeds_test) if role == "test" else list(spec["seeds"])
        for factor, levels in SYNTHETIC.items():
            for level in levels:
                sc = apply_factor(
                    base,
                    factor,
                    level,
                    fps=fps,
                    px_per_m=px_per_m,
                    occlusion_start_s=spec.get("occlusion_start_s"),
                    rival_pass_s=spec.get("rival_pass_s"),
                )
                for k in seeds:
                    seed = base.get("seed", 0) + k * rq["seed_stride"]
                    sid = f"{role}_{factor}_{level:g}_s{k}"
                    out.append(
                        {
                            "id": sid,
                            "factor": factor,
                            "level": level,
                            "scenario": sc | {"seed": seed},
                        }
                    )
    return out


def synthetic_job(shot: dict, fronts: dict, config: str | None, check_s: float) -> list[dict]:
    """Every front end on one RQ4 shot: interventions, and Stage D on the unreviewed run."""
    cv2.setNumThreads(1)
    cfg = load_config(config)
    syn = cfg["synthetic"]
    seq = SyntheticSequence(
        load_background(syn["background"]),
        shot["scenario"],
        syn["frame_size"],
        syn["fps"],
        centre_line=syn.get("track_centre_line"),
        stop_alpha=cfg["stop_rule"]["alpha"],
    )
    truth = truth_from_sequence(seq)
    n, fps = seq.n_frames, seq.fps
    px_per_m = cfg["stage_c"]["world_px_per_m"]
    reg = cfg["registration"] | cfg["stage_c"]["registration"]
    tuning = json.loads(resolve(cfg["real"]["kalman"]["tuning"]).read_text())
    kcfg = cfg["tracking"]["kalman"]
    how = ground_point_setting(cfg)
    r = tuning["r_px2"]["auto"]
    qs = {c: tuning["q"][f"auto/{c}"]["q"] for c in ("C0", "C1", "C2", "C3")}
    gate = params(kcfg, qs["C2"], r)
    reviewable = truth["visible"] & (truth["occluded"] <= 0.5)
    step = max(1, round(check_s * fps))
    vis, boxes = {}, {}
    for f in range(0, n, step):
        vis[f] = bool(reviewable[f])
        if reviewable[f]:
            boxes[f] = tuple(float(v) for v in truth["box"][f])
    ref = Reference(vis, boxes)
    target = {"init_frame": 0, "init_box": tuple(truth["box"][0]), "reinit_boxes": {}}
    stop_p = StopRuleParams.from_config(cfg["stop_rule"])

    def frames():
        # render() draws the sensor noise from one sequence-wide generator: reseed it so that
        # every pass (each review round, each front end) sees the same frames, the ones a single
        # in-order render (rq4_sweep.py) gives
        seq.rng = np.random.default_rng(shot["scenario"].get("seed", 0) + 1)
        return ((f.idx, f.t, f.image) for f in map(seq.render, range(n)))

    rows = []
    for name, (guide, mon, reacq) in fronts.items():
        t0 = time.perf_counter()
        losses: dict[tuple[int, str], dict] = {}  # (onset, reason) -> loss, in the round first seen
        rounds = [0]

        def run(reinit, hidden, guide=guide, mon=mon, reacq=reacq, losses=losses, rounds=rounds):
            tg = target | {"reinit_boxes": reinit, "hidden_spans": hidden}
            fe = run_real_front_end(
                frames(),
                n,
                fps,
                tg,
                reg,
                MonitorParams.from_config(mon),
                gate,
                progress=False,
                guide=GuideParams.from_config(guide),
                reacquire=ReacquireParams.from_config(reacq),
            )
            for x in loss_truth(fe, truth, px_per_m):
                losses.setdefault((x["frame"], x["reason"]), x | {"round": rounds[0]})
            rounds[0] += 1
            return fe

        res = simulate(run, ref, ReviewParams())
        row = {
            "shot": shot["id"],
            "factor": shot["factor"],
            "level": shot["level"],
            "front_end": name,
            "reinits": len(res["reinit_boxes"]),
            "hidden_spans": len(res["hidden_spans"]),
            "interventions": res["interventions"],
            "minutes": n / fps / 60,
        }
        for tag, fe in (("unreviewed", res["fe_unreviewed"]), ("reviewed", res["fe"])):
            row |= {
                f"{tag}_{k}": v for k, v in stage_d(fe, truth, kcfg, r, qs, stop_p, how).items()
            }
            row[f"{tag}_hidden_measured"] = hidden_measured(fe, truth)
        row["unreviewed_auto_reinits"] = int(res["fe_unreviewed"]["auto_reinit"].sum())
        row["unreviewed_reacquired"] = int(res["fe_unreviewed"]["reacquired"].sum())
        row["unreviewed_reacquired_sources"] = json.dumps(
            [str(x) for x in res["fe_unreviewed"]["reacquired_sources"]]
        )
        row["reviewed_reacquired"] = int(res["fe"]["reacquired"].sum())
        row["reinit_frames"] = json.dumps(sorted(int(f) for f in res["reinit_boxes"]))
        un = summarise_fe(res["fe_unreviewed"], ref)
        row["unreviewed_wrong_measurements"] = un["wrong_measurements"]
        row["unreviewed_check_frames_measured"] = un["check_frames_measured"]
        # every review round's losses; round 0 is the unreviewed run
        row["losses"] = sorted(losses.values(), key=lambda x: (x["frame"], x["round"]))
        row["runtime_s"] = round(time.perf_counter() - t0, 1)
        rows.append(row)
    return rows


def loss_truth(fe: dict, truth: dict, px_per_m: float) -> list[dict]:
    """Each loss with the truth there: share of the car hidden (``occluded``) at the onset and
    where the check fired, car in view, true speed, and frames from the nearest true standstill
    start (negative: before it; None if more than 2 s away)."""
    occ, n = truth["occluded"], len(truth["occluded"])
    starts = np.array([s["stopped_frames"][0] for s in truth["stops"]], int)
    out = []
    for f, why, d in zip(
        fe["lost_frames"], fe["lost_reasons"], fe["lost_detected_frames"], strict=True
    ):
        f, d = int(f), int(d)
        gap = f - starts
        near = len(gap) > 0 and np.abs(gap).min() <= 2 * fe["fps"]
        out.append(
            {
                "frame": f,
                "detected": d,
                "reason": str(why),
                "occluded": round(float(occ[min(f, n - 1)]), 2),
                "occluded_detected": round(float(occ[min(d, n - 1)]), 2),
                "in_view": bool(truth["visible"][min(f, n - 1)]),
                "speed_ms": round(float(truth["speed_world"][min(f, n - 1)]) / px_per_m, 1),
                "to_stop": int(gap[np.argmin(np.abs(gap))]) if near else None,
            }
        )
    return out


def hidden_measured(fe: dict, truth: dict) -> int:
    """Frames on which the car is mostly hidden (> 50 % occluded) yet a box is measured."""
    measured = np.all(np.isfinite(fe["boxes"]), axis=1)
    return int(np.sum(measured & (truth["occluded"][: len(measured)] > 0.5)))


def stage_d(fe, truth, kcfg, r, qs, p: StopRuleParams, how: str) -> dict:
    """Stage D (C2, RTS-smoothed) against the true stops: TP, FP, FN (ground-point proxy
    ``how``)."""
    res = condition_results(fe, kcfg, r, qs, how=how)
    df = trajectory_px(fe["t"], res["C2"])
    t, v, valid = speed_series(df, "s")
    _, m, keep, _, _ = evaluate_trajectory(t, v, valid, truth["stops"], fe["fps"], p, 0.3)
    return {
        "stops_tp": m["tp"],
        "stops_fp": m["fp"],
        "stops_fn": m["fn"],
        "stops_counted": len(keep),
    }


# ---------------------------------------------------------------- report


def write_report(
    path: Path, real: list[dict], syn: pd.DataFrame | None, fronts: dict, test_seeds=(0, 1)
) -> None:
    lines = [
        "# Manual interventions per front end (simulated reviewer)",
        "",
        "`scripts/eval_reinit.py`. An intervention is a re-init box or a hidden span that the "
        "simulated reviewer (`evaluation.review`) adds until no check frame is wrong. The "
        "reference decides where a re-init is possible and what counts as wrong, so counts are "
        "comparable between front ends on one shot, not across shots. solberg_crash is "
        "unlicensed and its reference is a draft by Claude: a pipeline check, not evidence.",
        "",
        "## Real shots",
        "",
        "| shot | front end | re-inits | hidden spans | interventions | re-init frames | "
        "hidden spans | unreviewed: wrong measurements / boxed check frames measured | "
        "auto restarts (unreviewed) | automatic resumes: unreviewed / reviewed (first frames) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for x in real:
        un, rv = x["unreviewed"].get("reacquired", []), x["reviewed"].get("reacquired", [])
        lines.append(
            f"| {x['shot']} | {x['front_end']} | {x['reinits']} | {x['hidden_spans']} | "
            f"**{x['interventions']}** | {x['reinit_frames']} | {x['hidden']} | "
            f"{x['unreviewed']['wrong_measurements']} / {x['unreviewed']['check_frames_measured']}"
            f" of {x['box_frames']} | {x['unreviewed']['auto_reinits']} | "
            f"{len(un)} / {len(rv)} {[r['first'] for r in rv]} |"
        )
    elim = [x for x in real if "eliminate" in x]
    if elim:
        lines += [
            "",
            "## solberg_crash: which of the reviewer's own interventions are still needed",
            "",
            "The reviewer used 9 re-init boxes and 2 hidden spans. Each is dropped in turn "
            "(spans first, then re-inits in frame order) and stays dropped if no check frame "
            "becomes wrong that was not wrong with all of them.",
            "",
            "| front end | still needed | re-inits needed | hidden spans needed | "
            "errors with all |",
            "|---|---|---|---|---|",
        ]
        for x in elim:
            e = x["eliminate"]
            lines.append(
                f"| {x['front_end']} | **{e['needed']} of {e['of']}** | {e['needed_reinits']} | "
                f"{e['needed_hidden']} | {e['errors_with_all']} |"
            )
    flagged = [x for x in real if "flags" in x]
    if flagged:
        lines += [
            "",
            "## solberg_crash: automatic flags vs the reviewer's hidden spans",
            "",
            "With the reviewer's 9 re-init boxes and no hidden spans. Auto = lost by a "
            "`parked` / `occluded` / `on_overlay` flag, from its onset to the next re-init.",
            "",
            "| front end | automatic spans | reviewer spans: first flagged frame (delay) | "
            "frames vs spans TP/FP/FN | vs annotated visibility TP/FP/FN/TN |",
            "|---|---|---|---|---|",
        ]
        for x in flagged:
            f = x["flags"]
            sp = "; ".join(
                f"{s['span'][0]}-{s['span'][1]}: "
                + (
                    f"{s['first_flagged']} (+{s['onset_delay_frames']})"
                    if s["first_flagged"] is not None
                    else "not flagged"
                )
                for s in f["vs_reviewer_spans"]["spans"]
            )
            a, b = f["vs_reviewer_spans"], f["vs_annotation"]
            lines.append(
                f"| {x['front_end']} | {f['auto_spans']} | {sp} | {a['tp']}/{a['fp']}/{a['fn']} "
                f"| {b['tp']}/{b['fp']}/{b['fn']}/{b['tn']} |"
            )
    if syn is not None and len(syn):
        missed = int(syn["unreviewed_stops_fn"].sum())
        missed_rev = int(syn["reviewed_stops_fn"].sum())
        fp_rev = int(syn["reviewed_stops_fp"].sum())
        lines += [
            "",
            "## RQ4 synthetic shots (exact truth)",
            "",
            f"Per shot; test seeds {', '.join(map(str, test_seeds))} and the dev shot apart (the "
            "dev shot is where CSRT parks on the bridge deck). Cell: interventions (re-inits + "
            "hidden spans) / wrong check frames without review / frames with the car > 50 % under "
            "the bridge yet measured without review / false stops without review (Stage D, C2 "
            "smoothed) -> after it; with re-acquisition also / automatic resumes without "
            "review. Over all shots and front ends: "
            f"{missed} missed stops without review, {missed_rev} after it, "
            f"{fp_rev} false stops after it.",
            "",
        ]
        names = [f for f in fronts if f in set(syn["front_end"])]
        lines.append("| shot | " + " | ".join(names) + " |")
        lines.append("|---|" + "---|" * len(names))
        syn = syn.assign(role=syn["shot"].str.split("_").str[0])
        for role in ("test", "dev"):
            part = syn[syn["role"] == role]
            for shot in sorted(part["shot"].unique(), key=lambda x: (x.split("_s")[0], x)):
                rows = part[part["shot"] == shot].set_index("front_end")
                cells = []
                for f in names:
                    r = rows.loc[f]
                    resumes = getattr(r, "unreviewed_reacquired", 0)
                    resumes = f" / {resumes}" if f == REACQUIRE or f in REACQUIRE_ABLATIONS else ""
                    cells.append(
                        f"**{r.interventions}** ({r.reinits} + {r.hidden_spans}) / "
                        f"{r.unreviewed_wrong_measurements} / {r.unreviewed_hidden_measured} / "
                        f"{r.unreviewed_stops_fp} -> {r.reviewed_stops_fp}{resumes}"
                    )
                lines.append(f"| {shot} | " + " | ".join(cells) + " |")
        if "losses" in syn:
            lines += [
                "",
                "Every `parked` / `occluded` / `on_overlay` loss in any review round (round 0 = "
                "no review): onset frame (frame the check fired), share of the car truly hidden "
                "there (onset -> fired), true speed, frames from the nearest true standstill "
                "start (within 2 s).",
                "",
                "| shot | front end | round | loss | onset (fired) | hidden | in view | speed | "
                "to standstill |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
            hard = [
                (r, x) for r in syn.itertuples() for x in r.losses if x["reason"] in AUTO_HIDDEN
            ]
            for r, x in hard:
                lines.append(
                    f"| {r.shot} | {r.front_end} | {x['round']} | {x['reason']} | "
                    f"{x['frame']} ({x['detected']}) | {x['occluded']:.0%} -> "
                    f"{x['occluded_detected']:.0%} | {'yes' if x['in_view'] else 'no'} | "
                    f"{x['speed_ms']} m/s | {'' if x['to_stop'] is None else x['to_stop']} |"
                )
            if not hard:
                lines.append("| none | | | | | | | | |")
        g = syn.groupby(["role", "factor", "front_end"])[
            ["interventions", "unreviewed_wrong_measurements", "unreviewed_stops_fp"]
        ].sum()
        lines += [
            "",
            "Totals per role and factor (interventions / wrong check frames / false "
            "stops, without review):",
            "",
        ]
        for (role, factor), _ in syn.groupby(["role", "factor"]):
            cells = []
            for f in names:
                r = g.loc[(role, factor, f)]
                cells.append(
                    f"{f} {r.interventions} / {r.unreviewed_wrong_measurements} / "
                    f"{r.unreviewed_stops_fp}"
                )
            lines.append(f"- {role}, {factor}: " + "; ".join(cells))
    lines += ["", "## Front ends", ""]
    for name, (guide, mon, reacq) in fronts.items():
        on = {k: reacq[k] for k in ("sources", "min_foreground") if k in reacq}
        lines.append(
            f"- **{name}**: tracker {guide}; monitor overrides "
            f"{ {k: v for k, v in mon.items() if k in OFF or k in ('max_jump',)} }; "
            + (f"re-acquisition {on}" if reacq.get("enabled") else "no re-acquisition")
        )
    path.write_text("\n".join(lines) + "\n")


def pick(fronts: dict, names: list[str] | None) -> dict:
    """Only the front ends in ``names`` (None: all)."""
    if names is None:
        return fronts
    return {k: v for k, v in fronts.items() if k in names}


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument(
        "--shots",
        nargs="*",
        default=["solberg_crash", "shot01", "shot01_pack", "shot01_green_pair"],
        help="real shots (solberg_crash: annotation reference; others: regression reference)",
    )
    ap.add_argument("--synthetic", action="store_true", help="also the RQ4 occlusion / zoom shots")
    ap.add_argument("--ablations", action="store_true", help="solberg_crash: one piece at a time")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--check-s", type=float, default=0.25, help="synthetic check-frame spacing")
    ap.add_argument(
        "--test-seeds",
        type=int,
        nargs="+",
        default=[0, 1],
        help="RQ4 test-shot seeds (rq4.seed_stride apart); the dev shot keeps its own",
    )
    ap.add_argument("--out", default=None, help="output folder (default outputs/reinit_eval)")
    ap.add_argument("--fronts", nargs="+", default=None, help="only these front ends")
    ap.add_argument(
        "--no-corrections",
        action="store_true",
        help="solberg_crash: the draft visibility without visibility_corrections.csv",
    )
    ap.add_argument(
        "--report-only", action="store_true", help="rebuild report.md from summary.json"
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = resolve(args.out) if args.out else resolve(cfg["paths"]["outputs"]) / "reinit_eval"
    runinfo.configure(cfg, roots=[out], config_path=args.config, args=args)
    out.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        summary = json.loads((out / "summary.json").read_text())
        fronts = {
            k: (v["tracker"], v["monitor"], v.get("reacquire", NO_REACQUIRE))
            for k, v in summary["front_ends"].items()
        }
        syn = pd.DataFrame(summary["synthetic"]) if summary.get("synthetic") else None
        seeds = summary.get("test_seeds", [0, 1])
        write_report(out / "report.md", summary["real"], syn, fronts, seeds)
        print(f"rebuilt {out / 'report.md'}")
        return 0
    jobs = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(args.workers, ctx) as pool:
        for shot in args.shots:
            kind = "solberg" if shot == "solberg_crash" else "regression"
            fronts = front_ends(cfg, args.ablations and kind == "solberg", shot)
            fronts = pick(fronts, args.fronts)
            for name, front in fronts.items():
                jobs.append(
                    pool.submit(
                        review_job, kind, shot, name, front, args.config, not args.no_corrections
                    )
                )
        syn_jobs = []
        if args.synthetic:
            extra = ("guided + rescale (max_sv)", *REACQUIRE_ABLATIONS) if args.ablations else ()
            want = (*SYNTHETIC_FRONTS, *extra)
            fronts = {k: v for k, v in front_ends(cfg, True).items() if k in want}
            fronts = pick(fronts, args.fronts)
            for shot in synthetic_shots(cfg, seeds_test=args.test_seeds):
                syn_jobs.append(pool.submit(synthetic_job, shot, fronts, args.config, args.check_s))
        real = [j.result() for j in jobs]
        for x in real:
            print(
                f"{x['shot']:18s} {x['front_end']:24s} interventions {x['interventions']:2d} "
                f"(re-inits {x['reinit_frames']}, hidden {x['hidden']})"
            )
        syn = pd.DataFrame([row for j in syn_jobs for row in j.result()]) if syn_jobs else None
    fronts_all = pick(front_ends(cfg, args.ablations), args.fronts)
    summary = {
        "review": asdict(ReviewParams()),
        "front_ends": {
            k: {"tracker": g, "monitor": m, "reacquire": r} for k, (g, m, r) in fronts_all.items()
        },
        "test_seeds": args.test_seeds,
        "visibility_corrections": not args.no_corrections,
        "real": real,
    }
    pd.DataFrame(
        [
            {
                k: v
                for k, v in x.items()
                if k not in ("log", "unreviewed", "reviewed", "flags", "given_up")
            }
            for x in real
        ]
    ).to_csv(out / "interventions.csv", index=False)
    if syn is not None:
        syn.drop(columns="losses").to_csv(out / "synthetic.csv", index=False)
        pd.DataFrame(
            [
                {"shot": r.shot, "front_end": r.front_end} | x
                for r in syn.itertuples()
                for x in r.losses
            ]
        ).to_csv(out / "losses.csv", index=False)  # one row per loss, every review round
        summary["synthetic"] = syn.to_dict(orient="records")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    write_report(out / "report.md", real, syn, fronts_all, args.test_seeds)
    print(f"\nOutputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
