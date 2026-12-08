"""RQ2 on real footage against tyre-contact ground truth (task C-4; and the real half of B-2).

    python scripts/rq2_real.py [--entries shot01 ...] [--test-shot] [--include-unreviewed]

For each real_shots entry that is a shot's own target car (its name is a shot of
configs/splits.yaml: the tyre points of task 0-6 belong to that car) and has a run of
scripts/run_real_shot.py (outputs/real/<entry>/: trajectory_<C>.csv, front_end.npz, summary.json,
stops.json), scored on the reviewed keyframes with all four tyre points
(``aerialrace.evaluation.real_trajectory``):

- position error of the raw measurement, the filtered and the smoothed trajectory, C0-C3 (M-auto);
- the chord speed between consecutive annotated keyframes (only a ~2 s mean speed);
- M-GT: each condition's registration error at the annotated ground point (no tracker);
- the tracker's cost: share of frames tracked, re-initialisations per minute;
- H1: stop candidates per condition (guarded, smoothed) against the reviewed real stops of task
  0-3 outside the pit lane and grid (temporal IoU >= 0.3);
- task B-2: the three ground-point proxies of the tracked box against the tyre centroid, by
  heading and bend / straight (proxy_offsets.csv);
- the tracker's box against the reviewed target boxes of protocol section 7
  (data/annotations/<shot>/target_boxes.csv, scripts/annotate_target_boxes.py): IoU (0 where the
  tracker has no box), the share of visible frames with IoU >= 0.3, the centre error in car
  sizes, and the share of boxes that are the CSRT draft accepted unchanged (an IoU of 1 by
  construction). Needs no landmarks, so it is also reported for local-reference entries and
  before the keyframes are reviewed (box_iou.csv, tracker_vs_boxes.json; tracker_boxes.csv).

Errors in px of R and in car sizes (sqrt(w h) of the initial box); m only with a metric
calibration (none yet). Per shot and per stratum, never pooled across strata. Entries with the
local reference (``reference: local``) have no frame-0 trajectory to score and are skipped.
``--include-unreviewed``: a dry run on unreviewed keyframes (and unreviewed target boxes a person
judged; AI drafts never count), written to outputs/rq2_real_draft/ and marked DRAFT: never a
result.

Outputs (outputs/rq2_real/<entry>/): per_keyframe.csv, speed_pairs.csv, proxy_offsets.csv,
metrics.csv, error_vs_time.png, summary.json, box_iou.csv, tracker_vs_boxes.json;
outputs/rq2_real/{shots.csv, strata.csv, tracker_boxes.csv}.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.evaluation.box_tracking import tracker_vs_boxes
from aerialrace.evaluation.real_trajectory import (
    chord_speed_errors,
    keyframe_truth,
    mgt_errors,
    position_errors,
    proxy_offsets,
)
from aerialrace.evaluation.strata import by_condition
from aerialrace.events.matching import event_metrics
from aerialrace.landmarks import LandmarkSet
from aerialrace.pipeline.real import load_front_end
from aerialrace.reference.frame import ReferenceFrame
from aerialrace.registration.chains import CONDITIONS
from aerialrace.shots import ShotRegistryError, load_shots, split_info, use_shot
from aerialrace.target_boxes import FILE as BOX_FILE
from aerialrace.target_boxes import META as BOX_META
from aerialrace.target_boxes import TargetBoxes
from aerialrace.viz import CONDITION_COLOURS, INK, SURFACE, style_axes

ALL = ("C0", *CONDITIONS)
KINDS = {"raw": ("z_x", "z_y"), "filtered": ("x_f", "y_f"), "smoothed": ("x_s", "y_s")}


def _stats(x) -> dict:
    x = np.asarray(list(x), float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0, "median": None, "rms": None, "max": None}
    return {
        "n": int(len(x)),
        "median": round(float(np.median(x)), 3),
        "rms": round(float(np.sqrt(np.mean(x**2))), 3),
        "max": round(float(x.max()), 3),
    }


def real_stops(shot: str) -> list[tuple[float, float]]:
    path = resolve("data/annotations") / shot / "stops.csv"
    if not path.exists():
        return []
    runinfo.note_input(path)
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return [
        (float(r["start_s"]), float(r["end_s"])) for r in rows if r.get("in_pit_or_grid") != "1"
    ]


def score_boxes(name: str, run: Path, include_unreviewed: bool):
    """The tracker's (guarded) box against the target boxes of protocol section 7: reviewed rows
    only, or every row a person judged in a dry run. None when there are none."""
    d = resolve("data/annotations") / name
    if not TargetBoxes.exists(d):
        return None
    for f in (BOX_FILE, BOX_META):
        if (d / f).exists():
            runinfo.note_input(d / f)
    tb = TargetBoxes.load(d)
    truth = tb.truth(reviewed_only=not include_unreviewed)
    if not truth:
        return None
    fe = load_front_end(run / "front_end.npz")
    box = json.loads((run / "summary.json").read_text())["target"]["init_box"]
    size = float(np.sqrt(box[2] * box[3]))
    return tracker_vs_boxes(fe["boxes"], truth, size, tb.accepted_frames())


def score_entry(name, shot, run: Path, ls: LandmarkSet, frames: list[int], iou_thr: float):
    fe = load_front_end(run / "front_end.npz")
    summary = json.loads((run / "summary.json").read_text())
    stops = json.loads((run / "stops.json").read_text())
    for f in ("summary.json", "stops.json"):
        runinfo.note_input(run / f)
    first = int(summary["shot_setup"]["segments"][0][0])
    H_R_r = ReferenceFrame.for_shot(
        name, ls.reference, first, ls.landmarks_on(first), ls.landmarks_on(ls.reference)
    )
    truth = keyframe_truth(ls, frames)
    size = float(np.sqrt(summary["target"]["init_box"][2] * summary["target"]["init_box"][3]))
    tables = {c: pd.read_csv(run / f"trajectory_{c}.csv") for c in ALL}
    for c in ALL:
        runinfo.note_input(run / f"trajectory_{c}.csv")
    per_kf = {f: {"frame": f, "t_s": kt.t_s} for f, kt in truth.items()}
    metrics, pairs = [], []
    for c in ALL:
        for kind, cols in KINDS.items():
            track = tables[c][list(cols)].to_numpy(float)
            e = position_errors(truth, track, H_R_r.H_R_r)
            for f, v in e.items():
                per_kf[f][f"e_{c}_{kind}"] = v
            sp = chord_speed_errors(truth, track, H_R_r.H_R_r)
            pairs += [r | {"condition": c, "trajectory": kind} for r in sp]
            pos, spd = _stats(e.values()), _stats(abs(r["error_px_s"]) for r in sp)
            metrics.append(
                {
                    "entry": name,
                    "source": "M-auto",
                    "condition": c,
                    "trajectory": kind,
                    "keyframes": len(truth),
                    "scored": pos["n"],
                    "pos_median_px": pos["median"],
                    "pos_rms_px": pos["rms"],
                    "pos_max_px": pos["max"],
                    "pos_median_car_sizes": None
                    if pos["median"] is None
                    else round(pos["median"] / size, 4),
                    "speed_pairs": spd["n"],
                    "speed_abs_median_px_s": spd["median"],
                    "speed_rms_px_s": spd["rms"],
                }
            )
    H = {"C0": None, **{c: fe[f"H_{c}"] for c in CONDITIONS}}
    for c, e in mgt_errors(truth, H, H_R_r.H_R_r).items():
        for f, v in e.items():
            per_kf[f][f"mgt_{c}"] = v
        st = _stats(e.values())
        metrics.append(
            {
                "entry": name,
                "source": "M-GT (registration at g*)",
                "condition": c,
                "trajectory": "keyframes",
                "keyframes": len(truth),
                "scored": st["n"],
                "pos_median_px": st["median"],
                "pos_rms_px": st["rms"],
                "pos_max_px": st["max"],
            }
        )
    proxies = proxy_offsets(truth, fe["boxes"], size)
    gt = real_stops(shot.name)
    minutes = float(fe["t"][-1] - fe["t"][0]) / 60
    h1 = {}
    for c in ALL:
        cands = [(x["start_s"], x["end_s"]) for x in stops["guarded"][c]["smoothed"]]
        m = event_metrics(cands, gt, iou_thr, minutes)
        h1[c] = {
            "candidates": len(cands),
            "true_stops": len(gt),
            "tp": m["tp"],
            "fp": m["fp"],
            "fn": m["fn"],
        }
    tr = summary["tracker"]
    tracked = tr["measured_frames"] / max(1, tr["frames_processed"] - tr["init_frame"])
    return {
        "per_keyframe": pd.DataFrame(list(per_kf.values())),
        "metrics": pd.DataFrame(metrics),
        "pairs": pd.DataFrame(pairs),
        "proxies": pd.DataFrame(proxies),
        "h1": h1,
        "reference": H_R_r.as_dict(),
        "car_size_px": size,
        "tracker": {
            "tracked_fraction": round(tracked, 4),
            "reinits_per_min": tr["reinits_per_min"],
            "measured_frames": tr["measured_frames"],
        },
    }


def plot(per_kf: pd.DataFrame, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4), facecolor=SURFACE)
    for c in ALL:
        col = f"e_{c}_smoothed"
        if col in per_kf:
            ax.plot(
                per_kf["t_s"],
                per_kf[col],
                color=CONDITION_COLOURS[c],
                lw=2,
                marker="o",
                ms=4,
                label=f"{c} M-auto smoothed",
            )
        if f"mgt_{c}" in per_kf and c != "C0":
            ax.plot(
                per_kf["t_s"],
                per_kf[f"mgt_{c}"],
                color=CONDITION_COLOURS[c],
                lw=1,
                ls="--",
                label=f"{c} M-GT (registration only)",
            )
    ax.set_yscale("symlog", linthresh=2.0)
    ax.set_xlabel("time (s)", fontsize=9)
    style_axes(ax, "position error in R (px)")
    ax.legend(loc="upper left", frameon=False, fontsize=7, ncol=2)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--entries", nargs="+", default=None)
    ap.add_argument("--test-shot", action="store_true", help="allow test shots (frozen, logged)")
    ap.add_argument("--include-unreviewed", action="store_true", help="dry run: never a result")
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = resolve(cfg["paths"]["outputs"]) / (
        "rq2_real_draft" if args.include_unreviewed else "rq2_real"
    )
    runinfo.configure(cfg, roots=[root], config_path=args.config, args=args)
    reg = load_shots()
    entries = args.entries or [n for n in cfg["real_shots"] if n in reg.shots]
    iou_thr = cfg["evaluation"]["event_iou_threshold"]
    table, box_table = [], []
    for name in entries:
        if name not in reg.shots:
            print(f"{name}: not a shot's own target car (its tyre points are of another car)")
            continue
        shot = reg.shots[name]
        try:
            use_shot(reg, shot.video, "evaluate", "rq2_real", cfg, args.test_shot)
        except ShotRegistryError as e:
            raise SystemExit(str(e)) from None
        run = resolve(cfg["paths"]["outputs"]) / "real" / name
        if not (run / "trajectory_C2.csv").exists():
            print(f"{name}: no run of scripts/run_real_shot.py --shot {name}; skipped")
            continue
        out = root / name
        boxes = score_boxes(name, run, args.include_unreviewed)
        if boxes is not None:
            out.mkdir(parents=True, exist_ok=True)
            boxes[0].to_csv(out / "box_iou.csv", index=False)
            bs = boxes[1] | {"entry": name, "draft": args.include_unreviewed}
            (out / "tracker_vs_boxes.json").write_text(json.dumps(bs, indent=2, default=float))
            box_table.append(bs | {"stratum": shot.stratum, "role": shot.role})
            print(
                f"{name}: tracker vs {bs['frames_visible']} target boxes: IoU median "
                f"{bs['iou_median']}, IoU >= {bs['iou_threshold']} on "
                f"{bs['share_iou_ge_threshold']}, centre error median "
                f"{bs['centre_error_median_car_sizes']} car sizes "
                f"({bs['accepted_draft_share']} of the boxes are accepted CSRT drafts)"
            )
        if cfg["real_shots"][name].get("reference") == "local":
            print(f"{name}: local reference, no frame-0 trajectory to score; skipped")
            continue
        ls = LandmarkSet.load(resolve("data/annotations") / name)
        frames = ls.keyframes if args.include_unreviewed else ls.usable_frames()
        res = score_entry(name, shot, run, ls, frames, iou_thr)
        if res["per_keyframe"].empty:
            print(f"{name}: no reviewed keyframe with four tyre points yet (task 0-6); skipped")
            continue
        out.mkdir(parents=True, exist_ok=True)
        for key in ("per_keyframe", "metrics", "pairs", "proxies"):
            fname = {"pairs": "speed_pairs", "proxies": "proxy_offsets"}.get(key, key) + ".csv"
            res[key].round(4).to_csv(out / fname, index=False)
        label = "DRAFT (unreviewed): not a result. " if args.include_unreviewed else ""
        plot(
            res["per_keyframe"],
            f"{label}{name}: position error at annotated keyframes",
            out / "error_vs_time.png",
        )
        prox = res["proxies"]
        proxy_summary = (
            prox.groupby("proxy")["offset_px"].median().round(3).to_dict() if len(prox) else {}
        )
        summary = {
            "entry": name,
            "split": split_info(shot),
            "stratum": shot.stratum,
            "draft": args.include_unreviewed,
            "keyframes_scored": int(len(res["per_keyframe"])),
            "reference": res["reference"],
            "car_size_px": res["car_size_px"],
            "tracker": res["tracker"],
            "tracker_vs_boxes": None if boxes is None else boxes[1],
            "h1_stops": res["h1"],
            "proxy_offset_px_median": proxy_summary,
            "metrics": res["metrics"].to_dict(orient="records"),
            "notes": "px of R; car sizes = sqrt(w h) of the initial box; speed = chord between "
            "annotated keyframes (~2 s mean); M-GT = registration error at the tyre centroid",
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
        m = res["metrics"]
        table += (m.assign(stratum=shot.stratum, role=shot.role)).to_dict(orient="records")
        core = m[(m["trajectory"] == "smoothed")].set_index("condition")["pos_median_px"]
        print(
            f"{name}: {len(res['per_keyframe'])} keyframes; smoothed M-auto median position "
            "error (px) " + ", ".join(f"{c} {core.get(c)}" for c in ALL)
        )
    if box_table:
        root.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(box_table).to_csv(root / "tracker_boxes.csv", index=False)
    if not table:
        print(
            "no position errors: no target shot has reviewed keyframes with tyre points (task 0-6)"
            + (f"; tracker vs target boxes in {root / 'tracker_boxes.csv'}" if box_table else "")
        )
        return 0
    df = pd.DataFrame(table)
    df.to_csv(root / "shots.csv", index=False)
    # per stratum and split role: dev and test shots are never pooled into one number
    strata = (
        df.groupby(["stratum", "role", "source", "condition", "trajectory"], dropna=False)
        .agg(
            shots=("entry", "nunique"),
            pos_median_px=("pos_median_px", "median"),
            speed_rms_px_s=("speed_rms_px_s", "median"),
        )
        .reset_index()
    )
    strata.to_csv(root / "strata.csv", index=False)
    tagged = by_condition(df, reg, "entry")  # task E-1: stratum, then condition tag
    tagged.groupby(
        ["stratum", "role", "condition_tag", "source", "condition", "trajectory"], dropna=False
    ).agg(
        shots=("entry", "nunique"), pos_median_px=("pos_median_px", "median")
    ).reset_index().to_csv(root / "by_condition.csv", index=False)
    print(f"Outputs in {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
