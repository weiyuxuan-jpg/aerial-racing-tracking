"""Failure taxonomy on real footage (task E-2; proposal 7.3): which stage failed first.

    python scripts/failure_analysis.py [--entries shot01 ...] [--test-shot] [--include-unreviewed]

Keyframe failures (``evaluation.real_keyframes``, thresholds in car sizes, config ``failures``):
a keyframe whose M-auto C2 smoothed error against the tyre centroid exceeds ``pos_car_sizes``
is blamed on the first stage that is already off there:

1. registration: C2's error at the tyre centroid (M-GT) > ``reg_car_sizes``;
2. ground point / tracking: the configured proxy of the tracked box (``reference.ground_point``)
   mapped by G lies > ``ground_point_car_sizes`` from the tyre centroid. Only a reviewed
   target box on that keyframe (data/annotations/<shot>/target_boxes.csv, protocol section 7;
   scripts/annotate_target_boxes.py drafts one on every landmark keyframe) tells them apart:
   tracking when the tracked box overlaps it with IoU < 0.3, else ground point; without one the
   stage stays "tracking or ground point" (e.g. CSRT's box keeps its first aspect ratio while the
   car turns, so its centre leaves the car's footprint);
3. tracking: otherwise (the box is off in a way the proxy does not show).

A keyframe without tyre points but with a C2 landmark error > ``reg_car_sizes`` is a
registration failure of RQ1. Stop-rule failures come from scripts/rq3_real.py's cases.csv (run
it first): a missed reviewed stop or a false alarm of the core condition (C2; C1 for the local
reference), blamed on registration when > 20 % of its frames have invalid C2 registration, on
tracking when the target is measured on < 80 % of them or the background check says the tracker
sat on scenery, else on the rule. Every row carries the shot's confirmed condition tags (task
E-1). A contact sheet shows the keyframe failures (tracked box yellow, tyre centroid green).

Outputs (outputs/failures/): failures.csv, taxonomy.csv (counts by stage, stratum, split role
and tag), contact_sheet.jpg.
"""

from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np
import pandas as pd

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.evaluation.box_tracking import IOU_TRACKED, iou
from aerialrace.evaluation.real_keyframes import keyframe_table
from aerialrace.evaluation.strata import UNTAGGED, shot_conditions
from aerialrace.landmarks import LandmarkSet
from aerialrace.pipeline.real import load_front_end
from aerialrace.reference.ground_point import proxy_name, setting
from aerialrace.shots import ShotRegistryError, load_shots, use_shot
from aerialrace.target_boxes import FILE as BOX_FILE
from aerialrace.target_boxes import META as BOX_META
from aerialrace.target_boxes import TargetBoxes


def target_boxes(shot: str, include_unreviewed: bool = False) -> dict[int, tuple]:
    """Annotated target boxes (protocol section 7, scripts/annotate_target_boxes.py),
    frame -> (x, y, w, h): reviewed rows with a box (a dry run: also unreviewed rows a person
    judged; AI drafts never, they are the tracker's own box). Empty when none."""
    d = resolve("data/annotations") / shot
    if not TargetBoxes.exists(d):
        return {}
    for f in (BOX_FILE, BOX_META):
        if (d / f).exists():
            runinfo.note_input(d / f)
    truth = TargetBoxes.load(d).truth(reviewed_only=not include_unreviewed)
    return {f: r.box for f, r in truth.items() if r.box is not None}


def keyframe_failures(
    df: pd.DataFrame, fc: dict, proxy: str, tracked=None, annotated=None
) -> list[dict]:
    """``tracked``: entry -> per-frame tracked boxes; ``annotated``: entry -> frame -> box."""
    rows = []
    gp_col = f"gp_{proxy}"
    for _, r in df.iterrows():
        cs = r["car_size_px"]
        pos = r.get("pos_e_C2")
        if (
            r["has_tyres"]
            and pos is not None
            and np.isfinite(pos)
            and pos / cs > fc["pos_car_sizes"]
        ):
            if r["mgt_C2"] / cs > fc["reg_car_sizes"]:
                stage = "registration"
            elif (
                gp_col in r
                and np.isfinite(r[gp_col])
                and r[gp_col] / cs > fc["ground_point_car_sizes"]
            ):
                f, e = int(r["frame"]), r["entry"]
                truth_box = (annotated or {}).get(e, {}).get(f)
                if truth_box is None or tracked is None:
                    stage = "tracking or ground point"
                else:
                    off = iou(tracked[e][f], truth_box) < IOU_TRACKED
                    stage = "tracking" if off else "ground point"
            else:
                stage = "tracking"
            rows.append(
                {
                    "entry": r["entry"],
                    "kind": "keyframe (RQ2)",
                    "frame": int(r["frame"]),
                    "t_s": r["t_s"],
                    "stage": stage,
                    "error_car_sizes": round(pos / cs, 3),
                    "mgt_car_sizes": round(r["mgt_C2"] / cs, 3),
                    "proxy_car_sizes": None if gp_col not in r else round(r[gp_col] / cs, 3),
                    "monitor_events": r["monitor_events"],
                }
            )
        elif (
            r["reg_e_C2"] is not None
            and np.isfinite(r["reg_e_C2"])
            and r["reg_e_C2"] / cs > fc["reg_car_sizes"]
        ):
            rows.append(
                {
                    "entry": r["entry"],
                    "kind": "keyframe (RQ1)",
                    "frame": int(r["frame"]),
                    "t_s": r["t_s"],
                    "stage": "registration",
                    "error_car_sizes": round(r["reg_e_C2"] / cs, 3),
                    "monitor_events": r["monitor_events"],
                }
            )
    return rows


def stop_failures(cases: pd.DataFrame, fe_of, cond_of) -> list[dict]:
    rows = []
    for _, c in cases.iterrows():
        if c["condition"] != cond_of(c["entry"]):
            continue
        miss = c["kind"] == "stop" and str(c["found"]) == "False"
        alarm = c["kind"] == "false alarm"
        if not (miss or alarm):
            continue
        fe = fe_of(c["entry"])
        t = fe["t"]
        w = (t >= float(c["start_s"])) & (t <= float(c["end_s"]))
        invalid = 1 - np.nan_to_num(fe.get("q_c2_valid", np.ones(len(t))), nan=1.0)
        measured = np.all(np.isfinite(fe["boxes"]), axis=1)
        verdict = str(c.get("verdict") or "")
        if w.any() and invalid[w].mean() > 0.2:
            stage = "registration"
        elif (
            (w.any() and measured[w].mean() < 0.8)
            or "scenery" in verdict
            or "background" in verdict
        ):
            stage = "tracking"
        else:
            stage = "rule"
        rows.append(
            {
                "entry": c["entry"],
                "kind": "missed stop" if miss else "false alarm",
                "frame": None,
                "t_s": c["start_s"],
                "stage": stage,
                "monitor_events": None,
                "note": verdict or None,
                "stop_id": c["id"],
            }
        )
    return rows


def contact_sheet(rows: list[dict], paths: dict, boxes: dict, tyres: dict, out) -> None:
    tiles = []
    for r in rows:
        if r["frame"] is None or not str(r["kind"]).startswith("keyframe"):
            continue
        img = cv2.imread(str(paths[r["entry"]] / f"{int(r['frame']):06d}.jpg"))
        b = boxes[r["entry"]][int(r["frame"])]
        if img is None or not np.all(np.isfinite(b)):
            continue
        cx, cy, s = b[0] + b[2] / 2, b[1] + b[3] / 2, max(b[2], b[3])
        x0, y0 = int(max(0, cx - 3 * s)), int(max(0, cy - 3 * s))
        tile = img[y0 : int(cy + 3 * s), x0 : int(cx + 3 * s)].copy()
        cv2.rectangle(
            tile,
            (int(b[0] - x0), int(b[1] - y0)),
            (int(b[0] + b[2] - x0), int(b[1] + b[3] - y0)),
            (0, 220, 255),
            2,
        )
        g = tyres[r["entry"]].get(int(r["frame"]))
        if g is not None:
            cv2.circle(tile, (int(g[0] - x0), int(g[1] - y0)), 4, (60, 200, 60), -1)
        tile = cv2.resize(tile, (320, 320))
        cv2.putText(
            tile,
            f"{r['entry']} f{r['frame']} {r['stage']}",
            (6, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)
    if not tiles:
        return
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(str(out), grid)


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
        "failures_draft" if args.include_unreviewed else "failures"
    )
    runinfo.configure(cfg, roots=[root], config_path=args.config, args=args)
    reg = load_shots()
    fc = cfg["failures"]
    proxy = {"box_centre": "box_center", "bottom_centre": "bottom_center"}.get(
        proxy_name(setting(cfg)), proxy_name(setting(cfg))
    )  # the column names of real_trajectory.PROXIES
    entries = args.entries or [n for n in cfg["real_shots"] if n in reg.shots]
    rows, fes, frame_dirs, boxes, tyres = [], {}, {}, {}, {}
    for name in entries:
        shot = reg.shots.get(name)
        run = resolve(cfg["paths"]["outputs"]) / "real" / name
        if shot is None or not (run / "front_end.npz").exists():
            continue
        try:
            use_shot(reg, shot.video, "evaluate", "failure_analysis", cfg, args.test_shot)
        except ShotRegistryError as e:
            raise SystemExit(str(e)) from None
        fes[name] = load_front_end(run / "front_end.npz")
        boxes[name] = fes[name]["boxes"]
        if cfg["real_shots"][name].get("reference") == "local":
            continue  # no frame-0 errors; its stop cases still count below
        ls = LandmarkSet.load(resolve("data/annotations") / name)
        frames = ls.keyframes if args.include_unreviewed else ls.usable_frames()
        if not frames:
            continue
        frame_dirs[name] = ls.dir / "landmark_frames"
        tyres[name] = {
            f: np.mean([v[:2] for v in t.values()], axis=0)
            for f, t in ls.tyres.items()
            if len(t) == 4
        }
        df = keyframe_table(name, run, ls, frames)
        annotated = {name: target_boxes(name, args.include_unreviewed)}
        rows += keyframe_failures(df, fc, proxy, boxes, annotated)
    cases_path = resolve(cfg["paths"]["outputs"]) / "rq3_real" / "cases.csv"
    if cases_path.exists():
        runinfo.note_input(cases_path)
        cases = pd.read_csv(cases_path)
        cases = cases[cases["entry"].isin(list(fes))]

        def cond_of(e):
            return "C1" if cfg["real_shots"][e].get("reference") == "local" else "C2"

        rows += stop_failures(cases, fes.__getitem__, cond_of)
    else:
        print(f"no {cases_path}: run scripts/rq3_real.py for the stop-rule failures")
    if not rows:
        print("no failures found (or nothing reviewed yet)")
        return 0
    for r in rows:
        shot = reg.shots[r["entry"]]
        r["stratum"] = shot.stratum
        r["role"] = shot.role
        r["condition_tags"] = ";".join(shot_conditions(shot)) or UNTAGGED
    root.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(root / "failures.csv", index=False)
    tax = df.assign(tag=df["condition_tags"].str.split(";")).explode("tag")
    tax.groupby(["stratum", "role", "tag", "kind", "stage"], dropna=False).size().rename(
        "count"
    ).reset_index().to_csv(root / "taxonomy.csv", index=False)
    contact_sheet(rows, frame_dirs, boxes, tyres, root / "contact_sheet.jpg")
    print(df.groupby(["kind", "stage"]).size().to_string())
    print(f"Outputs in {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
