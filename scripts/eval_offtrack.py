"""Road-departure candidates on a real shot, compared with a manual annotation.

Runs the off-track rule (aerialrace.events.offtrack_rule) on the tracked ground point of
``scripts/run_real_shot.py`` and the annotated road (``road.json``), for each ground-point proxy,
and compares the candidates with the annotation:

  events   one-to-one temporal-IoU matching against the annotated off-track events (and against
           the merged accident event); start / end errors in s and frames
  frames   agreement on the annotated sample frames (off_road / stopped = positive, on_road =
           negative; near_edge and unclear are left out)
  geometry tracked vs. annotated ground point; annotated ground point vs. the road map
  coverage share of frames the rule could judge, and why the others could not be

If the annotation is a draft by the same person (or tool) that built the rule, say so next to
every number: it is then a pipeline check, not an independent evaluation.

Outputs (outputs/offtrack/<shot>/): offtrack_candidates.csv, signals_<proxy>.csv, metrics.json,
report.md, timeline.png, road_trajectory.png, review.mp4

Usage:  python scripts/eval_offtrack.py --shot solberg_crash
        --ann 人工标注/专项事件标注/solberg_crash
        [--no-video]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.events.matching import match_events
from aerialrace.events.offtrack_rule import signed_distance
from aerialrace.pipeline.offtrack import (
    GROUND_POINTS,
    RoadMap,
    road_in_frame,
    run_offtrack,
)
from aerialrace.pipeline.real import load_front_end
from aerialrace.registration.homography import apply
from aerialrace.video import H264Writer, iter_frames
from aerialrace.viz import (
    CONDITION_COLOURS,
    CRITICAL,
    GRID,
    INK,
    INK_2,
    MUTED,
    SERIES,
    SURFACE,
    draw_label,
    style_axes,
)

POSITIVE, NEGATIVE = {"off_road", "stopped_after_collision"}, {"on_road"}
PROXY_COLOURS = {
    "box_centre": CONDITION_COLOURS["C1"],
    "lower_centre": CONDITION_COLOURS["C2"],
    "bottom_centre": CONDITION_COLOURS["C3"],
}


def event_metrics(cands, events: pd.DataFrame, fps: float, iou: float) -> dict:
    gts = [(r.start_s, r.end_s) for r in events.itertuples()]
    cs = [(c.start_s, c.end_s) for c in cands]
    matches, fp, fn = match_events(cs, gts, iou)
    pairs = []
    for i, j, v in matches:
        g = events.iloc[j]
        pairs.append(
            {
                "event": g.event_id,
                "candidate": i,
                "iou": round(v, 3),
                "start_error_s": round(cands[i].start_s - g.start_s, 3),
                "start_error_frames": cands[i].start_idx - int(g.start_frame),
                "end_error_s": round(cands[i].end_s - g.end_s, 3),
                "end_error_frames": cands[i].end_idx - int(g.end_frame),
            }
        )
    return {
        "events": len(gts),
        "candidates": len(cs),
        "tp": len(matches),
        "fp": len(fp),
        "fn": len(fn),
        "missed": [events.iloc[j].event_id for j in fn],
        "pairs": pairs,
    }


def frame_metrics(cands, frames: pd.DataFrame, sig: pd.DataFrame) -> dict:
    inside = np.zeros(len(sig), bool)
    for c in cands:
        inside[c.start_idx : c.end_idx + 1] = True
    out = {
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "tn": 0,
        "excluded_near_edge": 0,
        "excluded_unclear": 0,
        "rule_invalid_on_labelled": 0,
        "disagreements": [],
    }
    for r in frames.itertuples():
        f = int(r.analysis_frame)
        if f >= len(sig):
            continue
        if r.state == "near_edge":
            out["excluded_near_edge"] += 1
            continue
        if r.state == "unclear":
            out["excluded_unclear"] += 1
            continue
        if not sig.at[f, "valid"]:
            out["rule_invalid_on_labelled"] += 1
        truth, pred = r.state in POSITIVE, bool(inside[f])
        key = {(True, True): "tp", (False, True): "fp", (True, False): "fn", (False, False): "tn"}
        out[key[(truth, pred)]] += 1
        if truth != pred:
            out["disagreements"].append({"frame": f, "state": r.state, "candidate": pred})
    return out


def geometry_metrics(frames: pd.DataFrame, sig: pd.DataFrame, fe: dict, road: RoadMap) -> dict:
    rows = []
    for r in frames.dropna(subset=["ground_x"]).itertuples():
        f = int(r.analysis_frame)
        g_ann = np.array([r.ground_x, r.ground_y])
        k = road.keyframe_for(f)
        d_ann = np.nan
        size = float(np.sqrt(r.box_w * r.box_h))
        if k is not None:
            d_ann = signed_distance(g_ann, road_in_frame(road, k, f, fe["H_C1"])) / size
        trk = np.array([sig.at[f, "gx"], sig.at[f, "gy"]])
        err = float(np.linalg.norm(trk - g_ann)) if np.all(np.isfinite(trk)) else np.nan
        rows.append(
            {
                "frame": f,
                "state": r.state,
                "annotated_d": d_ann,
                "tracked_d": sig.at[f, "d"],
                "point_error_px": err,
                "point_error_sizes": err / size if math.isfinite(err) else np.nan,
            }
        )
    g = pd.DataFrame(rows)
    on, off = g[g.state == "on_road"], g[g.state.isin(POSITIVE)]
    return {
        "frames_with_points": len(g),
        "ground_point_error_px_median": float(g.point_error_px.median()),
        "ground_point_error_car_sizes_median": float(g.point_error_sizes.median()),
        "annotated_on_road_inside_road_map": f"{int((on.annotated_d < 0).sum())}/{len(on)}",
        "annotated_off_road_outside_road_map": f"{int((off.annotated_d > 0).sum())}/{len(off)}",
        "table": g.round(3).to_dict(orient="records"),
    }


def _starts(em: dict) -> str:
    return ", ".join(f"{q['event']} {q['start_error_frames']:+d}" for q in em["pairs"]) or "-"


def sensitivity(sig: pd.DataFrame, episodes: pd.DataFrame, merged: pd.DataFrame, oc: dict):
    """Which hysteresis setting decides whether a brief return to the road splits an event."""
    from aerialrace.events.offtrack_rule import OfftrackParams, detect_offtrack

    rows = []
    for back in (0.2, 0.4, 0.6):
        for tol in (0.1, 0.15, 0.3):
            p = OfftrackParams.from_config(
                oc | {"min_back_s": back, "tol_out": tol, "tol_back": tol}
            )
            cs = detect_offtrack(sig.t_s.to_numpy(), sig.d.to_numpy(), sig.valid.to_numpy(), p)
            e = event_metrics(cs, episodes, 25.0, oc["event_iou_threshold"])
            m = event_metrics(cs, merged, 25.0, oc["event_iou_threshold"])
            rows.append(
                {
                    "min_back_s": back,
                    "tol": tol,
                    "candidates": len(cs),
                    "episodes": f"{e['tp']}/{e['events']}: {_starts(e)}",
                    "merged": f"{m['tp']}/{m['events']}: {_starts(m)}",
                }
            )
    return rows


def log_experiment(path: Path, shot: str, annotator: str, oc: dict, metrics: dict, core: str):
    """One row per run with the fields every experiment must report (accident detected, false
    alarms, start / end errors, share of frames judged, unclear frames)."""
    m = metrics["proxies"][core]
    pairs = m["merged_event"]["pairs"]
    row = {
        "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
        "shot": shot,
        "annotator": annotator,
        "ground_point": core,
        "params": json.dumps(
            {
                k: oc[k]
                for k in ("tol_out", "tol_back", "min_out_s", "min_back_s", "min_valid_fraction")
            }
        ),
        "accident_detected": bool(m["merged_event"]["tp"]),
        "candidates": m["events"]["candidates"],
        "episodes_matched": f"{m['events']['tp']}/{m['events']['events']}",
        "false_alarms": m["merged_event"]["fp"],
        "start_error_s": pairs[0]["start_error_s"] if pairs else None,
        "end_error_s": pairs[0]["end_error_s"] if pairs else None,
        "share_frames_judged": m["coverage"]["share_judged"],
        "annotated_unclear_frames": metrics["annotated_unclear_frames"],
        "frame_level_tp_fp_fn_tn": "/".join(str(m["frames"][k]) for k in ("tp", "fp", "fn", "tn")),
    }
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


# ---------------------------------------------------------------- figures


def plot_timeline(sigs, cands, events, frames, cfg, path: Path) -> None:
    core = cfg["ground_point"]
    fig, ax = plt.subplots(figsize=(11, 4.2), facecolor=SURFACE)
    for e in events.itertuples():
        ax.axvspan(e.start_s, e.end_s, color=GRID, alpha=0.8, linewidth=0)
        ax.text(
            (e.start_s + e.end_s) / 2,
            0.97,
            f"{e.event_id} (annotated)",
            ha="center",
            va="top",
            transform=ax.get_xaxis_transform(),
            color=INK_2,
            fontsize=8,
        )
    for how, sig in sigs.items():
        d = np.clip(sig["d"].where(sig["valid"]), -3, 6)
        ax.plot(
            sig["t_s"],
            d,
            color=PROXY_COLOURS[how],
            linewidth=2 if how == core else 1,
            alpha=1 if how == core else 0.6,
            label=f"ground point: {how}",
        )
    ax.axhline(cfg["tol_out"], color=MUTED, linewidth=1)
    ax.axhline(-cfg["tol_back"], color=MUTED, linewidth=1)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    for c in cands[core]:
        ax.plot(
            [c.start_s, c.end_s], [-2.6, -2.6], color=CRITICAL, linewidth=6, solid_capstyle="butt"
        )
    ax.text(0.0, -2.35, "candidates (core proxy)", color=INK_2, fontsize=8)
    for r in frames.itertuples():
        y = {
            "on_road": -1.5,
            "near_edge": 0.0,
            "off_road": 1.5,
            "stopped_after_collision": 1.5,
            "unclear": np.nan,
        }[r.state]
        ax.plot(r.source_time_s, y, "|", color=INK, markersize=8)
    ax.text(
        0.0, -1.35, "annotated state: on (-1.5) / edge (0) / off (+1.5)", color=INK_2, fontsize=8
    )
    ax.set_ylim(-3, 6.2)
    ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK_2)
    style_axes(ax, "distance outside the road (car sizes)")
    ax.set_xlabel("time in the analysis copy (s)", color=INK_2, fontsize=9)
    ax.set_title(
        "Ground point vs. annotated road: signed distance (>0 outside), clipped to [-3, 6]",
        loc="left",
        color=INK,
        fontsize=10,
    )
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def plot_road_trajectory(video, fe, road, sig, frames, path: Path) -> None:
    keys = sorted(k for k in road.use_for)
    imgs = {}
    for i, _, f in iter_frames(video, stop=max(keys) + 1):
        if i in keys:
            imgs[i] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.4 * len(keys), 3.1), facecolor=SURFACE)
    for ax, k in zip(np.atleast_1d(axes), keys, strict=True):
        ax.imshow(imgs[k], alpha=0.75)
        for p in road.polygons[k]:
            q = np.vstack([p, p[:1]])
            ax.fill(q[:, 0], q[:, 1], color=SERIES, alpha=0.25, linewidth=0)
            ax.plot(q[:, 0], q[:, 1], color=SERIES, linewidth=1)
        a, b = road.use_for[k]
        s = sig[(sig.frame >= a) & (sig.frame <= b) & sig.valid]
        if len(s):
            H = [np.linalg.inv(fe["H_C1"][k]) @ fe["H_C1"][f] for f in s.frame]
            pts = np.array(
                [
                    apply(h / h[2, 2], np.array([[x, y]]))[0]
                    for h, x, y in zip(H, s.gx, s.gy, strict=True)
                ]
            )
            out = s.d.to_numpy() > 0
            ax.scatter(pts[~out, 0], pts[~out, 1], s=9, color=CONDITION_COLOURS["C3"])
            ax.scatter(pts[out, 0], pts[out, 1], s=9, color=CRITICAL)
        ax.set_xlim(0, imgs[k].shape[1])
        ax.set_ylim(imgs[k].shape[0], 0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"keyframe {k}: frames {a}-{b}", loc="left", color=INK, fontsize=9)
    fig.text(
        0.01,
        -0.02,
        "Blue = annotated road. Dots = tracked ground point of the frames this "
        "keyframe serves, mapped into it: aqua inside the road, red outside.",
        color=INK_2,
        fontsize=8,
    )
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def write_review(video, fe, road, sig, cands, frames, path: Path, width: int = 1470) -> None:
    state_at = {int(r.analysis_frame): r.state for r in frames.itertuples()}
    in_cand = np.zeros(len(sig), bool)
    for c in cands:
        in_cand[c.start_idx : c.end_idx + 1] = True
    last_state = ""
    with H264Writer(path, 25) as w:
        for i, t, frame in iter_frames(video, stop=len(sig)):
            s = width / frame.shape[1]
            img = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            k = road.keyframe_for(i)
            if k is not None:
                over = img.copy()
                for p in road_in_frame(road, k, i, fe["H_C1"]):
                    q = np.round(p * s).astype(np.int32)
                    cv2.fillPoly(over, [q], (214, 120, 42))
                    cv2.polylines(img, [q], True, (214, 120, 42), 2, cv2.LINE_AA)
                img = cv2.addWeighted(img, 0.7, over, 0.3, 0)
            b = fe["boxes"][i]
            r = sig.iloc[i]
            if np.all(np.isfinite(b)):
                x, y, bw, bh = (b * s).round().astype(int)
                cv2.rectangle(img, (x, y), (x + bw, y + bh), (255, 255, 255), 1)
                colour = (60, 60, 230) if r.d > 0 else (120, 175, 27)
                if math.isfinite(r.gx):  # no road map before the first keyframe range
                    cv2.circle(img, (int(r.gx * s), int(r.gy * s)), 6, colour, -1, cv2.LINE_AA)
            last_state = state_at.get(i, last_state)
            dtxt = f"{r.d:+.2f} car sizes" if math.isfinite(r.d) else "n/a"
            draw_label(
                img,
                f"frame {i}  t={t:5.2f}s  distance {dtxt}  "
                f"{'valid' if r.valid else 'not judged: ' + r.why}",
                (10, 26),
                0.55,
            )
            draw_label(
                img,
                f"annotated (latest sample): {last_state or '-'}",
                (10, img.shape[0] - 14),
                0.55,
            )
            if in_cand[i]:
                cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (60, 60, 230), 8)
                draw_label(img, "OFF-TRACK CANDIDATE (for review)", (img.shape[1] - 360, 26), 0.6)
            w.write(img)


# ---------------------------------------------------------------- main


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--shot", default="solberg_crash")
    ap.add_argument("--ann", default="人工标注/专项事件标注/solberg_crash")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    runinfo.configure(cfg, config_path=args.config, args=args)
    oc, shot = cfg["offtrack"], cfg["real_shots"][args.shot]
    video = resolve(shot["video"])
    ann = resolve(args.ann)
    out = resolve(cfg["paths"]["outputs"]) / "offtrack" / args.shot
    out.mkdir(parents=True, exist_ok=True)
    fe = load_front_end(resolve(cfg["paths"]["outputs"]) / "real" / args.shot / "front_end.npz")
    road = RoadMap.load(ann / "road.json")
    frames = pd.read_csv(ann / "frames.csv")
    events = pd.read_csv(ann / "events.csv")
    annotator = json.loads((ann / "road.json").read_text()).get("annotator", "unknown")
    fps = float(fe["fps"])

    sigs, cands, rows, metrics = {}, {}, [], {"annotator": annotator, "params": oc, "proxies": {}}
    off_events = events[events.type == "offtrack"].reset_index(drop=True)
    merged = events[events.type == "accident_merged"].reset_index(drop=True)
    for how in GROUND_POINTS:
        sig, cs = run_offtrack(fe, road, oc, how)
        sigs[how], cands[how] = sig, cs
        sig.round(4).to_csv(out / f"signals_{how}.csv", index=False)
        for j, c in enumerate(cs):
            rows.append(
                {
                    "ground_point": how,
                    "id": j,
                    **{
                        k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in c.as_dict().items()
                    },
                }
            )
        window = sig[sig.frame >= min(road.use_for[k][0] for k in road.use_for)]
        why = window.loc[~window.valid, "why"].value_counts().to_dict()
        metrics["proxies"][how] = {
            "events": event_metrics(cs, off_events, fps, oc["event_iou_threshold"]),
            "merged_event": event_metrics(cs, merged, fps, oc["event_iou_threshold"]),
            "frames": frame_metrics(cs, frames, sig),
            "coverage": {
                "frames_in_window": len(window),
                "judged": int(window.valid.sum()),
                "share_judged": round(float(window.valid.mean()), 3),
                "not_judged_by_reason": why,
            },
        }
    core = oc["ground_point"]
    metrics["geometry"] = geometry_metrics(frames, sigs[core], fe, road)
    metrics["sensitivity"] = sensitivity(sigs[core], off_events, merged, oc)
    metrics["annotated_unclear_frames"] = int((frames.state == "unclear").sum())
    pd.DataFrame(rows).to_csv(out / "offtrack_candidates.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))

    plot_timeline(sigs, cands, off_events, frames, oc, out / "timeline.png")
    plot_road_trajectory(video, fe, road, sigs[core], frames, out / "road_trajectory.png")
    if not args.no_video:
        write_review(video, fe, road, sigs[core], cands[core], frames, out / "review.mp4")

    lines = [
        f"# Off-track candidates: {args.shot}",
        "",
        f"Annotation: **{annotator}**. If this is a draft by the rule's author, every number "
        "below is a pipeline check, not an independent evaluation.",
        "",
        f"Core ground point: `{core}`; rule: {json.dumps(oc)}",
        "",
        "| ground point | candidates | events matched | start error (frames) | "
        "frames TP/FP/FN/TN | share judged |",
        "|---|---|---|---|---|---|",
    ]
    for how in GROUND_POINTS:
        pm = metrics["proxies"][how]
        se = ", ".join(f"{p['event']}: {p['start_error_frames']:+d}" for p in pm["events"]["pairs"])
        fr = pm["frames"]
        lines.append(
            f"| {how} | {pm['events']['candidates']} | {pm['events']['tp']}/"
            f"{pm['events']['events']} | {se or '-'} | {fr['tp']}/{fr['fp']}/{fr['fn']}/"
            f"{fr['tn']} | {pm['coverage']['share_judged']} |"
        )
    lines += ["", "Candidates (core):", ""]
    for c in cands[core]:
        lines.append(
            f"- {c.start_s:.2f}-{c.end_s:.2f} s (frames {c.start_idx}-{c.end_idx}), "
            f"peak {c.peak_distance:.2f} car sizes at {c.peak_s:.2f} s, valid "
            f"{c.valid_fraction:.0%}{', still off at the end' if c.open_at_end else ''}"
        )
    g = metrics["geometry"]
    lines += [
        "",
        f"Geometry: tracked vs. annotated ground point median "
        f"{g['ground_point_error_px_median']:.1f} px "
        f"({g['ground_point_error_car_sizes_median']:.2f} car sizes); annotated on-road points "
        f"inside the road map {g['annotated_on_road_inside_road_map']}, off-road points "
        f"outside {g['annotated_off_road_outside_road_map']}.",
    ]
    lines += [
        "",
        "Sensitivity (informational, NOT used to pick parameters: one clip cannot tune them):",
        "",
        "| min_back_s | tol | candidates | vs E1/E3 (start error, frames) | vs merged A1 |",
        "|---|---|---|---|---|",
    ]
    for r in metrics["sensitivity"]:
        lines.append(
            f"| {r['min_back_s']} | {r['tol']} | {r['candidates']} | {r['episodes']} | "
            f"{r['merged']} |"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n")
    log_experiment(out.parent / "experiment_log.csv", args.shot, annotator, oc, metrics, core)
    print("\n".join(lines))
    print(f"\nOutputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
