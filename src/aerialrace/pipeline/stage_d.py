"""Stage D on Stage C trajectories (RQ3, RQ4): stop candidates vs. ground-truth stops.

For each measurement source, condition and trajectory (filtered = causal Kalman, smoothed =
RTS), the stop rule of proposal 5.6 runs on the speed in px_ref/s with Stage C's validity flags.
Candidates are matched one-to-one to the ground-truth stops (``slow_s``) by temporal IoU (7.2).

A ground-truth stop is counted for a configuration only if that configuration observes it
(>= ``min_valid_fraction`` valid frames inside the stop); otherwise it is excluded, as proposal
5.6 prescribes. This matters for C3, which has no estimate once the camera leaves frame 0's view.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd

from aerialrace.events.matching import event_metrics
from aerialrace.events.stop_rule import StopRuleParams, detect_stops

CONDITIONS = ("C0", "C1", "C2", "C3")
SOURCES = ("auto", "gt")
TRAJECTORIES = {"filtered": "f", "smoothed": "s"}
CORE = ("auto", "C2", "smoothed")  # the configuration a reviewer would receive
METRICS = (
    "stops",
    "candidates",
    "tp",
    "fp",
    "fn",
    "precision",
    "recall",
    "f1",
    "false_alarms_per_min",
    "mean_iou",
)


def speed_series(df: pd.DataFrame, tag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(t, speed px_ref/s, valid) from a Stage C trajectory table; ``tag`` "f" or "s"."""
    t = df["t_s"].to_numpy()
    v = np.hypot(df[f"vx_{tag}"], df[f"vy_{tag}"]).to_numpy(copy=True)
    if tag == "f":
        v[df["status"].to_numpy() == "init"] = np.nan  # one measurement: no velocity yet
    valid = df["valid"].astype(bool).to_numpy()
    return t, v, valid


def counted_stops(
    stops: list[dict], t, valid, p: StopRuleParams, in_zone=None
) -> tuple[list, list]:
    """Split ground-truth stops into counted / excluded for this trajectory: excluded when too
    few of its frames are valid, when it lies in an excluded time interval, or (``in_zone``, task
    D-1) when the car is inside a spatial exclusion zone on most of its frames."""
    counted, excluded = [], []
    for k, st in enumerate(stops):
        a, b = st["slow_s"]
        inside = (t >= a) & (t <= b)
        in_mask = any(x0 <= a and b <= x1 for x0, x1 in p.exclude_time_s)
        if in_zone is not None and inside.any():
            in_mask |= bool(np.asarray(in_zone, bool)[inside].mean() >= 0.5)
        ok = inside.any() and valid[inside].mean() >= p.min_valid_fraction and not in_mask
        (counted if ok else excluded).append(k)
    return counted, excluded


def evaluate_trajectory(
    t, v, valid, stops: list[dict], fps: float, p: StopRuleParams, iou_thr, in_zone=None
):
    """Candidates, metrics and the counted / excluded split for one speed series (``in_zone``:
    frames with the car inside a spatial exclusion zone, task D-1)."""
    cands = detect_stops(t, v, valid, p, in_zone)
    keep, excluded = counted_stops(stops, t, valid, p, in_zone)
    gts = [tuple(stops[k]["slow_s"]) for k in keep]
    minutes = valid.sum() / fps / 60
    m = event_metrics([(x.start_s, x.end_s) for x in cands], gts, iou_thr, minutes)
    return cands, m, keep, excluded, minutes


def evaluate_shot(
    shot: str,
    stops: list[dict],
    fps: float,
    trajectories: Mapping[tuple[str, str], pd.DataFrame],
    p: StopRuleParams,
    iou_thr: float,
    key: dict | None = None,
):
    """Every (source, condition) trajectory table of one shot x filtered / smoothed.

    Returns (candidate rows, ground-truth stop rows, metric rows, reviewer package for CORE).
    ``key``: extra columns for every row (e.g. the RQ4 factor and level).
    """
    cand_rows, stop_rows, metric_rows, package = [], [], [], {}
    for (src, c), df in trajectories.items():
        for traj, tag in TRAJECTORIES.items():
            t, v, valid = speed_series(df, tag)
            cands, m, keep, excluded, minutes = evaluate_trajectory(
                t, v, valid, stops, fps, p, iou_thr
            )
            row_key = {
                **(key or {}),
                "shot": shot,
                "source": f"M-{src}",
                "condition": c,
                "trajectory": traj,
            }
            by_cand = {i: (keep[j], iou) for i, j, iou in m["matches"]}
            by_stop = {keep[j]: (i, iou) for i, j, iou in m["matches"]}
            for i, x in enumerate(cands):
                gid, iou = by_cand.get(i, (None, math.nan))
                cand_rows.append(
                    {
                        **row_key,
                        "id": i,
                        **x.as_dict(),
                        "matched_stop": gid,
                        "iou": iou,
                        "onset_error_s": (x.start_s - stops[gid]["slow_s"][0])
                        if gid is not None
                        else math.nan,
                    }
                )
            for k, st in enumerate(stops):
                i, iou = by_stop.get(k, (None, math.nan))
                stop_rows.append(
                    {
                        **row_key,
                        "stop": k,
                        "slow_start_s": st["slow_s"][0],
                        "slow_end_s": st["slow_s"][1],
                        "counted": k in keep,
                        "matched": i is not None,
                        "iou": iou,
                        "onset_error_s": cands[i].start_s - st["slow_s"][0]
                        if i is not None
                        else math.nan,
                    }
                )
            metric_rows.append(
                {
                    **row_key,
                    **{k2: m[k2] for k2 in METRICS},
                    "excluded_stops": len(excluded),
                    "valid_minutes": round(minutes, 3),
                    "onset_errors_s": m["onset_error_s"],
                    "end_errors_s": m["end_error_s"],
                }
            )
            if (src, c, traj) == CORE:
                package = {
                    "shot": shot,
                    "configuration": "M-auto / C2 / RTS-smoothed",
                    "candidates": [
                        {
                            "id": i,
                            "start_s": round(x.start_s, 3),
                            "peak_s": round(x.peak_s, 3),
                            "end_s": round(x.end_s, 3),
                            "score": round(x.score, 3),
                            "quality_valid_fraction": round(x.q_v, 3),
                            "reviewer_label": None,
                            "apparent_cause": None,
                        }
                        for i, x in enumerate(cands)
                    ],
                }
    return cand_rows, stop_rows, metric_rows, package


def pooled(metrics: pd.DataFrame, by=("source", "condition", "trajectory")) -> pd.DataFrame:
    """Event counts pooled over shots within each group: P, R, F1, false alarms / min, onset."""
    rows = []
    for keys, g in metrics.groupby(list(by), sort=False):
        tp, fp, fn = g["tp"].sum(), g["fp"].sum(), g["fn"].sum()
        onsets = [x for lst in g["onset_errors_s"] for x in lst]
        n_c, n_s = tp + fp, tp + fn
        p = tp / n_c if n_c else math.nan
        r = tp / n_s if n_s else math.nan
        rows.append(
            {
                "shot": "pooled",
                **dict(zip(by, keys if isinstance(keys, tuple) else (keys,), strict=True)),
                "shots": len(g),
                "stops": n_s,
                "candidates": n_c,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": p,
                "recall": r,
                "f1": 2 * p * r / (p + r) if tp else (0.0 if n_c or n_s else math.nan),
                "false_alarms_per_min": fp / g["valid_minutes"].sum()
                if g["valid_minutes"].sum()
                else math.nan,
                "excluded_stops": g["excluded_stops"].sum(),
                "onset_mean_s": float(np.mean(onsets)) if onsets else math.nan,
                "onset_mean_abs_s": float(np.mean(np.abs(onsets))) if onsets else math.nan,
                "onset_errors_s": onsets,
            }
        )
    return pd.DataFrame(rows)
