"""Stage C on synthetic shots (RQ2, RQ4): front end and back end for any shot.

Front end (one pass over the frames): CSRT is initialised from the first ground-truth box
("manual" init) and re-initialised from ground truth when it loses the car (counted), but only
while a reviewer could redraw the box: the car is inside the frame and at most
1 - ``reinit_min_visible_fraction`` of its body is hidden under an occluder. While the car is
hidden the tracker's own box is the measurement, or there is none when CSRT reports failure.
The dilated car box is masked out of camera-motion estimation (Stage A), and C1/C2/C3 give
H_{0<-t} per frame (C0: identity).

Per frame the front end also keeps the quality signals a deployed pipeline has without ground
truth (``QUALITY``): inliers, inlier ratio, residual and validity of the frame-to-frame fit (C1)
and of the frame-to-keyframe registration (C2, C3), the size of that registration's correction,
whether C3 is anchored, and CSRT's own success flag. The Kalman innovations (NIS, gating) come
from the back end.

Back end: the ground point g_t is mapped into frame 0 by each condition and filtered with a
constant-velocity Kalman filter (Mahalanobis gating, trajectory split at long gaps) and the RTS
smoother. With ``tracking.kalman.split_on_invalid`` a frame whose registration failed its quality
checks gives that condition no measurement, and the trajectory is split there instead of bridged
by a wrong transform (proposal 5.3 step 5); off, every frame is mapped as before.
Two measurement sources (proposal 7.1): M-auto = the ground point of the CSRT box
(``reference.ground_point``, box centre by default; ``how`` below), the real pipeline; M-GT = the
true ground point, which isolates registration error from tracking error.
Scores are on the true track plane (synthetic R = world): positions in m, speeds in m/s.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from aerialrace.evaluation.trajectory import error_stats, position_error, speed_from_positions
from aerialrace.reference.ground_point import (
    DEFAULT,
    box_centre,
    ground_point,
    ground_points,
    to_reference,
    velocity_to,
)
from aerialrace.registration.chains import CONDITIONS, ChainedRegistrar
from aerialrace.registration.homography import apply, corner_error
from aerialrace.runinfo import note_input
from aerialrace.tracking.kalman import (
    GATED,
    INIT,
    STATUS_NAMES,
    KalmanParams,
    innovation_nis,
    kalman_filter,
    rts_smooth,
)
from aerialrace.tracking.tracker import CarTracker, car_mask, iou

ALL = ("C0", *CONDITIONS)
SOURCES = ("auto", "gt")
NAMES = {
    "C0": "C0 no compensation",
    "C1": "C1 frame-to-frame chain",
    "C2": "C2 keyframe chain",
    "C3": "C3 anchored to frame 0",
}
# per-frame quality signals; c1 = frame-to-frame fit, c2 = frame -> keyframe (both NaN on frame 0).
# c1_valid / c2_valid: the frame counts as registered (registration.quality_valid / direct_valid);
# c2_fit_used: the fit passed registration.direct and the chain used it (missing from front ends
# cached earlier). C1 always uses its fit.
QUALITY = (
    "c1_inliers",
    "c1_inlier_ratio",
    "c1_rms_px",
    "c1_valid",
    "c2_inliers",
    "c2_inlier_ratio",
    "c2_rms_px",
    "c2_valid",
    "c2_fit_used",
    "c2_correction_px",
    "c3_anchored",
)


# ---------------------------------------------------------------- ground truth


def truth_from_arrays(arrays, speed_world: np.ndarray, stops: list[dict]) -> dict:
    """The ground truth Stage C/D needs, from ground_truth.npz-style arrays."""
    n = len(arrays["t_s"])

    def get(key, default):  # keys added for RQ4 are missing from older shots
        return arrays[key] if key in arrays else default

    return {
        "G0": arrays["G_frame_from_world"][0],
        "H_ref": arrays["H_ref_from_t"],
        "box": arrays["car_bbox_frame"],
        "ground_frame": arrays["car_ground_point_frame"],
        "world": arrays["car_ground_point_world"],
        "speed_world": np.asarray(speed_world, float),
        "visible": np.asarray(get("car_visible", np.ones(n, bool)), bool),
        "occluded": np.asarray(get("car_occluded_fraction", np.zeros(n)), float),
        "rival_box": get("rival_bbox_frame", None),
        "stops": stops,
    }


def load_truth(seq_dir: Path) -> dict:
    """Ground truth of a shot written by scripts/make_synthetic.py."""
    for f in ("ground_truth.npz", "car_track.csv", "stops.json"):
        note_input(seq_dir / f)
    with np.load(seq_dir / "ground_truth.npz") as gt:
        arrays = {k: gt[k] for k in gt.files}
    track = pd.read_csv(seq_dir / "car_track.csv")
    stops = json.loads((seq_dir / "stops.json").read_text())["stops"]
    return truth_from_arrays(arrays, track["speed_world_px_s"].to_numpy(), stops)


def truth_from_sequence(seq) -> dict:
    """Ground truth of an in-memory ``SyntheticSequence`` (no files)."""
    arrays, df, meta = seq.ground_truth()
    return truth_from_arrays(arrays, df["speed_world_px_s"].to_numpy(), meta["stops"])


def reviewable(truth: dict, min_visible_fraction: float) -> np.ndarray:
    """Frames on which a reviewer can see the car well enough to redraw its box."""
    return truth["visible"] & (truth["occluded"] <= 1.0 - min_visible_fraction)


# ---------------------------------------------------------------- front end


def _iou(a, b) -> float:
    return iou(tuple(a), tuple(b)) if np.all(np.isfinite(a)) and np.all(np.isfinite(b)) else np.nan


def run_front_end(
    frames: Iterable[tuple[int, float, np.ndarray]],
    truth: dict,
    reg: dict,
    tracking: dict,
    fps: float,
    n: int,
    desc: str | None = None,
    progress: bool = True,
) -> dict:
    """One pass over ``frames`` ((index, timestamp s, BGR) for indices 0..n-1)."""
    tracker, chain = CarTracker(), ChainedRegistrar(reg, fps)
    dil = reg["car_mask_dilation_px"]
    max_err = tracking["reinit_max_centre_error_frac"]
    min_iou = tracking["reinit_min_iou"]
    can_review = reviewable(truth, tracking.get("reinit_min_visible_fraction", 0.5))
    rivals = truth.get("rival_box")
    t = np.full(n, np.nan)
    boxes = np.full((n, 4), np.nan)  # the measurement; NaN = none (hidden car, tracker failed)
    ok_flags, reinit = np.zeros(n, bool), np.zeros(n, bool)
    raw_iou, rival_iou = np.full(n, np.nan), np.full(n, np.nan)  # CSRT output before re-init
    H = {c: np.full((n, 3, 3), np.nan) for c in CONDITIONS}
    q = {k: np.full(n, np.nan) for k in QUALITY}
    last_box, size = None, None
    for i, ts, frame in tqdm(frames, total=n, desc=desc, unit="frame", disable=not progress):
        if i >= n:
            break
        t[i], size = ts, (frame.shape[1], frame.shape[0])
        gt_box = tuple(truth["box"][i])
        if i == 0:
            tracker.init(frame, gt_box)
            box, ok, raw_iou[i] = gt_box, True, 1.0
        else:
            ok, box = tracker.update(frame)
            raw_iou[i] = iou(box, gt_box)
            if rivals is not None:
                rival_iou[i] = max(iou(box, tuple(r)) for r in rivals[i])
            err = np.linalg.norm(box_centre(box) - box_centre(gt_box))
            lost = not ok or err > max_err * max(gt_box[2], gt_box[3]) or raw_iou[i] < min_iou
            if lost and can_review[i]:  # a reviewer would notice and redraw the box
                tracker.reinit(frame, gt_box)
                box, reinit[i] = gt_box, True
            elif not ok:  # nobody can see the car to correct it, and CSRT gave up
                box = None
        ok_flags[i] = ok
        if box is not None:
            boxes[i] = last_box = box
        mask = car_mask(frame.shape, last_box, dil)
        step = chain.start(frame, mask) if i == 0 else chain.step(frame, mask)
        for c in CONDITIONS:
            if step.H[c] is not None:
                H[c][i] = step.H[c]
        _record_quality(q, i, step)
    return {
        "t": t,
        "fps": fps,
        "frame_size": np.array(size),
        "boxes": boxes,
        "tracker_ok": ok_flags,
        "reinit": reinit,
        "reviewable": can_review[:n],
        "raw_iou": raw_iou,
        "rival_iou": rival_iou,
        **{f"H_{c}": H[c] for c in CONDITIONS},
        **{f"q_{k}": v for k, v in q.items()},
    }


def _record_quality(q: dict, i: int, step) -> None:
    for tag, res in (("c1", step.pair), ("c2", step.to_key)):
        if res is not None:
            q[f"{tag}_inliers"][i] = res.n_inliers
            q[f"{tag}_inlier_ratio"][i] = res.inlier_ratio
            q[f"{tag}_rms_px"][i] = res.rms_px
            q[f"{tag}_valid"][i] = res.frame_valid
    if step.to_key is not None:
        q["c2_fit_used"][i] = step.to_key.valid
        q["c2_correction_px"][i] = step.to_key.correction_px
    q["c3_anchored"][i] = step.anchored


def registration_errors(fe: dict, truth: dict) -> dict[str, np.ndarray]:
    """Corner error (px) of each condition's H_{0<-t} against the true one (RQ1 metric)."""
    n, size = len(fe["t"]), tuple(int(v) for v in fe["frame_size"])
    out = {}
    for c in ALL:
        err = np.full(n, np.nan)
        for i in range(n):
            Hc = np.eye(3) if c == "C0" else fe[f"H_{c}"][i]
            if np.isfinite(Hc[0, 0]):
                err[i] = corner_error(Hc, truth["H_ref"][i], size)
        out[c] = err
    return out


def registration_valid(fe: dict) -> dict[str, np.ndarray]:
    """Per condition, the frames whose registration passed its quality checks (proposal 5.3
    step 5), from the front end's quality signals. C0 has no registration (always valid). C1:
    the frame-to-frame fit (``registration.quality_valid``); C2: the frame -> keyframe
    registration (``registration.direct_valid``, which may pass a frame whose fit the chain did
    not use); C3: that registration and an anchored keyframe. Frame 0 is the reference (no fit,
    valid)."""
    if not has_quality(fe):
        raise ValueError(
            "this front end has no registration quality signals (cached before they were "
            "recorded): run it again without --reuse, or set tracking.kalman.split_on_invalid: "
            "false to map and bridge every frame as before"
        )
    n = len(fe["t"])
    c1 = np.asarray(fe["q_c1_valid"], float)[:n] != 0  # NaN (frame 0) != 0
    c2 = np.asarray(fe["q_c2_valid"], float)[:n] != 0
    anchored = np.isfinite(fe["H_C3"][:n, 0, 0])
    return {"C0": np.ones(n, bool), "C1": c1, "C2": c2, "C3": c2 & anchored}


def has_quality(fe: dict) -> bool:
    """Whether the front end recorded the registration quality signals (older caches did not)."""
    return "q_c1_valid" in fe and "q_c2_valid" in fe


def invalid_fractions(fe: dict) -> dict[str, float] | None:
    """Share of frames with invalid registration per condition C1-C3; None without signals."""
    if not has_quality(fe):
        return None
    valid = registration_valid(fe)
    return {c: round(float(1 - valid[c].mean()), 4) for c in CONDITIONS}


def split_masks(fe: dict, kcfg: dict) -> dict[str, np.ndarray] | None:
    """``registration_valid`` when ``kcfg["split_on_invalid"]`` is on, else None: every frame is
    mapped and bridged as before (also for configs written before the switch existed)."""
    return registration_valid(fe) if kcfg.get("split_on_invalid", False) else None


def measurements(
    fe: dict,
    truth: dict,
    source: str,
    valid: dict[str, np.ndarray] | None = None,
    how: str = DEFAULT,
) -> dict[str, np.ndarray]:
    """Ground point mapped into frame 0 (px_ref) by each condition; NaN where undefined, and
    where ``valid`` (``split_masks``) marks the condition's registration invalid. M-auto takes
    proxy ``how`` (``reference.ground_point``) of each box; M-GT the true ground point."""
    n = len(fe["t"])
    g = (
        np.array([ground_point(b, how) for b in fe["boxes"]])
        if source == "auto"
        else truth["ground_frame"][:n]
    )
    out = {"C0": g.astype(float).copy()}
    for c in CONDITIONS:
        Hc = fe[f"H_{c}"]
        out[c] = np.array(
            [to_reference(None if np.isnan(Hc[i, 0, 0]) else Hc[i], g[i]) for i in range(n)]
        )
    if valid is not None:
        for c, z in out.items():
            z[~valid[c]] = np.nan
    return out


def breaks_for(valid: dict[str, np.ndarray] | None, condition: str) -> np.ndarray | None:
    """Kalman ``breaks`` for one condition: split at every frame with invalid registration."""
    return None if valid is None else ~valid[condition]


# ---------------------------------------------------------------- back end


def params(kcfg: dict, q: float, r: float) -> KalmanParams:
    return KalmanParams(
        q=q,
        r=r,
        gate_chi2=kcfg["gate_chi2"],
        max_consecutive_rejects=kcfg["max_consecutive_rejects"],
        max_gap_s=kcfg["max_gap_s"],
        init_speed_std=kcfg["init_speed_std_px_s"],
    )


def to_world(G0_inv: np.ndarray, x: np.ndarray, px_per_m: float) -> tuple[np.ndarray, np.ndarray]:
    """States in px_ref -> world positions (m) and speeds (m/s); synthetic R = track plane."""
    pos = np.full((len(x), 2), np.nan)
    ok = np.all(np.isfinite(x[:, :2]), axis=1)
    if ok.any():
        pos[ok] = apply(G0_inv, x[ok, :2])
    vel = velocity_to(G0_inv, x[:, :2], x[:, 2:])
    return pos / px_per_m, np.linalg.norm(vel, axis=1) / px_per_m


def run_condition(t, z, kp: KalmanParams, G0_inv, px_per_m, breaks=None, cuts=None) -> dict:
    f = kalman_filter(t, z, kp, breaks=breaks, cuts=cuts)
    xs = rts_smooth(f, kp.q)
    raw_pos = np.full((len(t), 2), np.nan)
    ok = np.all(np.isfinite(z), axis=1)
    raw_pos[ok] = apply(G0_inv, z[ok]) / px_per_m
    out = {
        "filter": f,
        "x_f": f.x,
        "x_s": xs,
        "raw_pos": raw_pos,
        "raw_speed": speed_from_positions(t, raw_pos),
        "nis": innovation_nis(f, z, kp.r),
    }
    out["pos_f"], out["speed_f"] = to_world(G0_inv, f.x, px_per_m)
    out["speed_f"][f.status == INIT] = np.nan  # one measurement: velocity not yet observable
    out["pos_s"], out["speed_s"] = to_world(G0_inv, xs, px_per_m)
    return out


def _mean(x: np.ndarray, where: np.ndarray) -> float:
    v = x[where & np.isfinite(x)]
    return float(v.mean()) if len(v) else float("nan")


def stop_mask(t: np.ndarray, stops: list[dict]) -> np.ndarray:
    m = np.zeros(len(t), bool)
    for st in stops:
        m |= (t >= st["slow_s"][0]) & (t <= st["slow_s"][1])
    return m


def score(res: dict, truth: dict, t: np.ndarray, px_per_m: float) -> list[dict]:
    true_pos = truth["world"][: len(t)] / px_per_m
    true_speed = truth["speed_world"][: len(t)] / px_per_m
    in_stop = stop_mask(t, truth["stops"])
    rows = []
    for traj, pos, speed in (
        ("raw", res["raw_pos"], res["raw_speed"]),
        ("filtered", res["pos_f"], res["speed_f"]),
        ("smoothed", res["pos_s"], res["speed_s"]),
    ):
        pe = error_stats(position_error(pos, true_pos))
        se = error_stats(speed - true_speed)
        rows.append(
            {
                "trajectory": traj,
                "coverage": round(pe["coverage"], 4),
                "pos_median_m": pe["median"],
                "pos_rmse_m": pe["rmse"],
                "pos_p95_m": pe["p95"],
                "speed_median_err_ms": se["median"],
                "speed_rmse_ms": se["rmse"],
                "mean_speed_in_stops_ms": _mean(speed, in_stop),
                "mean_speed_moving_ms": _mean(speed, ~in_stop),
                "gated_frames": int((res["filter"].status == GATED).sum()),
                "segments": len(np.unique(res["filter"].segment[res["filter"].segment >= 0])),
            }
        )
    return rows


def tune_q(run, q_grid, score) -> tuple[float | None, float, list[tuple[float, float]]]:
    """The q of ``q_grid`` with the lowest finite ``score(run(q))`` (the first on a tie), its
    score, and every (q, score) tried (task C-3: the same search for synthetic and real shots).
    ``run(q)``: a run_condition result; ``score``: lower is better."""
    best, tried = None, []
    for q in q_grid:
        sc = float(score(run(q)))
        tried.append((q, sc))
        if np.isfinite(sc) and (best is None or sc < best[1]):
            best = (q, sc)
    return (None, float("nan"), tried) if best is None else (best[0], best[1], tried)


def tune(fe, truth, kcfg, r_by_source, px_per_m, how: str = DEFAULT) -> dict:
    """q per (source, condition): minimum RMS filtered speed error on the development shot
    (M-auto with ground-point proxy ``how``)."""
    t, G0_inv = fe["t"], np.linalg.inv(truth["G0"])
    true_speed = truth["speed_world"][: len(t)] / px_per_m
    valid = split_masks(fe, kcfg)
    chosen = {}
    for src in SOURCES:
        z_all = measurements(fe, truth, src, valid, how)
        for c in ALL:

            def run(q, c=c, src=src, z_all=z_all):
                kp = params(kcfg, q, r_by_source[src])
                return run_condition(t, z_all[c], kp, G0_inv, px_per_m, breaks_for(valid, c))

            q, rmse, _ = tune_q(
                run, kcfg["q_grid"], lambda res: error_stats(res["speed_f"] - true_speed)["rmse"]
            )
            chosen[f"{src}/{c}"] = {"q": q, "dev_speed_rmse_ms": round(rmse, 4)}
    return chosen


def tracker_jitter_r(fe: dict, truth: dict, how: str = DEFAULT) -> float:
    """Measurement variance from the jitter of the tracked box's ground point (proxy ``how``)
    about the true box's (robust, re-inits excluded)."""
    n = len(fe["t"])
    d = ground_points(fe["boxes"], how) - ground_points(truth["box"][:n], how)
    d = d[~fe["reinit"] & (np.arange(n) > 0) & np.all(np.isfinite(d), axis=1)]
    d = d - np.median(d, axis=0)  # a constant offset is bias, not noise
    sigma = 1.4826 * np.median(np.abs(d), axis=0)
    return float(np.mean(sigma**2))


# ---------------------------------------------------------------- tables


def tracker_table(fe: dict, truth: dict) -> pd.DataFrame:
    n = len(fe["t"])
    rows = []
    for i in range(n):
        b, g = fe["boxes"][i], truth["box"][i]
        rows.append(
            {
                "frame": i,
                "t_s": fe["t"][i],
                **dict(zip(("x", "y", "w", "h"), b, strict=True)),
                **{f"gt_{k}": v for k, v in zip(("x", "y", "w", "h"), g, strict=True)},
                "iou": _iou(b, g),
                "centre_err_px": float(np.linalg.norm(box_centre(b) - box_centre(g))),
                "tracker_ok": bool(fe["tracker_ok"][i]),
                "reinit": bool(fe["reinit"][i]),
            }
        )
    df = pd.DataFrame(rows)
    for k in ("raw_iou", "rival_iou", "reviewable"):  # absent from caches of older runs
        if k in fe:
            df[k] = fe[k]
    df["occluded_fraction"] = truth["occluded"][:n]
    return df


def trajectory_table(t, res: dict) -> pd.DataFrame:
    """Filtered + smoothed state (px_ref), world position / speed, status: the Stage D input."""
    f = res["filter"]
    df = pd.DataFrame(
        {
            "t_s": t,
            "status": [STATUS_NAMES[s] for s in f.status],
            "segment": f.segment,
            "valid": f.valid,
        }
    )
    for tag, x in (("f", res["x_f"]), ("s", res["x_s"])):
        df[[f"x_{tag}", f"y_{tag}", f"vx_{tag}", f"vy_{tag}"]] = x
    for tag in ("f", "s"):
        df[[f"world_x_{tag}_m", f"world_y_{tag}_m"]] = res[f"pos_{tag}"]
        df[f"speed_{tag}_ms"] = res[f"speed_{tag}"]
    df["nis"] = res["nis"]
    return df


def tracker_summary(fe: dict, truth: dict) -> dict:
    t = fe["t"]
    tt = tracker_table(fe, truth)
    minutes = (t[-1] - t[0] + 1 / fe["fps"]) / 60
    return {
        "reinits": int(fe["reinit"].sum()),
        "reinits_per_min": round(float(fe["reinit"].sum() / minutes), 2),
        "iou_mean": round(float(tt["iou"].mean()), 3),
        "centre_err_px_median": round(float(tt["centre_err_px"].median()), 2),
    }
