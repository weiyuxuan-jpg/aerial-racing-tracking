"""The whole pipeline on real footage (no ground truth): Stages A, C and D for one target car.

Front end (one pass): CSRT starts from a manual box at ``init_frame`` and runs on the
full-resolution frame; reviewer re-initialisations come from the config (``reinit_boxes``, each
counted). The dilated target box is masked out of Stage A, which gives H_{0<-t} for C1/C2/C3
(C0: identity) and the per-frame quality signals of Stage C (``stage_c.QUALITY``). A
``TrackMonitor`` raises suspicious tracker events per frame (``monitor.EVENT_KINDS``).

Two measurement sets come out of the same pass. Guarded (``boxes``): a frame on which CSRT reports
failure has no measurement, and the car is lost (no measurements until the next re-init box) once
CSRT has failed for ``lost_after_s`` or the box reaches the frame edge; CSRT keeps running after
that, but only as a shadow whose output is logged. Naive (``naive_boxes``): the synthetic-shot
front end without its oracle, i.e. every box CSRT calls a success is a measurement.

Back end: the box's ground point (``reference.ground_point``, box centre by default; ``how``
below; the front end and its monitor keep the box centre) is mapped into frame 0 by each
condition and filtered with Stage C's
constant-velocity Kalman filter + RTS smoother in px_ref (frame-0 pixels), split at frames with
invalid registration when ``tracking.kalman.split_on_invalid`` is on; Stage D's stop rule
runs on the speed in px_ref/s. Each stop candidate gets a background check: does the box inside
the candidate match the empty scene (the median of the same place outside the candidate, so
passing cars drop out), i.e. a tracker parked on scenery, or is something there that the empty
scene lacks (possibly a stopped car)?
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from aerialrace.config import merge_known
from aerialrace.events.stop_rule import Candidate, StopRuleParams, detect_stops
from aerialrace.pipeline.stage_c import (
    ALL,
    QUALITY,
    _record_quality,
    breaks_for,
    measurements,
    params,
    run_condition,
    split_masks,
    trajectory_table,
)
from aerialrace.pipeline.stage_d import TRAJECTORIES, speed_series
from aerialrace.race_area import in_zones
from aerialrace.reference.ground_point import DEFAULT, box_centre, ground_point, to_reference
from aerialrace.reference.local import (
    SizeParams,
    in_car_sizes,
    local_raw_speed,
    size_track,
    sound_steps,
    step_homographies,
    zoom_at,
)
from aerialrace.registration.chains import CONDITIONS, ChainedRegistrar
from aerialrace.runinfo import note_input
from aerialrace.shots import OverlayMask, segment_index
from aerialrace.tracking.guided import GuidedTracker, GuideParams
from aerialrace.tracking.kalman import (
    INIT,
    STATUS_NAMES,
    KalmanParams,
    innovation_nis,
    kalman_filter,
    rts_smooth,
)
from aerialrace.tracking.monitor import (
    EVENT_KINDS,
    HARD,
    SIGNALS,
    MonitorParams,
    TrackMonitor,
    at_border,
)
from aerialrace.tracking.reacquire import ReacquireParams, Reacquirer
from aerialrace.tracking.tracker import car_mask
from aerialrace.video import iter_frames

WAITING, TRACKING, LOST = 0, 1, 2
STATE_NAMES = {WAITING: "waiting", TRACKING: "tracking", LOST: "lost"}


# ---------------------------------------------------------------- front end


def run_real_front_end(
    frames: Iterable[tuple[int, float, np.ndarray]],
    n: int,
    fps: float,
    target: dict,
    reg: dict,
    monitor: MonitorParams,
    gate: KalmanParams,
    stop_on_event: bool = False,
    desc: str | None = None,
    progress: bool = True,
    guide: GuideParams | None = None,
    reacquire: ReacquireParams | None = None,
) -> dict:
    """One pass over ``frames`` ((index, timestamp s, BGR) for indices 0..n-1).

    ``target``: ``init_frame``, ``init_box`` (x, y, w, h), ``reinit_boxes`` {frame: box} and
    optionally ``overlay_boxes`` [(x, y, w, h), ...]: static broadcast graphics (logos, clocks)
    that are masked out of Stage A together with the target, since they would vote for "no
    camera motion" (proposal 5.3 step 1), and painted out of CSRT's input; and ``hidden_spans``
    [(first, last), ...]: frames in which a reviewer saw that the target is not visible (behind
    vegetation, under trees). There the car is lost and nothing is measured, even if CSRT claims
    success on whatever covers it; a later re-init box resumes tracking.
    Task A-2 (configs/splits.yaml): ``segments`` [(first, last), ...] are the shot's single
    continuous shots (None = all frames are one). Stage A starts again from each segment's first
    frame, which is that segment's reference (H_{0<-t} then means H_{first<-t});
    the track ends at a cut and at frames outside every segment (lost reason ``shot_cut``),
    the monitor and the re-acquisition start afresh, and only a reviewer's box inside the new
    segment (``init_frame`` or ``reinit_boxes``) resumes tracking. ``shot_segment`` in the result
    numbers the segment of each frame (-1 outside). ``overlay_mask``: the shot's
    ``OverlayMask.spec()``, masked out of Stage A only (``overlay_boxes`` also go to CSRT,
    the monitor and the re-acquisition).
    ``gate``: Kalman parameters of the online gate (the back end's C2 filter).
    ``guide``: how the background motion guides CSRT (``tracking.guided``; default
    ``GuideParams()``: overlays painted out, no rescaling). Automatic restarts are in
    ``auto_reinit``, apart from ``reinit``.
    A hard monitor flag (``monitor.HARD``) ends the track like a hidden span; for ``parked`` and
    ``occluded`` the measurements from the flag's onset on are withdrawn (the lost frame is the
    onset, ``lost_detected_frames`` the frame the flag fired).
    ``reacquire``: after a loss whose reason is in ``reacquire.after``, look for the car and
    resume by itself (``tracking.reacquire``; None or ``enabled: false`` = wait for a reviewer).
    A box that jumps to the frame edge (``at_border`` and ``jump`` on one frame) counts as
    ``csrt_fail`` here: the car did not drive out of the view.
    A resume back-fills the confirming probe's boxes as measurements; each one is counted in
    ``reacquired`` (True at its first measured frame) and listed in ``reacquired_frames``,
    ``reacquired_detected`` (the frame of the decision) and ``reacquired_sources``.
    ``stop_on_event``: end the pass at the first flagged frame while tracking (for review);
    arrays are then truncated to the frames processed and ``stopped_at`` is that frame.
    """
    overlays = [tuple(float(v) for v in b) for b in target.get("overlay_boxes") or []]
    shot_overlay = OverlayMask.from_spec(target.get("overlay_mask"))
    seg_of = segment_index(target.get("segments"), n)
    tracker = GuidedTracker(guide or GuideParams(), overlays)
    chain = ChainedRegistrar(reg, fps)
    dil = reg["car_mask_dilation_px"]
    init_frame, reinit_at = int(target["init_frame"]), dict(target.get("reinit_boxes") or {})
    if 0 <= init_frame < n and seg_of[init_frame] < 0:
        raise ValueError(f"init_frame {init_frame} is outside every segment (task A-2)")
    hidden = np.zeros(n, bool)
    for a, b in target.get("hidden_spans") or []:
        hidden[int(a) : int(b) + 1] = True
    t = np.full(n, np.nan)
    boxes = np.full((n, 4), np.nan)  # guarded measurement; NaN = none
    naive = np.full((n, 4), np.nan)  # every box CSRT calls a success
    csrt = np.full((n, 4), np.nan)  # CSRT's own output (rescaled on restarts), also on failures
    ok_flags, reinit, auto = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    reacq, resumed = np.zeros(n, bool), []  # automatic resumes: (first frame, decided, source)
    state = np.full(n, WAITING, np.int8)
    flags = {k: np.zeros(n, bool) for k in (*EVENT_KINDS, "lost")}
    sig = {k: np.full(n, np.nan) for k in SIGNALS}
    H = {c: np.full((n, 3, 3), np.nan) for c in CONDITIONS}
    q = {k: np.full(n, np.nan) for k in QUALITY}
    anchor = {k: np.full(n, np.nan) for k in ("rms_px", "inlier_ratio")}  # C3 keyframe -> frame 0
    mon, st, size, done, stopped, lost_at = None, WAITING, None, 0, -1, []
    static, started, finder = None, 0, None
    for i, ts, frame in tqdm(frames, total=n, desc=desc, unit="frame", disable=not progress):
        if i >= n:
            break
        t[i], size = ts, (frame.shape[1], frame.shape[0])
        new_shot = seg_of[i] >= 0 and (i == 0 or seg_of[i] != seg_of[i - 1])
        if seg_of[i] < 0 or (new_shot and i > 0):  # a cut: nothing carries over (task A-2)
            if st == TRACKING:
                lost_at.append((i, "shot_cut", i))
            st, mon, finder = WAITING, None, None
        if seg_of[i] < 0:  # outside every segment: no registration, no tracking
            state[i], done = st, i + 1
            continue
        mon = mon or TrackMonitor(monitor, gate, size, overlays)
        if reacquire is not None and reacquire.enabled and finder is None:
            finder = Reacquirer(reacquire, size, fps, overlays)
        box, ok, fresh, was = None, False, False, st
        if i == init_frame or (i > init_frame and i in reinit_at):
            box = tuple(float(v) for v in target["init_box"]) if i == init_frame else reinit_at[i]
            (tracker.init if i == init_frame else tracker.reinit)(frame, box)
            st, ok, fresh, reinit[i], started = TRACKING, True, True, i != init_frame, i
            if finder is not None:
                finder.cancel(reviewer=True)
        elif st != WAITING:  # after a loss CSRT keeps running as a shadow
            ok, box = tracker.update(frame)

        mask = car_mask(frame.shape, box, dil)  # CSRT's guess also on failed / shadow frames
        if static is None and (overlays or shot_overlay is not None):
            static = overlay_mask(frame.shape, overlays)
            if shot_overlay is not None:
                static = cv2.bitwise_and(static, shot_overlay.array(size))
        if static is not None:
            mask = static if mask is None else cv2.bitwise_and(mask, static)
        step = chain.start(frame, mask) if new_shot else chain.step(frame, mask)
        for c in CONDITIONS:
            if step.H[c] is not None:
                H[c][i] = step.H[c]
        _record_quality(q, i, step)
        if step.anchor is not None:
            anchor["rms_px"][i], anchor["inlier_ratio"][i] = (
                step.anchor.rms_px,
                step.anchor.inlier_ratio,
            )
        moved = None  # background motion H_{t<-t-1}
        if step.pair is not None and step.pair.fit_ok:
            moved = np.linalg.inv(step.pair.H)
        if box is not None and not fresh:
            box, restarted = tracker.follow(frame, moved, ok, box)
            auto[i] = restarted and st == TRACKING
        if box is not None:
            csrt[i] = box

        if box is not None:  # the monitor's own geometry: always the box centre
            p_ref = to_reference(step.H["C2"], box_centre(box))
            if fresh:
                mon.reset(frame, box, ts, p_ref)
            else:
                f, v = mon.check(ts, frame, ok, box, p_ref, moved)
                for k in flags:
                    flags[k][i] = f[k]
                for k in sig:
                    sig[k][i] = v[k]
                if st == TRACKING and f["lost"]:  # left the view, failed too long, lock-on
                    st, why = LOST, next((k for k in HARD if f[k]), "csrt_fail")
                    first = i
                    if why in ("parked", "occluded"):  # withdraw the frames since the onset
                        first = max(started + 1, int(np.searchsorted(t[: i + 1], mon.onset)))
                        boxes[first:i] = np.nan
                        state[first:i] = LOST
                    lost_at.append((first, why, i))
            if st == TRACKING and hidden[i] and not fresh:  # reviewer: the target is not visible
                st = LOST
                lost_at.append((i, "hidden", i))
            if ok:
                naive[i] = box
                if st == TRACKING:
                    boxes[i] = box
        if finder is not None and st != WAITING:
            finder.observe(i, ts, frame, moved, boxes[i] if st == TRACKING else None)
            if lost_at and lost_at[-1][2] == i:
                why = lost_at[-1][1]
                if why == "at_border" and flags["jump"][i]:  # the box jumped to the edge: CSRT
                    why = "csrt_fail"  # lost the car, the car did not drive out of the view
                if why in finder.p.after:
                    finder.lose(i, ts, lost_at[-1][0], mon.recent)
            if st == LOST and hidden[i]:  # a reviewer says the car is not visible: wait
                finder.drop_probes()
            elif st == LOST:
                res = finder.step(i, ts, frame, moved)
                if res is not None:  # resume: the confirming probe's boxes become measurements
                    for f, b in zip(res.frames, res.boxes, strict=True):
                        boxes[f], state[f] = b, TRACKING
                    box = res.boxes[-1]
                    tracker.init(frame, box)
                    csrt[i] = box
                    p_ref = to_reference(step.H["C2"], box_centre(box))
                    mon.reset(frame, box, ts, p_ref, [(t[f], v) for f, v in res.speeds])
                    st, started, reacq[res.frames[0]] = TRACKING, i, True
                    resumed.append((res.frames[0], i, res.source))
        ok_flags[i], state[i] = ok, st
        done = i + 1
        if stop_on_event and was == TRACKING and not fresh:
            if any(flags[k][i] for k in EVENT_KINDS):
                stopped = i
                break

    sl = slice(0, done)
    return {
        "t": t[sl],
        "fps": fps,
        "frame_size": np.array(size),
        "boxes": boxes[sl],
        "naive_boxes": naive[sl],
        "csrt_boxes": csrt[sl],
        "tracker_ok": ok_flags[sl],
        "reinit": reinit[sl],
        "auto_reinit": auto[sl],
        "reacquired": reacq[sl],
        "reacquired_frames": np.array([f for f, _, _ in resumed], int),
        "reacquired_detected": np.array([d for _, d, _ in resumed], int),
        "reacquired_sources": np.array([s for _, _, s in resumed], str),
        "state": state[sl],
        "init_frame": init_frame,
        "stopped_at": stopped,
        "lost_frames": np.array([f for f, _, _ in lost_at], int),
        "lost_reasons": np.array([r for _, r, _ in lost_at], str),
        "lost_detected_frames": np.array([d for _, _, d in lost_at], int),
        "shot_segment": seg_of[sl],
        **{f"flag_{k}": v[sl] for k, v in flags.items()},
        **{f"sig_{k}": v[sl] for k, v in sig.items()},
        **{f"H_{c}": H[c][sl] for c in CONDITIONS},
        **{f"q_{k}": v[sl] for k, v in q.items()},
        **{f"anchor_{k}": v[sl] for k, v in anchor.items()},
    }


def cut_frames(fe: dict) -> np.ndarray | None:
    """Frames across which nothing may carry over (task A-2): the first frame of every segment
    after the first one, and frames outside every segment. None for a front end without cuts
    (one segment from frame 0, or one made before segments existed)."""
    seg = fe.get("shot_segment")
    if seg is None:
        return None
    seg = np.asarray(seg)
    cuts = (seg < 0) | np.r_[False, seg[1:] != seg[:-1]]
    return cuts if cuts.any() else None


def segment_slices(fe: dict) -> list[slice]:
    """Frame ranges of the front end's segments (task A-2); the whole run if it has none."""
    seg = fe.get("shot_segment")
    if seg is None:
        return [slice(0, len(fe["t"]))]
    seg = np.asarray(seg)
    out = []
    for k in np.unique(seg[seg >= 0]):
        idx = np.flatnonzero(seg == k)
        out.append(slice(int(idx[0]), int(idx[-1]) + 1))
    return out


def shot_tracker_settings(rc: dict, shot: dict, name: str) -> tuple[dict, dict]:
    """``real.monitor`` and ``real.reacquire`` with the shot's own ``monitor`` / ``reacquire``
    entries merged over them (task C-6: thresholds in car sizes, set on full-size cars, may not
    suit karts). An unknown key is an error. Without entries: the global settings unchanged."""
    where = f"real_shots.{name}"
    mon = merge_known(
        rc["monitor"], shot.get("monitor"), MonitorParams.__dataclass_fields__, f"{where}.monitor"
    )
    base = rc.get("reacquire") or {"enabled": False}
    reacq = merge_known(
        base, shot.get("reacquire"), ReacquireParams.__dataclass_fields__, f"{where}.reacquire"
    )
    return mon, reacq


def overlay_mask(shape, boxes) -> np.ndarray:
    """Background mask (255) with static overlay boxes zeroed."""
    h, w = shape[:2]
    m = np.full((h, w), 255, np.uint8)
    for x, y, bw, bh in boxes:
        x0, y0 = max(0, int(x)), max(0, int(y))
        m[y0 : min(h, int(y + bh)), x0 : min(w, int(x + bw))] = 0
    return m


def load_front_end(path: Path) -> dict:
    note_input(path)
    with np.load(path) as d:
        fe = {k: d[k] for k in d.files}
    for k in ("fps", "init_frame", "stopped_at"):
        fe[k] = fe[k].item()
    return fe


# ---------------------------------------------------------------- back end


def scaled_kalman(
    tuning: dict,
    car_length_px: float,
    synthetic_car_length_px: float,
    q_from: dict[str, str] | None = None,
) -> tuple[float, dict[str, float], float]:
    """R and q per condition (M-auto) from Stage C tuning, times k^2 with k the ratio of car
    lengths in px_ref: the same acceleration intensity and jitter relative to the car.

    ``q_from`` {condition: other}: use another condition's tuned q (e.g. C0 from C2)."""
    k2 = (car_length_px / synthetic_car_length_px) ** 2
    r = tuning["r_px2"]["auto"] * k2
    src = {c: (q_from or {}).get(c, c) for c in ALL}
    return r, {c: tuning["q"][f"auto/{src[c]}"]["q"] * k2 for c in ALL}, k2


def kalman_overrides(rc: dict) -> dict:
    """Real-data Kalman parameters (tasks C-2, C-3), in car sizes (sqrt(w h) of the target box)
    so that they carry over between shots: R from repeated annotations
    (``real.kalman.r_from_annotation``: a YAML with ``r_cs2``, scripts/annotation_jitter.py) and
    q per condition tuned on real development shots (``real.kalman.tuned``: a YAML with
    ``q_cs``, scripts/tune_real_kalman.py). Unset: None, and the synthetic tuning scaled by the
    car length (``scaled_kalman``) stays in use."""
    import yaml

    from aerialrace.config import resolve
    from aerialrace.runinfo import note_input

    kc = rc["kalman"]
    synthetic = "synthetic Stage C tuning x k^2"
    out = {"r_cs2": None, "q_cs": None, "sources": {"r": synthetic, "q": synthetic}}
    for key, field, what in (("r_from_annotation", "r_cs2", "r"), ("tuned", "q_cs", "q")):
        if not kc.get(key):
            continue
        path = resolve(kc[key])
        note_input(path)
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if doc.get(field) is None:
            raise ValueError(f"real.kalman.{key}: {path} has no {field}")
        out[field] = doc[field]
        out["sources"][what] = f"{kc[key]} ({doc.get('source', 'no source recorded')})"
    return out


def apply_overrides(r: float, qs: dict[str, float], size_px: float, ov: dict):
    """R (px^2) and q (px^2/s^3) with the car-size values of ``kalman_overrides`` where set,
    converted with the car's size here (``size_px`` = sqrt(w h) of the initial box)."""
    s2 = size_px**2
    if ov["r_cs2"] is not None:
        r = float(ov["r_cs2"]) * s2
    if ov["q_cs"] is not None:
        qs = {c: float(ov["q_cs"].get(c, ov["q_cs"].get("C2"))) * s2 for c in qs}
    return r, qs


def condition_results(
    fe: dict,
    kcfg: dict,
    r: float,
    qs: dict[str, float],
    naive: bool = False,
    how: str = DEFAULT,
) -> dict[str, dict]:
    """Kalman + RTS per condition in px_ref (positions px_ref, speeds px_ref/s) of each box's
    ground point (proxy ``how``, ``reference.ground_point``).

    ``naive``: measure every box CSRT calls a success (the unguarded pipeline). With
    ``kcfg["split_on_invalid"]`` both pipelines drop frames with invalid registration and split
    there (``stage_c.split_masks``); the guards concern the tracker, not the registration.
    Nothing is filtered or smoothed across a cut between segments (``cut_frames``)."""
    valid = split_masks(fe, kcfg)
    src = fe | {"boxes": fe["naive_boxes"]} if naive else fe
    z_all = measurements(src, None, "auto", valid, how)
    cuts = cut_frames(fe)
    out = {}
    for c in ALL:
        kp = params(kcfg, qs[c], r)
        res = run_condition(fe["t"], z_all[c], kp, np.eye(3), 1.0, breaks_for(valid, c), cuts)
        out[c] = res | {"z": z_all[c]}
    return out


def trajectory_px(t: np.ndarray, res: dict) -> pd.DataFrame:
    """Stage C's trajectory table in px_ref units (Stage D input), plus the raw measurement."""
    df = trajectory_table(t, res)
    df = df.drop(columns=[c for c in df.columns if c.startswith("world_")])
    df = df.rename(columns={"speed_f_ms": "speed_f_px_s", "speed_s_ms": "speed_s_px_s"})
    df["z_x"], df["z_y"] = res["z"][:, 0], res["z"][:, 1]
    df["raw_speed_px_s"] = res["raw_speed"]
    return df


def stop_candidates(
    df: pd.DataFrame, p: StopRuleParams, in_zone: np.ndarray | None = None
) -> dict[str, list[Candidate]]:
    """Stage D's rule on the filtered and the smoothed speed of one trajectory table; no
    candidate starts while the car is in a stop-exclusion zone (``in_zone``, task D-1)."""
    return {
        traj: detect_stops(*speed_series(df, tag), p, in_zone) for traj, tag in TRAJECTORIES.items()
    }


def zone_frames(res: dict[str, dict], zones) -> np.ndarray | None:
    """Per frame: is the car inside a stop-exclusion zone (task D-1)? Tested on the RTS-smoothed
    C2 position in frame-0 px (C1 where C2 has none), the same for every condition: where the car
    is does not depend on the condition being scored. None without zones."""
    if not zones:
        return None
    pos = res["C2"]["x_s"][:, :2].copy()
    gap = ~np.all(np.isfinite(pos), axis=1)
    pos[gap] = res["C1"]["x_s"][gap, :2]
    return in_zones(zones, pos)


LOCAL = ("C0", "C1", "C2")  # local reference: no compensation, frame-to-frame, keyframe steps


def local_kalman(
    tuning: dict, synthetic_car_size_px: float, q_from: dict[str, str] | None = None
) -> tuple[float, dict[str, float]]:
    """R (car sizes^2) and q (car sizes^2/s^3) per condition for the local reference: Stage C's
    tuning divided by the synthetic dev car's size^2, i.e. the same jitter and acceleration
    relative to the car as ``scaled_kalman`` uses in frame 0."""
    s2 = synthetic_car_size_px**2
    src = {c: (q_from or {}).get(c, c) for c in ALL}
    return tuning["r_px2"]["auto"] / s2, {c: tuning["q"][f"auto/{src[c]}"]["q"] / s2 for c in ALL}


def local_size(fe: dict, steps: np.ndarray, sp: SizeParams, naive: bool = False):
    """Car size per frame (px of that frame, ``size_track``) from the measured boxes, the
    reviewer's (re-)init boxes and the zoom of the frame-to-frame registration at the car.

    Returns (size, log-std, box size sqrt(w h) per measured frame, log zoom per step)."""
    boxes = fe["naive_boxes"] if naive else fe["boxes"]
    n = len(fe["t"])
    obs = np.sqrt(boxes[:, 2] * boxes[:, 3])
    strong = fe["reinit"].copy()
    if 0 <= fe["init_frame"] < n:
        strong[fe["init_frame"]] = True
    std = np.where(strong, sp.reinit_box_std, sp.box_std)
    # zoom at the car: the measured box centre, else CSRT's own box, else the frame centre
    pts = np.array([box_centre(b) for b in boxes])
    csrt = np.array([box_centre(b) for b in fe["csrt_boxes"]])
    pts = np.where(np.isfinite(pts), pts, csrt)
    pts = np.where(np.isfinite(pts), pts, np.asarray(fe["frame_size"], float) / 2)
    log_zoom = zoom_at(steps, pts)
    size, log_std = np.full(n, np.nan), np.full(n, np.nan)
    for sl in segment_slices(fe):  # the size track does not cross a cut either (task A-2)
        size[sl], log_std[sl] = size_track(log_zoom[sl], obs[sl], std[sl], sp)
    return size, log_std, obs, log_zoom


def local_results(
    fe: dict,
    kcfg: dict,
    r: float,
    qs: dict[str, float],
    lcfg: dict,
    naive: bool = False,
    how: str = DEFAULT,
) -> dict[str, dict]:
    """Kalman + RTS per condition with each frame as its own reference (positions and speeds in
    car sizes, ``reference.local``) of each box's ground point (proxy ``how``). ``r``, ``qs``
    from ``local_kalman``; ``lcfg`` = config ``real.local``.

    C0 has no camera compensation (identity steps), C1 steps through the frame-to-frame fit and
    C2 through the frame-to-keyframe registrations (H_{t<-k}^-1 . H_{k<-t-1}). All three use the
    same car-size track and step validity (the C1 fit's inlier ratio; C2 falls back to C1's step
    where its own registration fails).

    ``restart_at_reinit`` (default true): a reviewer's re-init box replaces the tracker's drifted
    box, so the jump between them is a correction, not motion; the track restarts there (the
    car-size track carries on). So it does at an automatic resume (``reacquired``): the car's
    position after a loss is a new estimate, not a continuation. No step crosses a cut
    between segments (``cut_frames``): there the tracks and the car-size track restart."""
    t = fe["t"]
    n = len(t)
    min_ratio = lcfg["min_step_inlier_ratio"]
    c1 = sound_steps(step_homographies(fe["H_C1"]), fe["q_c1_inlier_ratio"], min_ratio)
    cuts = cut_frames(fe)
    if cuts is not None:  # H_C1 restarts at each segment: the step into its first frame is void
        c1[cuts] = np.nan
    sp = SizeParams.from_config(lcfg.get("size"))
    size, log_std, box_size, log_zoom = local_size(fe, c1, sp, naive)
    eye = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    eye[~np.all(np.isfinite(c1), axis=(1, 2))] = np.nan  # the same frames as C1 count as sound
    eye[0] = np.nan
    steps = {
        "C0": eye,
        "C1": c1,
        "C2": np.where(np.isfinite(c1), step_homographies(fe["H_C2"]), np.nan),
    }
    if lcfg.get("restart_at_reinit", True):
        restart = fe["reinit"] | fe.get("reacquired", np.zeros(n, bool))
        for c in steps:
            steps[c][restart] = np.nan
    boxes = fe["naive_boxes"] if naive else fe["boxes"]
    g = np.array([ground_point(b, how) for b in boxes])
    z = g / size[:, None]
    out = {}
    for c in LOCAL:
        kp = replace(params(kcfg, qs[c], r), init_speed_std=lcfg["init_speed_std_cs_s"])
        su = in_car_sizes(steps[c], size)
        f = kalman_filter(t, z, kp, steps=su)
        xs = rts_smooth(f, kp.q)
        speed_f = np.hypot(f.x[:, 2], f.x[:, 3])
        speed_f[f.status == INIT] = np.nan  # one measurement: velocity not yet observable
        out[c] = {
            "filter": f,
            "x_f": f.x,
            "x_s": xs,
            "z": z,
            "size_px": size,
            "size_log_std": log_std,
            "box_size_px": box_size,
            "log_zoom": log_zoom,
            "speed_f": speed_f,
            "speed_s": np.hypot(xs[:, 2], xs[:, 3]),
            "raw_speed": local_raw_speed(t, g, steps[c], size),
            "nis": innovation_nis(f, z, kp.r),
            "pos_px_s": xs[:, :2] * size[:, None],  # smoothed ground point, frame t's px
        }
    return out


def trajectory_local(t: np.ndarray, res: dict, car_size_m: float) -> pd.DataFrame:
    """Local-reference trajectory table: state in car sizes in frame t's axes (x, y, vx, vy),
    speeds in car sizes / s and ~m/s, the car-size track and the raw measurement (Stage D input:
    ``speed_series`` reads vx_*, vy_*, status and valid)."""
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
        df[f"speed_{tag}_cs_s"] = res[f"speed_{tag}"]
        df[f"speed_{tag}_ms"] = res[f"speed_{tag}"] * car_size_m
    df["raw_speed_cs_s"] = res["raw_speed"]
    df["size_px"] = res["size_px"]
    df["size_log_std"] = res["size_log_std"]
    df["box_size_px"] = res["box_size_px"]
    df["gx_px"], df["gy_px"] = res["pos_px_s"][:, 0], res["pos_px_s"][:, 1]
    df["z_x"], df["z_y"] = res["z"][:, 0], res["z"][:, 1]
    df["nis"] = res["nis"]
    return df


def robust_r(z: np.ndarray, x_s: np.ndarray) -> float:
    """Measurement variance implied by the residuals z - smoothed position (MAD, per axis)."""
    d = z - x_s[:, :2]
    d = d[np.all(np.isfinite(d), axis=1)]
    if len(d) < 3:
        return math.nan
    sigma = 1.4826 * np.median(np.abs(d - np.median(d, axis=0)), axis=0)
    return float(np.mean(sigma**2))


# ---------------------------------------------------------------- stop-candidate guard


def patch_ncc(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None = None) -> float:
    """Zero-mean normalised cross-correlation of two equal-size grey patches (NaN if flat)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.ones(a.shape, bool) if valid is None else np.asarray(valid, bool)
    if m.sum() < 4:
        return math.nan
    x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
    den = math.sqrt(float(x @ x) * float(y @ y))
    return float(x @ y / den) if den > 1e-9 else math.nan


def grab_patch(gray: np.ndarray, M: np.ndarray, size: tuple[int, int]):
    """Patch of ``size`` (w, h) whose px map into ``gray`` through ``M``; and where it is inside."""
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP  # M maps patch px -> image px
    patch = cv2.warpPerspective(gray, M, size, flags=flags)
    ones = np.ones(gray.shape[:2], np.uint8)
    inside = cv2.warpPerspective(ones, M, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    return patch.astype(np.float32), inside > 0


def median_background(patches, insides, min_inside: float = 0.95) -> tuple[np.ndarray | None, int]:
    """Per-pixel median of the patches that are (almost) fully inside their frame.

    Passing cars cover any one spot only briefly, so the median over well-spread frames is the
    empty scene. Returns (median or None, number of patches used)."""
    use = [p for p, m in zip(patches, insides, strict=True) if m.mean() >= min_inside]
    if not use:
        return None, 0
    return np.median(np.stack(use), axis=0), len(use)


def candidate_cues(
    cand: Candidate,
    boxes: np.ndarray,
    appearance: np.ndarray,
    frame_size: tuple[int, int],
    edge_margin_px: float,
    head_frames: int,
) -> dict[str, float]:
    """Front-end cues for one stop candidate (no video needed).

    edge_at_start  fraction of the first ``head_frames`` measured frames whose box touches the
                   frame edge: the car left the view as the "stop" began
    appearance     median colour-histogram distance of the box from the (re-)init box inside the
                   candidate (``TrackMonitor``): high = the box no longer shows the target
    """
    span = np.arange(cand.start_idx, cand.end_idx + 1)
    span = span[np.all(np.isfinite(boxes[span]), axis=1)]
    head = span[:head_frames]
    edge = [at_border(boxes[i], frame_size, edge_margin_px) for i in head]
    app = appearance[span]
    app = app[np.isfinite(app)]
    return {
        "edge_at_start": float(np.mean(edge)) if len(edge) else math.nan,
        "appearance": float(np.median(app)) if len(app) else math.nan,
    }


def verdict(cues: dict, ncc: float, min_ncc: float, max_appearance: float) -> str:
    """Apparent cause of a stop candidate, from the cues and the background NCC."""
    if cues["edge_at_start"] >= 0.5:
        return "car left the view: CSRT kept a box at the frame edge and called it a success"
    if ncc >= min_ncc:
        return "static scenery: the box matches the empty scene (tracker parked on it)"
    if cues["appearance"] > max_appearance:
        return "the box no longer shows the target's colours: tracker lost the car"
    if np.isfinite(ncc):
        return "review: something is in the box that the empty scene lacks (possible stop)"
    return "unknown: no empty-scene view of that place, colours still car-like"


def check_candidates(
    items,
    fe: dict,
    video: str | Path,
    guard: dict,
    monitor: MonitorParams,
    chain: str = "C2",
    max_chain_frames: int | None = None,
) -> list[dict]:
    """Is each stop candidate a stopped car, or a tracker parked on scenery or the frame edge?

    ``items``: [(Candidate, boxes)], boxes = the measurements that produced it. Besides the
    front-end cues (``candidate_cues``), the box at up to ``check_frames`` frames inside the
    candidate (on a ``sample_s`` grid) is compared (NCC) with the median of the same scene, via
    C2's homographies (H_{0<-t}), in grid frames at least ``margin_s`` outside the candidate. A
    stopped car is absent from that median; a box on scenery matches it. One pass over the video.
    Only frames of the candidate's own segment count (task A-2: no homography spans a cut).

    ``chain``, ``max_chain_frames``: map the box through another condition's chain (local
    reference: "C1", whose steps stay exact) and only into frames at most this far away.
    """
    t, H = fe["t"], fe[f"H_{chain}"]
    size_wh = tuple(int(v) for v in fe["frame_size"])
    n, fps = len(t), 1.0 / np.median(np.diff(t))
    grid = np.arange(0, n, max(1, round(guard["sample_s"] * fps)))
    margin = round(guard["margin_s"] * fps)
    seg = np.asarray(fe.get("shot_segment", np.zeros(n, int)))
    tasks: dict[int, list] = {}  # frame -> [(item, check frame, role, M, size)]
    plans = []
    for k, (cand, boxes) in enumerate(items):
        cues = candidate_cues(
            cand, boxes, fe["sig_appearance"], size_wh, monitor.border_margin_px, margin
        )
        inside = grid[(grid >= cand.start_idx) & (grid <= cand.end_idx)]
        inside = inside[np.all(np.isfinite(boxes[inside]), axis=1)]
        inside = inside[
            [not at_border(boxes[j], size_wh, monitor.border_margin_px) for j in inside]
        ]
        if len(inside) > guard["check_frames"]:
            pick = np.linspace(0, len(inside) - 1, guard["check_frames"]).round().astype(int)
            inside = inside[pick]
        outside = grid[(grid < cand.start_idx - margin) | (grid > cand.end_idx + margin)]
        outside = outside[seg[outside] == seg[cand.start_idx]]
        plans.append((inside, cues))
        for j in inside:
            x, y, w, h = boxes[j]
            size = (max(int(round(w)), 2), max(int(round(h)), 2))
            T = np.array([[1.0, 0, x], [0, 1.0, y], [0, 0, 1]])  # patch px -> frame-j px
            tasks.setdefault(int(j), []).append((k, int(j), "now", T, size))
            for b in outside:
                if max_chain_frames is not None and abs(int(b) - int(j)) > max_chain_frames:
                    continue
                M = np.linalg.inv(H[b]) @ H[j] @ T  # patch px -> frame-b px
                tasks.setdefault(int(b), []).append((k, int(j), "bg", M, size))
    got: dict[tuple, list] = {}
    if tasks:
        for i, _, frame in iter_frames(video, stop=max(tasks) + 1):
            if i in tasks:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                for k, j, role, M, size in tasks[i]:
                    got.setdefault((k, j, role), []).append(grab_patch(gray, M, size))
    out = []
    for k, (inside, cues) in enumerate(plans):
        scores, used = [], []
        for j in inside:
            now, in_now = got[(k, int(j), "now")][0]
            pairs = got.get((k, int(j), "bg"), [])
            bg, m = median_background([a for a, _ in pairs], [b for _, b in pairs])
            if bg is not None and m >= 3:
                scores.append(patch_ncc(now, bg, in_now))
                used.append(m)
        ncc = float(np.nanmedian(scores)) if scores and np.isfinite(scores).any() else math.nan
        out.append(
            {
                "edge_at_start": r3(cues["edge_at_start"]),
                "appearance_median": r3(cues["appearance"]),
                "frames_checked": [int(j) for j in inside],
                "background_frames": int(np.median(used)) if used else 0,
                "background_ncc": r3(ncc),
                "ncc_per_frame": [r3(x) for x in scores],
                "verdict": verdict(
                    cues, ncc, guard["min_background_ncc"], monitor.max_appearance_dist
                ),
            }
        )
    return out


def r3(x) -> float | None:
    return round(float(x), 3) if x is not None and np.isfinite(x) else None
