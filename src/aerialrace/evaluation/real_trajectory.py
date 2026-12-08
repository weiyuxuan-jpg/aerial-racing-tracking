"""RQ2 on real footage against tyre-contact ground truth (task C-4; proposal 7.1, Eq. 7).

On each reviewed keyframe t with all four tyre points of the target car:
    g*_t = the tyre-contact centroid (frame t px),   p*_t = G_{R<-t} g*_t,
with G_{R<-t} fitted on that keyframe's estimation landmarks (task A-3; G = I on R itself). The
pipeline's estimate is p^R_t = H_{R<-r} p_t, p_t the trajectory in the registration reference
r (frame-0 px: the raw measurement, the filtered or the smoothed state), so

- position error e_t = ||p^R_t - p*_t|| (px of R; car sizes = / sqrt(w h) of the initial box);
- speed error: the reference speed between two consecutive annotated keyframes is the chord
  |p*_{k2} - p*_{k1}| / (t2 - t1), only a mean over ~2 s; the estimate is the same chord of the
  trajectory, so both measure the same thing;
- M-GT (registration only): ||H_{R<-r} H^_{r<-t} g*_t - p*_t||, the annotated ground point carried
  by each condition's registration, without the tracker;
- ground-point proxies (task B-2, real half): ||G_{R<-t} proxy(box_t) - p*_t|| for the box
  centre, bottom-centre and lower centre of the tracked box, with the car's heading in the image
  (from the neighbouring p*) and whether it is in a bend (heading change > ``bend_deg`` over
  the two neighbouring keyframe intervals).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerialrace.evaluation.landmarks import fit_G, reference_positions
from aerialrace.reference.ground_point import ground_point, tyre_centroid
from aerialrace.registration.homography import apply

PROXIES = ("box_center", "bottom_center", "lower_centre")


@dataclass
class KeyTruth:
    frame: int
    t_s: float
    g_star: np.ndarray  # tyre centroid, frame t px
    G: np.ndarray  # G_{R<-t}
    p_star: np.ndarray  # in R


def keyframe_truth(ls, frames: list[int]) -> dict[int, KeyTruth]:
    """Ground truth of the given keyframes that have all four tyre points and a G."""
    keyframes = {f: ls.landmarks_on(f) for f in frames if f != ls.reference}
    on_R = ls.landmarks_on(ls.reference)
    ref = reference_positions(on_R, keyframes, {f: ls.split_on(f) for f in keyframes})
    out = {}
    for f in frames:
        g = tyre_centroid(ls.tyres.get(f, {}))
        if not np.all(np.isfinite(g)):
            continue
        if f == ls.reference:
            G = np.eye(3)
        else:
            pts, split = keyframes[f], ls.split_on(f)
            est = [i for i, s in split.items() if s == "est" and i in ref.xy and i in pts]
            G = fit_G(np.array([pts[i] for i in est]), np.array([ref.xy[i] for i in est]))
            if G is None:
                continue
        out[f] = KeyTruth(f, ls.t(f), g, G, apply(G, g[None])[0])
    return out


def to_R(H_R_r: np.ndarray, xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, float).reshape(-1, 2)
    out = np.full_like(xy, np.nan)
    ok = np.all(np.isfinite(xy), axis=1)
    if ok.any():
        out[ok] = apply(H_R_r, xy[ok])
    return out


def position_errors(truth: dict[int, KeyTruth], track: np.ndarray, H_R_r) -> dict[int, float]:
    """Keyframe -> ||H_R_r track[f] - p*_f|| (NaN where the track has no estimate)."""
    out = {}
    for f, kt in truth.items():
        p = to_R(H_R_r, track[f][None])[0] if f < len(track) else np.full(2, np.nan)
        out[f] = float(np.linalg.norm(p - kt.p_star)) if np.all(np.isfinite(p)) else np.nan
    return out


def chord_speed_errors(truth: dict[int, KeyTruth], track: np.ndarray, H_R_r) -> list[dict]:
    """Per pair of consecutive annotated keyframes: reference and estimated chord speeds."""
    ks = sorted(truth)
    rows = []
    for a, b in zip(ks[:-1], ks[1:], strict=True):
        dt = truth[b].t_s - truth[a].t_s
        if dt <= 0:
            continue
        v_ref = float(np.linalg.norm(truth[b].p_star - truth[a].p_star) / dt)
        pa, pb = (
            to_R(H_R_r, track[f][None])[0] if f < len(track) else np.full(2, np.nan) for f in (a, b)
        )
        ok = np.all(np.isfinite(pa)) and np.all(np.isfinite(pb))
        v = float(np.linalg.norm(pb - pa) / dt) if ok else np.nan
        rows.append(
            {
                "from": a,
                "to": b,
                "dt_s": dt,
                "v_ref_px_s": v_ref,
                "v_px_s": v,
                "error_px_s": v - v_ref if ok else np.nan,
            }
        )
    return rows


def mgt_errors(truth: dict[int, KeyTruth], H_r_t: dict[str, np.ndarray], H_R_r) -> dict:
    """Condition -> keyframe -> registration error at the annotated ground point (C0: I)."""
    out = {}
    for c, H in H_r_t.items():
        out[c] = {}
        for f, kt in truth.items():
            Hf = np.eye(3) if H is None else H[f]
            if not np.isfinite(Hf).all():
                out[c][f] = np.nan
                continue
            p = apply(H_R_r @ Hf, kt.g_star[None])[0]
            out[c][f] = float(np.linalg.norm(p - kt.p_star))
    return out


def heading_and_bend(truth: dict[int, KeyTruth], bend_deg: float = 20.0) -> dict[int, dict]:
    """Per keyframe: heading of the motion in R (deg, folded to 0-90 against the x axis) from its
    neighbours, and whether the direction turns by more than ``bend_deg`` across it."""
    ks = sorted(truth)
    out = {}
    for j, f in enumerate(ks):
        prev = truth[ks[j - 1]].p_star if j > 0 else None
        nxt = truth[ks[j + 1]].p_star if j + 1 < len(ks) else None
        here = truth[f].p_star
        d_in = None if prev is None else here - prev
        d_out = None if nxt is None else nxt - here
        d = d_out if d_out is not None else d_in
        heading = bend = None
        if d is not None and np.linalg.norm(d) > 1e-6:
            a = abs(np.degrees(np.arctan2(d[1], d[0]))) % 180
            heading = float(min(a, 180 - a))
        if d_in is not None and d_out is not None and min(map(np.linalg.norm, (d_in, d_out))) > 1:
            turn = np.degrees(
                np.arctan2(d_in[0] * d_out[1] - d_in[1] * d_out[0], np.dot(d_in, d_out))
            )
            bend = bool(abs(turn) > bend_deg)
        out[f] = {"heading_deg": heading, "bend": bend}
    return out


def proxy_offsets(truth: dict[int, KeyTruth], boxes: np.ndarray, size_px: float) -> list[dict]:
    """Per keyframe and proxy: ||G proxy(box) - p*|| in px of R and in car sizes."""
    hb = heading_and_bend(truth)
    rows = []
    for f, kt in truth.items():
        if f >= len(boxes) or not np.all(np.isfinite(boxes[f])):
            continue
        for how in PROXIES:
            p = apply(kt.G, ground_point(boxes[f], how)[None])[0]
            d = float(np.linalg.norm(p - kt.p_star))
            rows.append(
                {
                    "frame": f,
                    "t_s": kt.t_s,
                    "proxy": how,
                    "offset_px": d,
                    "offset_car_sizes": d / size_px,
                    **hb[f],
                }
            )
    return rows


def keyframe_speed_score(name: str, shot, fe: dict, cfg: dict):
    """Task C-3's speed criterion for one real_shots entry: a function of a condition result
    giving the RMS chord-speed error against the tyre reference, or None without reviewed
    keyframes with tyre points."""
    from aerialrace.config import resolve
    from aerialrace.landmarks import LandmarkSet
    from aerialrace.reference.frame import ReferenceFrame

    if shot is None or name != shot.name:  # tyre points are of the shot's own target car
        return None
    ls = LandmarkSet.load(resolve("data/annotations") / shot.name)
    truth = keyframe_truth(ls, ls.usable_frames())
    if len(truth) < 2:
        return None
    H_R_r = ReferenceFrame.for_shot(
        shot.name, ls.reference, 0, ls.landmarks_on(0), ls.landmarks_on(ls.reference)
    ).H_R_r

    def score(res):
        rows = chord_speed_errors(truth, res["x_f"][:, :2], H_R_r)
        e = np.array([r["error_px_s"] for r in rows], float)
        e = e[np.isfinite(e)]
        return float(np.sqrt(np.mean(e**2))) if len(e) else float("nan")

    return score
