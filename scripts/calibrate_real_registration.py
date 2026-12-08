"""Registration bounds against landmark truth on the real dev shots (tasks A-4, A-5: real part).

The synthetic calibrations (calibrate_direct_quality.py, calibrate_c1_quality.py) left the
residual, scale and rotation bounds open: synthetic fits never reach them. Real 4K footage is
registered at half resolution, so its residuals reach about 4 px; with ``direct.max_rms_px`` 2.0
(until 2026-12-07, when this script's suggestion of 2.5 was adopted) shot01's C3 anchor at 18 s
was rejected only for a residual of 2.17 px. This script asks the landmarks whether the fits
these bounds reject are worse than the ones they keep.

Dev shots only (configs/splits.yaml role dev; parameters are never chosen on a test shot).
Each segment is registered once, as compare_registration.py does (``registration``, the shot's
overlay mask, decoded from frame 0), recording every fit's signals and its H, including the
fits the bounds rejected (``DirectResult.H`` is the fit whenever the fit itself succeeded).
Registration keyframes come every ``keyframe_interval_s`` (2 s), on the same grid as the
landmark keyframes, so on every landmark keyframe f three fits are scored on f's evaluation
landmarks (``landmarks.split_landmarks``; G is fitted on estimation landmarks only):

  anchor  C3: keyframe f -> reference, ||H_R_r H_{r<-f} x_f - x_R||
  key     C2: the link from the previous keyframe p (the frame -> keyframe fit at f),
          ||G_{R<-p} H_{p<-f} x_f - x_R||
  c1      C1: the two-second chain p -> f, H1_{r<-p}^-1 H1_{r<-f}, scored like key; its
          signals are the worst per-frame values over (p, f]

G_{R<-p} is fitted on p's estimation landmarks (H_R_r when p is the reference), so key and c1
errors also hold p's floor (reported). A fit is bad when its error exceeds ``--bad-px``
(default ``direct_calibration.bad_fit_px``). Each bound is scored on a grid with the others as
configured: bad fits it catches, good fits it flags. The suggestion follows the synthetic rule:
the most bad fits caught with at most ``direct_calibration.max_false_flag`` of the good fits
flagged (ties: fewer false flags, then the value nearest the current one). It is printed and
written to summary.json only: the config is never changed here.

Outputs (outputs/registration_calibration/; --include-unreviewed: ..._draft/, marked DRAFT):
  shots/<tag>.npz, .json   per-frame registration records (cache; --reuse)
  fits.csv                 every scored anchor / key / c1 fit: signals, flags, error, floor
  grid.csv                 every bound x value: fits flagged, bad caught, good flagged
  summary.json, report.md

Usage:  python scripts/calibrate_real_registration.py [--shot shot01 ...] [--include-unreviewed]
                                                      [--reuse] [--bad-px 2.0]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.evaluation.landmarks import fit_G, point_errors, reference_positions
from aerialrace.landmarks import LandmarkSet
from aerialrace.reference.frame import ReferenceFrame
from aerialrace.registration.chains import ChainedRegistrar
from aerialrace.shots import (
    ShotRegistryError,
    config_digest,
    load_shots,
    shot_mask,
    shot_segments,
    use_shot,
)
from aerialrace.video import iter_frames, probe

ANNOTATIONS = "data/annotations"
SCRIPT = "calibrate_real_registration"
# bound -> (fit kinds it applies to, signal, values; None = bound off). Direct bounds act on the
# anchor and key fits (registration.direct), quality bounds on the C1 steps (registration.quality)
GRID = {
    ("direct", "max_rms_px"): (("anchor", "key"), "rms_px", [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]),
    ("quality", "max_rms_px"): (("c1",), "rms_px", [1.5, 2.0, 2.5, 3.0, 4.0]),
    ("quality", "max_scale_change"): (("c1",), "scale_change", [0.01, 0.02, 0.05, 0.1]),
    ("quality", "max_rotation_deg"): (("c1",), "rotation_deg", [0.5, 1.0, 2.0, 5.0]),
}


# ---------------------------------------------------------------- registration (cached)


def register(clip: Path, first: int, last: int, reg: dict, fps: float, mask) -> dict:
    """One pass of C1 / C2 / C3 over frames first..last: chained H per frame, C1 step signals per
    frame, and on each keyframe the frame -> keyframe and keyframe -> reference fits."""
    chain = ChainedRegistrar(reg, fps)
    n = last - first + 1
    H1, H2 = np.full((n, 3, 3), np.nan), np.full((n, 3, 3), np.nan)
    step_sig = np.full((n, 5), np.nan)  # n_inliers, inlier_ratio, rms_px, |scale-1|, |rot|
    keys: list[dict] = []
    frames = iter_frames(clip, stop=last + 1)
    for idx, _, frame in tqdm(frames, total=last + 1, unit="frame", desc=clip.stem):
        if idx < first:
            continue
        i = idx - first
        st = chain.start(frame, mask) if idx == first else chain.step(frame, mask)
        H1[i], H2[i] = st.H["C1"], st.H["C2"]
        if st.pair is not None:
            p = st.pair
            step_sig[i] = [p.n_inliers, p.inlier_ratio, p.rms_px,
                           abs(p.motion["scale"] - 1), abs(p.motion["rotation_deg"])]  # fmt: skip
        if st.is_keyframe and idx > first:
            keys.append({"frame": idx, "key": _fit(st.to_key), "anchor": _fit(st.anchor)})
    return {"H1": H1, "H2": H2, "step_sig": step_sig, "keys": keys}


def _fit(r) -> dict:
    return {
        "H": np.asarray(r.H, float).tolist(),
        "fit_ok": bool(r.fit_ok),
        "n_inliers": int(r.n_inliers),
        "inlier_ratio": float(r.inlier_ratio),
        "rms_px": float(r.rms_px),
        "overlap": float(r.overlap),
        "correction_px": float(r.correction_px),
        "flags": list(r.flags),
    }


def load_or_register(path: Path, digest: str, reuse: bool, *a) -> dict:
    meta = path.with_suffix(".json")
    if reuse and meta.exists() and path.exists():
        m = json.loads(meta.read_text())
        if m.get("registration_digest") == digest:
            with np.load(path) as d:
                return {"H1": d["H1"], "H2": d["H2"], "step_sig": d["step_sig"], "keys": m["keys"]}
        print(f"{path.name}: registered with other settings: running it again")
    rec = register(*a)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, H1=rec["H1"], H2=rec["H2"], step_sig=rec["step_sig"])
    meta.write_text(json.dumps({"registration_digest": digest, "keys": rec["keys"]}))
    return rec


# ---------------------------------------------------------------- scoring against landmarks


def landmark_truth(ls: LandmarkSet, frames: list[int], first: int, shot: str):
    """R positions of every landmark, R <- r, and per keyframe its estimation / evaluation ids."""
    ref_frame = ReferenceFrame.for_shot(
        shot, ls.reference, first, ls.landmarks_on(first), ls.landmarks_on(ls.reference)
    )
    kf = {f: ls.landmarks_on(f) for f in frames if f != ls.reference}
    ref = reference_positions(ls.landmarks_on(ls.reference), kf, {f: ls.split_on(f) for f in kf})
    return ref_frame, ref, kf


def _ids(ls: LandmarkSet, f: int, pts: dict, ref, kind: str) -> list[int]:
    return [i for i, s in ls.split_on(f).items() if s == kind and i in ref.xy and i in pts]


def g_of(ls, f: int, kf: dict, ref, ref_frame, first: int):
    """G_{R<-f} from f's estimation landmarks (H_R_r on the segment's first frame) and its floor."""
    if f == first:
        return ref_frame.H_R_r, 0.0
    if f not in kf:
        return None, math.nan
    pts = kf[f]
    est, ev = _ids(ls, f, pts, ref, "est"), _ids(ls, f, pts, ref, "eval")
    G = fit_G(np.array([pts[i] for i in est]), np.array([ref.xy[i] for i in est]))
    if G is None or len(ev) < 3:
        return None, math.nan
    e = point_errors(G, np.array([pts[i] for i in ev]), np.array([ref.xy[i] for i in ev]))
    return G, float(np.median(e))


def score_shot(name: str, ls: LandmarkSet, frames: list[int], first: int, last: int,
               rec: dict) -> list[dict]:  # fmt: skip
    ref_frame, ref, kf = landmark_truth(ls, frames, first, name)
    rows = []
    prev = [first] + [int(k["frame"]) for k in rec["keys"]]  # keyframe before each keyframe
    for n_key, k in enumerate(rec["keys"]):
        f = int(k["frame"])
        if f not in kf or not first < f <= last:
            continue
        pts = kf[f]
        ev = _ids(ls, f, pts, ref, "eval")
        G_f, floor_f = g_of(ls, f, kf, ref, ref_frame, first)
        if G_f is None or len(ev) < 3:
            continue
        src, dst = np.array([pts[i] for i in ev]), np.array([ref.xy[i] for i in ev])
        p = prev[n_key]
        G_p, floor_p = g_of(ls, p, kf, ref, ref_frame, first)
        base = {"shot": name, "frame": f, "t_s": round(ls.t(f), 3), "n_eval": len(ev),
                "floor_px": round(floor_f, 3)}  # fmt: skip

        a = k["anchor"]
        rows.append(base | {"kind": "anchor", **_signals(a),
                            "error_px": _err(ref_frame.H_R_r @ np.array(a["H"]), src, dst),
                            "prev_floor_px": 0.0})  # fmt: skip
        if G_p is None:
            continue
        q = k["key"]
        rows.append(base | {"kind": "key", **_signals(q),
                            "error_px": _err(G_p @ np.array(q["H"]), src, dst),
                            "prev_floor_px": round(floor_p, 3)})  # fmt: skip
        i, j = p - first, f - first
        link = np.linalg.inv(rec["H1"][i]) @ rec["H1"][j]
        sig = rec["step_sig"][i + 1 : j + 1]
        rows.append(base | {
            "kind": "c1", "fit_ok": True, "n_inliers": float(np.nanmin(sig[:, 0])),
            "inlier_ratio": float(np.nanmin(sig[:, 1])), "rms_px": float(np.nanmax(sig[:, 2])),
            "scale_change": float(np.nanmax(sig[:, 3])),
            "rotation_deg": float(np.nanmax(sig[:, 4])), "flags": "",
            "error_px": _err(G_p @ link, src, dst), "prev_floor_px": round(floor_p, 3),
        })  # fmt: skip
    return rows


def _err(H, src: np.ndarray, dst: np.ndarray) -> float:
    """Median landmark error of H (NaN without an estimate)."""
    if H is None or not np.isfinite(H).all():
        return math.nan
    return round(float(np.median(point_errors(H, src, dst))), 3)


def _signals(r: dict) -> dict:
    keys = ("fit_ok", "n_inliers", "inlier_ratio", "rms_px", "overlap", "correction_px")
    return {k: r[k] for k in keys} | {"flags": "|".join(r["flags"])}


# ---------------------------------------------------------------- grid and suggestion


def score_grid(fits: pd.DataFrame, cfg_reg: dict, max_false: float) -> tuple[pd.DataFrame, dict]:
    rows, chosen = [], {}
    for (block, bound), (kinds, signal, values) in GRID.items():
        d = fits[fits["kind"].isin(kinds) & fits["error_px"].notna()]
        cur = cfg_reg[block][bound]
        good, bad = d[~d["bad"]], d[d["bad"]]
        opts = []
        for v in [*values, None]:
            caught = 0 if v is None else int((bad[signal] > v).sum())
            false = 0 if v is None else int((good[signal] > v).sum())
            share = false / len(good) if len(good) else 0.0
            rows.append({"block": block, "bound": bound, "value": v, "current": v == cur,
                         "fits": len(d), "bad": len(bad), "flagged": caught + false,
                         "bad_caught": caught, "good_flagged": false,
                         "good_flagged_share": round(share, 4)})  # fmt: skip
            if share <= max_false:
                dist = abs(math.log(v / cur)) if v is not None and cur else math.inf
                opts.append((-caught, false, dist, v))
        best = min(opts, key=lambda o: o[:3])
        chosen[f"{block}.{bound}"] = {
            "current": cur, "suggested": best[3], "fits": len(d), "bad_fits": len(bad),
            "bad_caught": -best[0], "good_flagged": best[1],
            "good_max": None if good.empty else round(float(good[signal].max()), 3),
            "bad_min": None if bad.empty else round(float(bad[signal].min()), 3),
        }  # fmt: skip
    return pd.DataFrame(rows), chosen


def write_report(path: Path, s: dict, fits: pd.DataFrame, draft: bool) -> None:
    rej = fits[(fits["kind"] == "anchor") & (fits["flags"] != "")]
    kept = fits[(fits["kind"] == "anchor") & (fits["flags"] == "")]
    lines = [
        "# Registration bounds against landmark truth (A-4 / A-5, real dev shots)",
        "",
        "**DRAFT: the landmarks are unreviewed. Not a result; the config is unchanged.**"
        if draft
        else "Reviewed landmarks only. The config is unchanged: the suggestions are for review.",
        "",
        f"Shots: {', '.join(s['shots'])}. A fit is bad when its landmark error exceeds "
        f"{s['bad_px']} px. Fits: {s['fits_by_kind']}; bad: {s['bad_by_kind']}.",
        "",
        "## Anchors (C3) the bounds rejected vs kept",
        "",
        f"- kept: {len(kept)}, error median {_med(kept)} px (max {_max(kept)})",
        f"- rejected: {len(rej)}, error median {_med(rej)} px (max {_max(rej)})",
    ]
    for _, r in rej.iterrows():
        lines.append(f"  - {r['shot']} frame {r['frame']} ({r['t_s']} s): {r['flags']}, residual "
                     f"{r['rms_px']:.3f} px, landmark error {r['error_px']} px "
                     f"(floor {r['floor_px']})")  # fmt: skip
    lines += ["", "## Suggested bounds (rule of calibrate_direct_quality.py)", ""]
    lines += ["| bound | current | suggested | fits | bad | caught | good flagged | good max |",
              "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for k, c in s["suggested"].items():
        lines.append(f"| {k} | {c['current']} | {c['suggested']} | {c['fits']} | {c['bad_fits']} "
                     f"| {c['bad_caught']} | {c['good_flagged']} | {c['good_max']} |")  # fmt: skip
    lines += ["", "None = the bound is off (no value on the grid is needed)."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _med(d: pd.DataFrame):
    return None if d.empty else round(float(d["error_px"].median()), 3)


def _max(d: pd.DataFrame):
    return None if d.empty else round(float(d["error_px"].max()), 3)


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--shot", nargs="+", default=None, help="dev shots (default: all of them)")
    ap.add_argument("--include-unreviewed", action="store_true", help="draft landmarks too")
    ap.add_argument("--reuse", action="store_true", help="reuse cached registrations")
    ap.add_argument("--bad-px", type=float, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    draft = args.include_unreviewed
    out = resolve(cfg["paths"]["outputs"]) / (
        "registration_calibration_draft" if draft else "registration_calibration"
    )
    runinfo.configure(cfg, roots=[out], config_path=args.config, args=args)
    dc = cfg["direct_calibration"]
    bad_px = float(args.bad_px if args.bad_px is not None else dc["bad_fit_px"])
    reg_cfg = cfg["registration"]
    digest = config_digest(reg_cfg)
    registry = load_shots()
    shots = [registry.shots[n] for n in args.shot] if args.shot else registry.select("dev")
    rows, used = [], []
    for s in shots:
        try:  # task 0-7: bounds are chosen on dev shots only
            use_shot(registry, s.video, "tune", SCRIPT, cfg)
        except ShotRegistryError as e:
            raise SystemExit(str(e)) from None
        ls_dir = resolve(ANNOTATIONS) / s.name
        if not (ls_dir / "landmarks_meta.json").exists():
            print(f"{s.name}: no landmarks; skipped")
            continue
        ls = LandmarkSet.load(ls_dir)
        frames = ls.keyframes if draft else ls.usable_frames()
        if not frames:
            print(f"{s.name}: no reviewed keyframe yet (task 0-6); skipped")
            continue
        clip = resolve(s.video)
        info = probe(clip)
        size = (info.width, info.height)
        mask = shot_mask(s, size)
        segments = shot_segments(s, info.frame_count)
        for k, (first, last) in enumerate(segments):
            tag = s.name + (f"_seg{k}" if len(segments) > 1 else "")
            rec = load_or_register(out / "shots" / f"{tag}.npz", digest, args.reuse,
                                   clip, first, last, reg_cfg, info.fps, mask)  # fmt: skip
            r = score_shot(tag, ls, frames, first, last, rec)
            print(f"{tag}: {len(r)} fits scored")
            rows += r
            used.append(tag)
    if not rows:
        print("nothing scored: no dev shot has (reviewed) landmark keyframes")
        return 0
    fits = pd.DataFrame(rows)
    fits["bad"] = fits["error_px"] > bad_px
    grid, chosen = score_grid(fits, reg_cfg, float(dc["max_false_flag"]))
    out.mkdir(parents=True, exist_ok=True)
    fits.round(4).to_csv(out / "fits.csv", index=False)
    grid.to_csv(out / "grid.csv", index=False)
    summary = {
        "tasks": "A-4 / A-5 (real dev shots)",
        "draft": draft,
        "shots": used,
        "bad_px": bad_px,
        "max_false_flag": dc["max_false_flag"],
        "fits_by_kind": fits["kind"].value_counts().to_dict(),
        "bad_by_kind": fits[fits["bad"]]["kind"].value_counts().to_dict(),
        "error_median_by_kind": fits.groupby("kind")["error_px"].median().round(3).to_dict(),
        "suggested": chosen,
        "config_changed": False,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_report(out / "report.md", summary, fits, draft)
    print(json.dumps(summary["suggested"], indent=1, default=str))
    print(f"Outputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
