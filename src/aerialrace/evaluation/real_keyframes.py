"""One row per annotated keyframe of a real run: errors, ground truth and quality signals of the
same run (tasks E-2, E-3).

Everything comes from one run of scripts/run_real_shot.py (outputs/real/<entry>/), so the
registration whose quality signals are tested is the one whose errors label the failures:

- reg_e_<C>: landmark transfer error of that run's H_{r<-t} (task A-3's scoring) and floor_px;
- pos_e_<C>: the smoothed M-auto position error against the tyre centroid, mgt_<C>: the
  registration error at the tyre centroid (task C-4), gp_<proxy>: proxy offset (task B-2);
- the signals of rq4_sweep.py under the same names: c1_outliers (1 - inlier ratio), c1_residual,
  c1_flagged, c2_outliers, c2_residual, c2_flagged, c2_correction, csrt_failed, nis, gated; and
  monitor_events (the monitor's flags on that frame).

Distances also in car sizes (sqrt(w h) of the initial box: ``car_size_px``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from aerialrace.evaluation.landmarks import reference_positions, score_keyframe
from aerialrace.evaluation.real_trajectory import (
    keyframe_truth,
    mgt_errors,
    position_errors,
    proxy_offsets,
)
from aerialrace.pipeline.real import load_front_end
from aerialrace.reference.frame import ReferenceFrame
from aerialrace.registration.chains import CONDITIONS
from aerialrace.runinfo import note_input

ALL = ("C0", *CONDITIONS)


def _at(fe: dict, key: str, f: int, default=np.nan) -> float:
    a = fe.get(key)
    return float(a[f]) if a is not None and f < len(a) and np.isfinite(a[f]) else default


def keyframe_table(name: str, run: Path, ls, frames: list[int]) -> pd.DataFrame:
    fe = load_front_end(run / "front_end.npz")
    summary = json.loads((run / "summary.json").read_text())
    note_input(run / "summary.json")
    first = int(summary["shot_setup"]["segments"][0][0])
    H_R_r = ReferenceFrame.for_shot(
        name, ls.reference, first, ls.landmarks_on(first), ls.landmarks_on(ls.reference)
    ).H_R_r
    box = summary["target"]["init_box"]
    size = float(np.sqrt(box[2] * box[3]))
    keyframes = {f: ls.landmarks_on(f) for f in frames if f != ls.reference}
    ref = reference_positions(
        ls.landmarks_on(ls.reference), keyframes, {f: ls.split_on(f) for f in keyframes}
    )
    truth = keyframe_truth(ls, frames)
    traj = {}
    for c in ALL:
        path = run / f"trajectory_{c}.csv"
        if path.exists():
            note_input(path)
            traj[c] = pd.read_csv(path)
    H = {"C0": None, **{c: fe[f"H_{c}"] for c in CONDITIONS}}
    pos = {
        c: position_errors(truth, t[["x_s", "y_s"]].to_numpy(float), H_R_r) for c, t in traj.items()
    }
    mgt = mgt_errors(truth, H, H_R_r)
    gp = {}
    for r in proxy_offsets(truth, fe["boxes"], size):
        gp.setdefault(r["frame"], {})[r["proxy"]] = r["offset_px"]
    flags = [k[5:] for k in fe if k.startswith("flag_") and k != "flag_lost"]
    rows = []
    for f in sorted(keyframes):
        Hs = {"C0": np.eye(3), **{c: fe[f"H_{c}"][f] for c in CONDITIONS}}
        sc = score_keyframe(f, ls.t(f), keyframes[f], ls.split_on(f), ref, Hs, H_R_r)
        c2 = traj.get("C2")
        row = {
            "entry": name,
            "frame": f,
            "t_s": ls.t(f),
            "car_size_px": size,
            "floor_px": None if sc is None else sc.floor_px,
            **{f"reg_e_{c}": None if sc is None else sc.errors_px[c] for c in ALL},
            **{f"pos_e_{c}": pos[c].get(f) for c in pos},
            **{f"mgt_{c}": mgt[c].get(f) for c in mgt},
            **{f"gp_{p}": v for p, v in gp.get(f, {}).items()},
            "c1_outliers": 1 - _at(fe, "q_c1_inlier_ratio", f),
            "c1_residual": _at(fe, "q_c1_rms_px", f),
            "c1_flagged": 1 - _at(fe, "q_c1_valid", f, 1.0),
            "c2_outliers": 1 - _at(fe, "q_c2_inlier_ratio", f),
            "c2_residual": _at(fe, "q_c2_rms_px", f),
            "c2_flagged": 1 - _at(fe, "q_c2_valid", f, 1.0),
            "c2_correction": _at(fe, "q_c2_correction_px", f),
            "csrt_failed": 1 - _at(fe, "tracker_ok", f, 1.0),
            "nis": float(c2["nis"].iloc[f]) if c2 is not None and f < len(c2) else np.nan,
            "gated": float(c2["status"].iloc[f] == "gated") if c2 is not None else np.nan,
            "monitor_events": ";".join(k for k in flags if bool(fe[f"flag_{k}"][f])),
            "has_tyres": f in truth,
        }
        rows.append(row)
    return pd.DataFrame(rows)
