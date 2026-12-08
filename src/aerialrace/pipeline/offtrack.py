"""Road-departure analysis: tracked ground point vs. an annotated road region, per frame.

The road is annotated on keyframes (``road.json``: polygons in that keyframe's pixels, and the
frames each keyframe serves). For frame t the serving keyframe's polygons are mapped into frame t
with the frame-to-frame registration of the real-footage front end,

    H_{t<-k} = H_{0<-t}^{-1} . H_{0<-k}      (C1 chain, only over the few frames between k and t)

and the ground point of the tracked box is tested against them in frame t. A single global
reference (frame 0) is avoided on purpose: on zooming, panning footage the chain into frame 0
degenerates (the solberg_crash clip reaches a 6x zoom and a ~180 deg turn), while short local
chains stay accurate. Distances are divided by the car's apparent size sqrt(w h) of the box.

A frame is valid when the car is measured (tracking, not lost or hidden), a keyframe serves it,
and the registration steps between keyframe and frame are mostly sound.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from aerialrace.events.offtrack_rule import (
    OfftrackCandidate,
    OfftrackParams,
    detect_offtrack,
    signed_distance,
)
from aerialrace.reference.ground_point import PROXIES, ground_point
from aerialrace.registration.homography import apply
from aerialrace.runinfo import note_input

GROUND_POINTS = tuple(PROXIES)  # box_centre, lower_centre (y + 0.55 h), bottom_centre


@dataclass
class RoadMap:
    polygons: dict[int, list[np.ndarray]]  # keyframe -> polygons (keyframe px)
    use_for: dict[int, tuple[int, int]]  # keyframe -> (first, last) frame served

    @classmethod
    def load(cls, path: str | Path) -> RoadMap:
        note_input(path)
        doc = json.loads(Path(path).read_text())
        polys, use = {}, {}
        for k, v in doc["keyframes"].items():
            polys[int(k)] = [np.asarray(p, float) for p in v["polygons"]]
            if v.get("use_for"):
                use[int(k)] = (int(v["use_for"][0]), int(v["use_for"][1]))
        return cls(polys, use)

    def keyframe_for(self, frame: int) -> int | None:
        hits = [k for k, (a, b) in self.use_for.items() if a <= frame <= b]
        return min(hits, key=lambda k: abs(k - frame)) if hits else None


def road_in_frame(road: RoadMap, k: int, t: int, H_C1: np.ndarray) -> list[np.ndarray]:
    """Keyframe k's road polygons in frame t's pixels."""
    if k == t:
        return road.polygons[k]
    H = np.linalg.inv(H_C1[t]) @ H_C1[k]
    return [apply(H / H[2, 2], p) for p in road.polygons[k]]


def chain_quality(inlier_ratio: np.ndarray, a: int, b: int, min_ratio: float) -> float:
    """Share of sound frame-to-frame steps between frames a and b."""
    lo, hi = sorted((a, b))
    steps = inlier_ratio[lo + 1 : hi + 1]
    return float(np.mean(steps >= min_ratio)) if len(steps) else 1.0


def offtrack_signals(fe: dict, road: RoadMap, cfg: dict, how: str | None = None) -> pd.DataFrame:
    """Per frame: ground point, serving keyframe, signed distance (px and car sizes), validity."""
    how = how or cfg["ground_point"]
    t, boxes, H = fe["t"], fe["boxes"], fe["H_C1"]
    ratio = np.nan_to_num(fe["q_c1_inlier_ratio"], nan=1.0)
    rows = []
    for i in range(len(t)):
        box = boxes[i]
        k = road.keyframe_for(i)
        row = {
            "frame": i,
            "t_s": float(t[i]),
            "keyframe": k,
            "gx": np.nan,
            "gy": np.nan,
            "d_px": np.nan,
            "size_px": np.nan,
            "d": np.nan,
            "valid": False,
            "why": "",
        }
        if not np.all(np.isfinite(box)):
            row["why"] = "no measurement (car lost / hidden / before init)"
        elif k is None:
            row["why"] = "no road map for this frame"
        elif abs(i - k) > cfg["max_chain_frames"]:
            row["why"] = "keyframe too far"
        else:
            g = ground_point(box, how)
            polys = road_in_frame(road, k, i, H)
            d_px = signed_distance(g, polys)
            size = float(np.sqrt(box[2] * box[3]))
            q = chain_quality(ratio, k, i, cfg["min_step_inlier_ratio"])
            good = q >= cfg["min_chain_quality"]
            row |= {
                "gx": g[0],
                "gy": g[1],
                "d_px": d_px,
                "size_px": size,
                "d": d_px / size,
                "chain_quality": q,
                "valid": good,
                "why": "" if good else "registration chain",
            }
        rows.append(row)
    return pd.DataFrame(rows)


def run_offtrack(
    fe: dict, road: RoadMap, cfg: dict, how: str | None = None
) -> tuple[pd.DataFrame, list[OfftrackCandidate]]:
    sig = offtrack_signals(fe, road, cfg, how)
    p = OfftrackParams.from_config(cfg)
    cands = detect_offtrack(sig["t_s"].to_numpy(), sig["d"].to_numpy(), sig["valid"].to_numpy(), p)
    return sig, cands
