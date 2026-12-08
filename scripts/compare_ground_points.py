"""Compare the ground-point proxies (task B-2; proposal 5.4, 7.1): the synthetic half.

    python scripts/compare_ground_points.py [--shots DIR ...]
                                            [--runs outputs/ground_point/synthetic]

(1) Offsets. On every frame where the car is visible, each proxy (box centre, box bottom-centre,
"lower centre" y + 0.55 h, and the tyre-contact centroid as a check) of the true box and of the
CSRT box is mapped into R with the true homography (synthetic R = the track plane, 10 world px
per m) and compared with the true ground point: |offset| median and p95 in m and in car lengths,
by the car's heading in the image (the angle of its long axis to the image x axis, folded to
0-90 deg: 0 = across the image, 90 = up / down the image), and its mean (the bias that cancels
in speed). The CSRT boxes are those of the cached front end of the box-centre Stage C run.
(2) Stage C. The test_summary.csv of the Stage C runs with ``reference.ground_point`` set to
each proxy (configs/experiments/b2_<proxy>.yaml; R and q re-tuned on the dev shot for each):
M-auto, RTS-smoothed position and speed RMSE, mean [min, max] over the test realisations.

The real half (tyre-contact centroids on reviewed keyframes, task 0-6) is not here yet; which
proxy the pipeline uses is decided there, on development shots, and for each vehicle stratum
apart (karts are not used to choose it).

Outputs (outputs/ground_point/synthetic/): offsets.csv, offsets_by_heading.csv, stage_c.csv,
summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.reference.ground_point import ground_points

PROXIES = ("box_center", "bottom_center", "lower_centre")
BINS = [(0, 30, "across the image (0-30 deg)"), (30, 60, "diagonal (30-60 deg)"),
        (60, 90.01, "up / down the image (60-90 deg)")]  # fmt: skip
CAR_LENGTH_PX = 46.0  # synthetic car, world px (4.6 m)


def to_world(G_fw: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Frame px -> world px for one frame (G_fw: world -> frame)."""
    q = np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(G_fw).T
    return q[:, :2] / q[:, 2:3]


def image_heading(G_fw: np.ndarray, world_xy, heading_deg: float) -> float:
    """Angle (deg, 0-90) of the car's long axis to the image x axis."""
    h = np.deg2rad(heading_deg)
    a = np.c_[[world_xy, np.asarray(world_xy) + 10 * np.array([np.cos(h), np.sin(h)])], [1, 1]]
    q = a @ G_fw.T
    d = q[1, :2] / q[1, 2] - q[0, :2] / q[0, 2]
    ang = abs(np.degrees(np.arctan2(d[1], d[0]))) % 180
    return float(min(ang, 180 - ang))


def shot_offsets(seq_dir: Path, front_end: Path | None, px_per_m: float) -> pd.DataFrame:
    with np.load(seq_dir / "ground_truth.npz") as gt:
        G = gt["G_frame_from_world"]
        world = gt["car_ground_point_world"]
        box = gt["car_bbox_frame"]
        tyres = gt["car_tyres_frame"]
        visible = gt["car_visible"].astype(bool)
    track = pd.read_csv(seq_dir / "car_track.csv")
    csrt = None
    if front_end is not None and front_end.exists():
        with np.load(front_end) as fe:
            csrt = fe["boxes"]
    rows = []
    sources = {"true box": box} | ({"CSRT box": csrt} if csrt is not None else {})
    for src, boxes in sources.items():
        n = min(len(boxes), len(G))
        pts = {p: ground_points(boxes[:n], p) for p in PROXIES}
        if src == "true box":
            pts["tyre_centroid"] = tyres[:n].mean(axis=1)
        for i in range(n):
            if not visible[i]:
                continue
            ang = image_heading(G[i], world[i], float(track["heading_deg"].iloc[i]))
            for p, arr in pts.items():
                if not np.all(np.isfinite(arr[i])):
                    continue
                d = to_world(G[i], arr[i][None])[0] - world[i]
                rows.append({"shot": seq_dir.name, "source": src, "proxy": p, "frame": i,
                             "image_heading_deg": round(ang, 2), "dx_m": d[0] / px_per_m,
                             "dy_m": d[1] / px_per_m})  # fmt: skip
    return pd.DataFrame(rows)


def by_heading(off: pd.DataFrame) -> pd.DataFrame:
    off = off.assign(err_m=np.hypot(off["dx_m"], off["dy_m"]))
    out = []
    for (src, proxy), g in off.groupby(["source", "proxy"], sort=False):
        for lo, hi, name in [(0, 90.01, "all headings"), *BINS]:
            b = g[(g["image_heading_deg"] >= lo) & (g["image_heading_deg"] < hi)]
            if b.empty:
                continue
            out.append({
                "source": src, "proxy": proxy, "heading": name, "frames": len(b),
                "median_m": b["err_m"].median(), "p95_m": b["err_m"].quantile(0.95),
                "median_car_lengths": b["err_m"].median() * 10 / CAR_LENGTH_PX,
                "p95_car_lengths": b["err_m"].quantile(0.95) * 10 / CAR_LENGTH_PX,
                "bias_m": float(np.hypot(b["dx_m"].mean(), b["dy_m"].mean())),
            })  # fmt: skip
    return pd.DataFrame(out)


def stage_c_table(runs: Path) -> pd.DataFrame:
    rows = []
    for p in PROXIES:
        f = runs / p / "stage_c" / "test_summary.csv"
        if not f.exists():
            continue
        runinfo.note_input(f)
        t = pd.read_csv(f)
        tuning = json.loads((runs / p / "stage_c" / "tuning.json").read_text())
        sel = t[(t["source"] == "M-auto") & (t["trajectory"] == "smoothed")]
        for _, r in sel.iterrows():
            rows.append({
                "proxy": p, "condition": r["condition"], "shots": int(r["shots"]),
                "r_auto_px2": round(tuning["r_px2"]["auto"], 2),
                **{f"{m}_{s}": r[f"{m}_{s}"] for m in ("pos_rmse_m", "speed_rmse_ms")
                   for s in ("mean", "min", "max")},
            })  # fmt: skip
    return pd.DataFrame(rows)


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--shots", nargs="+", default=None, help="synthetic shot folders")
    ap.add_argument("--runs", default="outputs/ground_point/synthetic")
    args = ap.parse_args()
    cfg = load_config(args.config)
    runs = resolve(args.runs)
    runinfo.configure(cfg, roots=[runs], config_path=args.config, args=args)
    sc = cfg["stage_c"]
    tests = sc["test"] if isinstance(sc["test"], list) else [sc["test"]]
    shots = [resolve(s) for s in (args.shots or [sc["dev"], *tests])]
    px_per_m = float(sc["world_px_per_m"])
    off = pd.concat(
        [shot_offsets(s, runs / "box_center" / "stage_c" / s.name / "front_end.npz", px_per_m)
         for s in shots],
        ignore_index=True,
    )  # fmt: skip
    off.round(4).to_csv(runs / "offsets.csv", index=False)
    heading = by_heading(off)
    heading.round(4).to_csv(runs / "offsets_by_heading.csv", index=False)
    stage_c = stage_c_table(runs)
    stage_c.round(4).to_csv(runs / "stage_c.csv", index=False)
    summary = {
        "shots": [s.name for s in shots],
        "offsets_by_heading": heading.round(3).to_dict(orient="records"),
        "stage_c": stage_c.round(3).to_dict(orient="records"),
    }
    (runs / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    pd.set_option("display.width", 200)
    print(heading.round(3).to_string(index=False))
    print()
    print(stage_c.round(3).to_string(index=False))
    print(f"\nOutputs in {runs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
