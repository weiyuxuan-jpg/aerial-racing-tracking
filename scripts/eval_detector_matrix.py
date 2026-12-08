"""Score one detector run on ONE video under a fixed set of settings, and review its errors.

    python scripts/eval_detector_matrix.py
        --truth 人工标注/赛车标注/<shot>/annotations/car_boxes_draft.csv
        --run-dir 人工标注/赛车标注/evaluations/detector_eval_<date>/<shot>/<model>
        --frames-dir 人工标注/赛车标注/<shot>/frames
        [--h-ref outputs/reinit_eval/reference/<shot>_front_end_v2.npz]

The settings are fixed here, not tuned on the results:

  car        class "car", score >= 0.3, IoU >= 0.5 (centre rule for cars < 32 px)  [main]
  car_strict as car, IoU only (no centre rule)
  car_iou03  as car, IoU >= 0.3 (sensitivity to loose boxes in the reference)
  vehicle    classes car, truck, bus, motorcycle merged by NMS 0.5, else as car
  car@s / vehicle@s  the same at scores 0.1, 0.2, 0.5 (a sweep; read it as in-sample)

--score moves the operating threshold of the four main settings (and so of the reviews) from
0.3 to a threshold chosen elsewhere, e.g. on training videos only; the sweep is unchanged.

Writes <run-dir>/eval_<setting>.json (+ _preds.csv, _truth.csv), review_car/ and
review_vehicle/ (scripts/review_detections.py), and metrics.csv with one row per setting.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from aerialrace import runinfo
from aerialrace.config import PROJECT_ROOT

VEHICLES = "car,truck,bus,motorcycle"
SETTINGS = {
    "car": ["--classes", "car"],
    "car_strict": ["--classes", "car", "--no-centre-rule"],
    "car_iou03": ["--classes", "car", "--iou", "0.3"],
    "vehicle": ["--classes", VEHICLES, "--nms-iou", "0.5"],
}
SWEEP = (0.1, 0.2, 0.5)
KEYS = [
    "classes", "score_threshold", "iou", "centre_rule_for_small_boxes", "frames_scored",
    "true_boxes", "predicted_boxes", "true_positives", "misses", "false_boxes", "precision",
    "recall", "f1", "ap", "matched_iou_mean", "matched_iou_median", "false_boxes_per_frame",
]  # fmt: skip


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--truth", required=True)
    ap.add_argument("--run-dir", required=True, help="detect_frames.py output folder")
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--h-ref", default=None)
    ap.add_argument("--score", type=float, default=0.3, help="threshold of the main settings")
    args = ap.parse_args()

    run = Path(args.run_dir)
    runinfo.configure(roots=[run.absolute()], args=args)
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    video = meta["video"]
    script = str(PROJECT_ROOT / "scripts" / "eval_detections.py")
    plan = {name: [*flags, "--score", str(args.score)] for name, flags in SETTINGS.items()}
    for s in SWEEP:
        plan[f"car@{s}"] = [*SETTINGS["car"], "--score", str(s)]
        plan[f"vehicle@{s}"] = [*SETTINGS["vehicle"], "--score", str(s)]
    rows = []
    for name, flags in plan.items():
        out = run / f"eval_{name.replace('@', '_s')}.json"
        cmd = [sys.executable, script, "--truth", args.truth, "--pred", str(run / "detections.csv"),
               "--video", video, *flags, "--out", str(out)]  # fmt: skip
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout, r.stderr)
            return r.returncode
        res = json.loads(out.read_text(encoding="utf-8"))
        rows.append({"setting": name} | {k: res.get(k) for k in KEYS})
    df = pd.DataFrame(rows)
    df["classes"] = df["classes"].map(lambda c: ",".join(c) if isinstance(c, list) else c)
    df.insert(0, "model", meta["model"]["name"])
    df.insert(0, "video", video)
    df.to_csv(run / "metrics.csv", index=False)
    print(df[["setting", "precision", "recall", "f1", "ap", "misses", "false_boxes"]].to_string())

    review = str(PROJECT_ROOT / "scripts" / "review_detections.py")
    for name in ("car", "vehicle"):
        cmd = [sys.executable, review, "--truth", args.truth, "--dets", str(run / "detections.csv"),
               "--eval", str(run / f"eval_{name}.json"), "--frames-dir", args.frames_dir,
               "--out-dir", str(run / f"review_{name}")]  # fmt: skip
        if args.h_ref:
            cmd += ["--h-ref", args.h_ref]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout, r.stderr)
            return r.returncode
    print(f"metrics and reviews in {run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
