"""Variant 3: choose each outer fold's score threshold by inner cross-validation on its training
videos only, then score the held-out video at that threshold. Run from the project root:

    .venv/bin/python 人工标注/training_runs/20261017_false_box_reduction/select_thresholds.py

Inner validation, per outer fold (the held-out video is never read for the choice):
- lovo_<a>: for each training video b, the model trained without a and b (l2o_<a>_<b>; for the
  pair shot01 + hua3 that is the venue_ims_out model, which trained on exactly those videos)
  detects on b.
- venue_ims_out: for each training video b, the model trained on the other two (l3o_<b>).
- final (truck held out): for each race video b, lovo_<b> (from 20261017_multiview_s) on b.

The rule was fixed before any held-out number was looked at: car class, IoU 0.5 with the
centre rule (as eval_detections.py), thresholds 0.05, 0.10, ..., 0.90; pick the one with the
highest MEAN of the per-video F1 over the inner videos (each video weighs the same; boxes are
never pooled across videos); ties go to the threshold nearest 0.3, then the lower one. It is
done twice: for the default merge (nms, variant 3) and for the "contained" merge (supplement:
variants 1 + 3 together).

F1 at a threshold comes from one matching of all predictions, as eval_detections.py does it
(matching uses every prediction in score order; counts are taken at the threshold), so it equals
eval_detections.py --score t. The held-out rows are then scored by eval_detector_matrix.py
--score <chosen> on a copy of the model's detections.

Writes inner_f1_curves.csv, thresholds.csv, heldout_threshold_curves.csv (the held-out video's
own curve: for reading only, never used for the choice), and v3_threshold/ and
v13_contained_threshold/ run folders.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
OUT = Path("人工标注/training_runs/20261017_false_box_reduction")
MV = Path("人工标注/training_runs/20261017_multiview_s")
GRID = [round(0.05 * k, 2) for k in range(1, 19)]
DEFAULT = 0.3
TRUTH = {
    "shot01": "人工标注/最初两个示例/shot01/car_boxes_draft.csv",
    "single_lap": "人工标注/new_video_annotations_20261016/single_lap/boxes_ai_draft.csv",
    "overtaking": "人工标注/new_video_annotations_20261016/overtaking/boxes_ai_draft.csv",
    "hua2": str(MV / "truth/航拍赛车画面2_truth_for_eval.csv"),
    "hua3": str(MV / "truth/航拍赛车画面3_truth_for_eval.csv"),
    "truck": str(MV / "truth/航拍卡车比赛_truth_for_eval.csv"),
}
FRAMES = {
    "shot01": "人工标注/最初两个示例/shot01/frames",
    "single_lap": "人工标注/new_video_annotations_20261016/single_lap/frames",
    "overtaking": "人工标注/new_video_annotations_20261016/overtaking/frames",
    "hua2": "人工标注/航拍赛车画面2/frames",
    "hua3": "人工标注/航拍赛车画面3/frames",
    "truck": "人工标注/航拍卡车比赛/frames",
}
RACE = ["shot01", "single_lap", "overtaking", "hua2", "hua3"]


def inner_dir(model: str, video: str) -> Path:
    """Raw-box detection run of an inner model on an inner validation video."""
    if model.startswith(("l2o_", "l3o_")):
        return OUT / "inner_eval" / video / model
    return OUT / "v1_contained" / video / f"mv_{model}"  # 2026-10-17 models, re-run with raw


def l2o(a: str, b: str) -> str:
    a, b = sorted((a, b), key=RACE.index)
    return "venue_ims_out" if {a, b} == {"shot01", "hua3"} else f"l2o_{a}_{b}"


def train_videos(fold: str) -> list[str]:
    m = json.loads((MV / "data_manifest.json").read_text(encoding="utf-8"))
    return next(f["train"] for f in m["folds"] if f["fold"] == fold)


def inner_plan() -> dict[str, list[tuple[str, str]]]:
    plan = {}
    for a in RACE:
        plan[f"lovo_{a}"] = [(l2o(a, b), b) for b in train_videos(f"lovo_{a}")]
    plan["venue_ims_out"] = [(f"l3o_{b}", b) for b in train_videos("venue_ims_out")]
    plan["final"] = [(f"lovo_{b}", b) for b in train_videos("final")]
    return plan


# outer fold -> held-out rows (video, 2026-10-17 evaluation folder name)
HELD_OUT = {
    "lovo_shot01": [("shot01", "mv_lovo_shot01")],
    "venue_ims_out": [("shot01", "mv_venue_ims_out"), ("hua3", "mv_venue_ims_out")],
    "lovo_single_lap": [("single_lap", "mv_lovo_single_lap")],
    "lovo_overtaking": [("overtaking", "mv_lovo_overtaking")],
    "lovo_hua2": [("hua2", "mv_lovo_hua2")],
    "lovo_hua3": [("hua3", "mv_lovo_hua3")],
    "final": [("truck", "mv_final")],
}


def _eval_module():
    spec = importlib.util.spec_from_file_location("eval_detections", "scripts/eval_detections.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E = _eval_module()


def f1_curve(det: Path, video: str) -> pd.DataFrame:
    """F1, precision, recall, false boxes at every GRID threshold (car, IoU 0.5, centre rule)."""
    truth = pd.read_csv(TRUTH[video], encoding="utf-8-sig")  # one video per table
    pred = E.load_pred(det, "detector", ["car"], 0.0, None)
    res = E.evaluate(truth, pred, 0.5, DEFAULT, True)
    pr = pd.DataFrame(res["pred_records"])
    n_true = res["true_boxes"]
    rows = []
    for t in GRID:
        on = pr[pr.score >= t]
        tp = int(on.tp.sum())
        n = len(on)
        rows.append(
            {
                "threshold": t,
                "f1": 2 * tp / (n + n_true) if n + n_true else np.nan,
                "precision": tp / n if n else np.nan,
                "recall": tp / n_true if n_true else np.nan,
                "false_boxes": n - tp,
                "misses": n_true - tp,
            }
        )
    out = pd.DataFrame(rows)
    # self-check against eval_detections' own count at 0.3
    at = out[out.threshold == DEFAULT].iloc[0]
    if round(at.f1, 3) != res["f1"] or int(at.false_boxes) != res["false_boxes"]:
        raise SystemExit(f"F1 curve does not reproduce eval_detections at 0.3 for {det}")
    return out


def choose(mean_f1: pd.Series) -> float:
    best = mean_f1.max()
    tied = [t for t, v in mean_f1.items() if v >= best - 1e-12]
    return min(tied, key=lambda t: (abs(t - DEFAULT), t))


def score_row(src: Path, dst: Path, video: str, thr: float) -> None:
    """Copy detections.csv + run.json and score them with eval_detector_matrix.py --score."""
    if (dst / "review_vehicle" / "causes.json").exists():
        done = json.loads((dst / "eval_car.json").read_text(encoding="utf-8"))
        if abs(done["score_threshold"] - thr) < 1e-9:
            return
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("detections.csv", "run.json"):
        shutil.copyfile(src / name, dst / name)
    cmd = [sys.executable, "scripts/eval_detector_matrix.py", "--truth", TRUTH[video],
           "--run-dir", str(dst), "--frames-dir", FRAMES[video], "--score", str(thr)]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, text=True)
    (dst / "matrix_stdout.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
    if r.returncode:
        raise SystemExit(f"eval_detector_matrix failed for {dst}:\n{r.stdout}\n{r.stderr}")


def main() -> int:
    curves, chosen, held = [], [], []
    for fold, inner in inner_plan().items():
        for merge in ("nms", "contained"):
            per_video = {}
            for model, video in inner:
                det = inner_dir(model, video) / f"merge_{merge}" / "detections.csv"
                if not det.exists():
                    raise SystemExit(f"missing inner run {det} (run_evals.sh not finished?)")
                c = f1_curve(det, video)
                c.insert(0, "inner_video", video)
                c.insert(0, "inner_model", model)
                c.insert(0, "merge", merge)
                c.insert(0, "outer_fold", fold)
                curves.append(c)
                per_video[video] = c.set_index("threshold").f1
            table = pd.DataFrame(per_video)
            mean = table.mean(axis=1)
            t = choose(mean)
            chosen.append(
                {
                    "outer_fold": fold,
                    "merge": merge,
                    "inner_videos": ",".join(per_video),
                    "inner_models": ",".join(m for m, _ in inner),
                    "chosen_threshold": t,
                    "inner_mean_f1_at_chosen": round(mean[t], 3),
                    "inner_mean_f1_at_0.3": round(mean[DEFAULT], 3),
                    **{f"inner_f1_{v}_at_chosen": round(table.at[t, v], 3) for v in per_video},
                    **{f"inner_f1_{v}_at_0.3": round(table.at[DEFAULT, v], 3) for v in per_video},
                }
            )
            for video, name in HELD_OUT[fold]:
                if merge == "nms":
                    src, dst = MV / "eval" / video / name, OUT / "v3_threshold" / video / name
                else:
                    src = OUT / "v1_contained" / video / name / "merge_contained"
                    dst = OUT / "v13_contained_threshold" / video / name
                score_row(src, dst, video, t)
                c = f1_curve(src / "detections.csv", video)
                c.insert(0, "video", video)
                c.insert(0, "model", name)
                c.insert(0, "merge", merge)
                c.insert(0, "outer_fold", fold)
                c["chosen_by_inner_cv"] = c.threshold == t
                held.append(c)
    pd.concat(curves).round(4).to_csv(OUT / "inner_f1_curves.csv", index=False)
    ch = pd.DataFrame(chosen)
    ch.to_csv(OUT / "thresholds.csv", index=False)
    pd.concat(held).round(4).to_csv(OUT / "heldout_threshold_curves.csv", index=False)
    print(ch[["outer_fold", "merge", "chosen_threshold", "inner_mean_f1_at_chosen",
              "inner_mean_f1_at_0.3"]].to_string(index=False))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
