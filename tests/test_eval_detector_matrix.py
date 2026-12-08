"""scripts/eval_detector_matrix.py: --score moves the main settings' threshold (default 0.3)."""

import json
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd

from aerialrace.config import PROJECT_ROOT

SCRIPT = str(PROJECT_ROOT / "scripts" / "eval_detector_matrix.py")


def _toy_run(tmp_path):
    truth = tmp_path / "truth.csv"
    pd.DataFrame(
        [("toy.mp4", 0, 100, 100, 40, 20, "full", "A", "A"),
         ("toy.mp4", 0, 300, 100, 40, 20, "full", "A", "A")],
        columns=["video", "frame", "x", "y", "w", "h", "visibility", "annotator", "checked_by"],
    ).to_csv(truth, index=False)  # fmt: skip
    run = tmp_path / "run"
    run.mkdir()
    pd.DataFrame(
        [("toy.mp4", 0, 100, 100, 40, 20, 0.9, "car", "detector", True),
         ("toy.mp4", 0, 300, 100, 40, 20, 0.4, "car", "detector", True),
         ("toy.mp4", 0, 500, 300, 40, 20, 0.35, "car", "detector", True)],
        columns=["video", "frame", "x", "y", "w", "h", "score", "label", "source", "labelled"],
    ).to_csv(run / "detections.csv", index=False)  # fmt: skip
    (run / "run.json").write_text(json.dumps({"video": "toy.mp4", "model": {"name": "toy"}}))
    frames = tmp_path / "frames"
    frames.mkdir()
    cv2.imwrite(str(frames / "000000.jpg"), np.zeros((480, 640, 3), np.uint8))
    return truth, run, frames


def _matrix(truth, run, frames, *extra):
    cmd = [sys.executable, SCRIPT, "--truth", str(truth), "--run-dir", str(run),
           "--frames-dir", str(frames), *extra]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT_ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    car = json.loads((run / "eval_car.json").read_text(encoding="utf-8"))
    causes = json.loads((run / "review_car" / "causes.json").read_text(encoding="utf-8"))
    sweep = json.loads((run / "eval_car_s0.5.json").read_text(encoding="utf-8"))
    return car, causes, sweep


def test_default_threshold_is_unchanged(tmp_path):
    car, causes, _ = _matrix(*_toy_run(tmp_path))
    assert car["score_threshold"] == 0.3
    assert (car["true_positives"], car["false_boxes"], car["misses"]) == (2, 1, 0)
    assert causes["false_causes"] == {"background": 1}


def test_score_moves_main_settings_and_reviews_only(tmp_path):
    car, causes, sweep = _matrix(*_toy_run(tmp_path), "--score", "0.5")
    assert car["score_threshold"] == 0.5
    assert (car["true_positives"], car["false_boxes"], car["misses"]) == (1, 0, 1)
    assert causes["miss_causes"] == {"below_threshold": 1}
    assert sweep["score_threshold"] == 0.5  # the fixed sweep still runs
    metrics = pd.read_csv(tmp_path / "run" / "metrics.csv")
    main = metrics.set_index("setting").score_threshold
    assert main["car"] == main["vehicle"] == main["car_iou03"] == 0.5
    assert main["car@0.1"] == 0.1
