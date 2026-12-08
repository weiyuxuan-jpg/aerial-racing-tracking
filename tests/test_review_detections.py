"""scripts/review_detections.py cause rules and scripts/detect_frames.py refusals, on toy data."""

import importlib.util
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd

from aerialrace.config import PROJECT_ROOT


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


R = _script("review_detections")
COLS = ["x", "y", "w", "h", "score", "label"]


def _boxes(rows):
    return pd.DataFrame(rows, columns=COLS)


def _truth(x, y, w, h, match_score=float("nan"), visibility="full"):
    return pd.Series(
        {"x": x, "y": y, "w": w, "h": h, "match_score": match_score, "visibility": visibility}
    )


def test_miss_causes_in_order():
    none = _boxes([])
    cars = [(100, 100, 40, 20), (150, 100, 40, 20)]
    assert R.miss_cause(_truth(100, 100, 40, 20, 0.2), none, none, 0.5, True, cars)[0] == (
        "below_threshold"
    )
    other = _boxes([(100, 100, 40, 20, 0.6, "truck")])
    assert R.miss_cause(_truth(100, 100, 40, 20), none, other, 0.5, True, cars) == (
        "other_class",
        "truck 0.60",
    )
    merged = _boxes([(95, 95, 100, 30, 0.8, "car")])  # covers both cars' centres
    assert R.miss_cause(_truth(100, 100, 40, 20), merged, none, 0.5, True, cars)[0] == "merged"
    loose = _boxes([(115, 100, 40, 20, 0.8, "car")])
    assert R.miss_cause(_truth(100, 100, 40, 20), loose, none, 0.5, False, cars)[0] == "loose_box"
    assert R.miss_cause(_truth(100, 100, 12, 8), none, none, 0.5, True, cars)[0] == "tiny"
    hid = _truth(100, 100, 40, 20, visibility="partial")
    assert R.miss_cause(hid, none, none, 0.5, True, cars)[0] == "occluded"
    assert R.miss_cause(_truth(100, 100, 40, 20), none, none, 0.5, True, cars)[0] == (
        "not_detected"
    )


def test_false_box_causes_and_static_places():
    cars = [(100, 100, 40, 20), (150, 100, 40, 20)]
    p = pd.Series({"x": 95, "y": 95, "w": 100, "h": 30})
    assert R.false_cause(p, cars, [], cars) == "merged"
    p = pd.Series({"x": 104, "y": 100, "w": 30, "h": 20})
    assert R.false_cause(p, cars, [cars[0]], [cars[1]]) == "duplicate"
    p = pd.Series({"x": 500, "y": 500, "w": 30, "h": 20})
    assert R.false_cause(p, cars, [], cars) == "background"
    # a parked car seen on 3 frames while the camera pans 10 px per frame, and one moving box
    Hs = np.stack([np.array([[1.0, 0, 10 * k], [0, 1, 0], [0, 0, 1]]) for k in range(4)])
    fp = pd.DataFrame(
        [(0, 300, 50), (1, 290, 50), (2, 280, 50), (3, 900, 400)], columns=["frame", "x", "y"]
    ).assign(w=20.0, h=10.0)
    assert list(R.mark_static(fp, Hs, 5.0)) == [True, True, True, False]


def test_detect_frames_refuses_mixed_videos_and_missing_model(tmp_path):
    t = tmp_path / "t.csv"
    pd.DataFrame({"video": ["a.mp4", "b.mp4"], "frame": [0, 0]}).to_csv(t, index=False)
    script = str(PROJECT_ROOT / "scripts" / "detect_frames.py")
    base = [sys.executable, script, "--truth", str(t), "--out-dir", str(tmp_path / "o")]
    mixed = subprocess.run([*base, "--weights", "m.onnx"], capture_output=True, text=True)
    assert mixed.returncode != 0 and "one video" in mixed.stderr
    pd.DataFrame({"video": ["a.mp4"], "frame": [0]}).to_csv(t, index=False)
    nomodel = subprocess.run(
        [*base, "--weights", str(tmp_path / "none.onnx")], capture_output=True, text=True
    )
    assert nomodel.returncode == 2 and "NO DETECTOR" in nomodel.stdout
    assert not (tmp_path / "o").exists()


def test_review_handles_false_boxes_on_confirmed_empty_frames(tmp_path):
    E = _script("eval_detections")
    frames = tmp_path / "frames"
    frames.mkdir()
    for f in (0, 1):
        cv2.imwrite(str(frames / f"{f:06d}.jpg"), np.zeros((60, 80, 3), np.uint8))
    truth = pd.DataFrame(
        {"video": ["v", "v"], "frame": [0, 1], "x": [10, None], "y": [10, None], "w": [20, None],
         "h": [10, None], "annotator": ["a", "a"]}
    )  # fmt: skip
    tpath = tmp_path / "t.csv"
    truth.to_csv(tpath, index=False)
    dets = pd.DataFrame(
        {"frame": [0, 1], "x": [10, 40], "y": [10, 30], "w": [20, 20], "h": [10, 10],
         "score": [0.9, 0.8], "label": ["car", "car"], "source": ["detector:x", "detector:x"]}
    )  # fmt: skip
    dpath = tmp_path / "d.csv"
    dets.to_csv(dpath, index=False)
    out = tmp_path / "eval_car.json"
    r = E.evaluate(truth, dets, 0.5, 0.3)
    assert r["false_boxes"] == 1 and r["frames_scored"] == 2
    run = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "eval_detections.py"),
         "--truth", str(tpath), "--pred", str(dpath), "--video", "v", "--classes", "car",
         "--out", str(out)],
        capture_output=True, text=True,
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    review = str(PROJECT_ROOT / "scripts" / "review_detections.py")
    run = subprocess.run(
        [sys.executable, review, "--truth", str(tpath), "--dets", str(dpath), "--eval", str(out),
         "--frames-dir", str(frames), "--out-dir", str(tmp_path / "rev")],
        capture_output=True, text=True,
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    assert (tmp_path / "rev" / "frames" / "000001.jpg").exists()
