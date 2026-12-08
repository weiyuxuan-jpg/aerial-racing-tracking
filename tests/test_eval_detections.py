"""Per-video box scoring (scripts/eval_detections.py) and the annotation template, on toy tables."""

import importlib.util
import subprocess
import sys

import pandas as pd
import pytest

from aerialrace.config import PROJECT_ROOT


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


E = _script("eval_detections")


def _truth(rows, annotator="A"):
    cols = ["video", "frame", "x", "y", "w", "h", "visibility", "annotator"]
    return pd.DataFrame([("v.mp4", *r, annotator) for r in rows], columns=cols)


def _pred(rows):
    return pd.DataFrame(rows, columns=["frame", "x", "y", "w", "h", "score"])


def test_counts_hits_misses_false_boxes_and_empty_frames():
    truth = _truth(
        [
            (0, 100, 100, 80, 40, "full"),
            (0, 400, 100, 80, 40, "partial"),
            (1, None, None, None, None, None),  # a frame with no car
        ]
    )
    pred = _pred(
        [
            (0, 104, 102, 80, 40, 0.9),  # hit
            (0, 700, 100, 80, 40, 0.8),  # false box
            (1, 10, 10, 50, 50, 0.7),  # false box on the empty frame
        ]
    )
    r = E.evaluate(truth, pred, 0.5)
    assert (r["true_positives"], r["misses"], r["false_boxes"]) == (1, 1, 2)
    assert r["recall"] == 0.5 and r["precision"] == pytest.approx(1 / 3, abs=1e-3)
    assert r["frames_scored"] == 2 and r["false_boxes_per_frame"] == 1.0
    assert r["recall_by_visibility"] == {"full": 1.0, "partial": 0.0}
    assert r["human_reference"]


def test_one_prediction_matches_one_car_and_small_cars_use_the_centre():
    truth = _truth([(0, 100, 100, 20, 12, "full"), (0, 400, 100, 80, 40, "full")])
    # small car: IoU < 0.5 but centre inside; two boxes on the big car: one is a duplicate
    pred = _pred(
        [(0, 104, 103, 20, 12, 0.9), (0, 402, 100, 80, 40, 0.9), (0, 398, 101, 80, 40, 0.8)]
    )
    r = E.evaluate(truth, pred, 0.5)
    assert r["true_positives"] == 2 and r["false_boxes"] == 1
    assert r["recall_by_size"] == {"small": 1.0, "medium": 1.0}


def test_missing_annotator_means_not_a_human_reference():
    r = E.evaluate(_truth([(0, 100, 100, 80, 40, "full")], annotator=""), _pred([]), 0.5)
    assert not r["human_reference"] and r["boxes_or_frames_without_annotator"] == 2
    assert r["recall"] == 0.0 and r["precision"] is None


def test_cli_refuses_a_video_that_is_not_in_the_truth_table(tmp_path):
    t, p = tmp_path / "t.csv", tmp_path / "p.csv"
    _truth([(0, 100, 100, 80, 40, "full")]).to_csv(t, index=False)
    _pred([(0, 100, 100, 80, 40, 0.9)]).assign(source="motion").to_csv(p, index=False)
    script = str(PROJECT_ROOT / "scripts" / "eval_detections.py")
    run = [sys.executable, script, "--truth", str(t), "--pred", str(p)]
    bad = subprocess.run([*run, "--video", "other.mp4"], capture_output=True, text=True)
    assert bad.returncode != 0 and "one video at a time" in bad.stderr
    # motion boxes are not scored as detections unless asked for
    ok = subprocess.run([*run, "--video", "v.mp4"], capture_output=True, text=True)
    assert ok.returncode == 0 and "not car detections" in ok.stdout and '"recall": 0.0' in ok.stdout
    mov = subprocess.run(
        [*run, "--video", "v.mp4", "--source", "motion"], capture_output=True, text=True
    )
    assert '"recall": 1.0' in mov.stdout


def test_ap_f1_and_matched_iou_at_an_operating_threshold():
    truth = _truth([(0, 100, 100, 80, 40, "full"), (1, 100, 100, 80, 40, "full")])
    pred = _pred(
        [
            (0, 100, 100, 80, 40, 0.9),  # exact hit
            (0, 600, 100, 80, 40, 0.8),  # false box
            (1, 110, 100, 80, 40, 0.2),  # hit, but below the operating threshold
        ]
    )
    r = E.evaluate(truth, pred, 0.5, score=0.3)
    assert (r["true_positives"], r["false_boxes"], r["misses"]) == (1, 1, 1)
    assert r["f1"] == 0.5 and r["matched_iou_mean"] == 1.0
    # all predictions: TP, FP, TP -> precision 1 at recall 0.5, 2/3 at recall 1
    assert r["ap"] == pytest.approx(0.5 * 1 + 0.5 * 2 / 3, abs=1e-3)
    assert E.average_precision([], [], 3) == 0.0 and E.average_precision([0.5], [1], 0) is None


def test_each_prediction_takes_the_best_overlapping_car():
    # two cars side by side; the first prediction overlaps both, more the second one
    truth = _truth([(0, 100, 100, 80, 40, "full"), (0, 150, 100, 80, 40, "full")])
    pred = _pred([(0, 140, 100, 80, 40, 0.9), (0, 100, 100, 80, 40, 0.8)])
    r = E.evaluate(truth, pred, 0.3, centre_rule=False)
    assert r["true_positives"] == 2 and r["false_boxes"] == 0


def test_class_filter_and_cross_class_nms_and_bom_tables(tmp_path):
    p = tmp_path / "p.csv"
    rows = [(0, 100, 100, 80, 40, 0.9), (0, 102, 100, 80, 40, 0.7), (0, 400, 100, 80, 40, 0.6)]
    df = _pred(rows).assign(label=["car", "truck", "bench"], source="detector:x")
    df.to_csv(p, index=False, encoding="utf-8-sig")
    got = E.load_pred(p, "detector", ["car", "truck"], 0.0, 0.5)
    assert list(got.label) == ["car"]  # the overlapping truck box is merged, the bench dropped
    t = tmp_path / "t.csv"
    _truth([(0, 100, 100, 80, 40, "full")]).to_csv(t, index=False, encoding="utf-8-sig")
    script = str(PROJECT_ROOT / "scripts" / "eval_detections.py")
    run = subprocess.run(
        [sys.executable, script, "--truth", str(t), "--pred", str(p), "--video", "v.mp4",
         "--classes", "car,truck", "--nms-iou", "0.5", "--out", str(tmp_path / "r.json")],
        capture_output=True,
        text=True,
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    assert '"precision": 1.0' in run.stdout and (tmp_path / "r_preds.csv").exists()


def test_contained_partial_boxes_can_be_suppressed_as_a_variant():
    pred = _pred(
        [(0, 100, 100, 200, 100, 0.9), (0, 110, 110, 60, 50, 0.8), (0, 400, 100, 80, 40, 0.7)]
    )
    kept = E.suppress_contained(pred, 0.8)
    assert list(kept.x) == [100, 400]  # the partial box inside the big one is gone
    assert len(E.suppress_contained(pred, 1.01)) == 3
