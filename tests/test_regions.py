"""Scene regions: mask format, review rules, box tags (nothing dropped), metrics, refusals."""

import importlib.util
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from aerialrace import regions as R
from aerialrace.config import PROJECT_ROOT
from aerialrace.region_store import VideoDir, load_split, reviewed_frames


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _record(w=100, h=60):
    rec = R.new_record("v.mp4", 7, "img.jpg", (w, h))
    rec["shapes"] = [
        {"label": "runoff_grass", "points": [[0, 0], [99, 0], [99, 59], [0, 59]]},
        {"label": "track", "points": [[0, 20], [99, 20], [99, 39], [0, 39]]},
    ]
    return rec


def test_unlabelled_is_the_default_and_later_shapes_win():
    empty = R.rasterise(R.new_record("v", 0, "i", (40, 30)))
    assert (empty == R.UNLABELLED).all()  # never background by default
    m = R.rasterise(_record())
    assert m[10, 50] == R.BY_NAME["runoff_grass"].id and m[30, 50] == R.BY_NAME["track"].id
    with pytest.raises(R.RegionError):
        R.class_id("background")


def test_only_a_named_reviewer_makes_a_mask_reviewed_and_edits_void_it(tmp_path):
    rec = _record()
    with pytest.raises(R.RegionError):
        R.approve(rec, " ")
    with pytest.raises(R.RegionError):
        R.approve(R.new_record("v", 0, "i", (10, 10)), "A")  # nothing labelled
    R.approve(rec, "Reviewer A")
    m = R.save_record(rec, tmp_path / "r.json", tmp_path / "r.png")
    assert R.usable_for_training(rec, m)
    rec["shapes"].append({"label": "pit", "points": [[0, 0], [9, 0], [9, 9]]})
    with pytest.raises(R.RegionError):  # a reviewed record cannot be edited silently
        R.save_record(rec, tmp_path / "r.json", tmp_path / "r.png")
    assert not R.usable_for_training(rec, R.rasterise(rec))
    R.reopen(rec, "A", "fix")
    assert rec["status"] == R.IN_PROGRESS and rec["reviewer"] == ""


def test_box_tags_keep_every_row_use_bottom_centre_and_flag_low_confidence():
    labels = np.full((60, 100), R.UNLABELLED, np.uint8)
    labels[40:, :] = R.BY_NAME["parking_paddock"].id
    labels[:40, :] = R.BY_NAME["runoff_grass"].id
    conf = np.ones(labels.shape, np.float32)
    conf[:40, 50:] = 0.2
    rows = [
        {"frame": 7, "x": 10, "y": 30, "w": 10, "h": 20, "keep": "a"},  # bottom (15, 50): parking
        {"frame": 7, "x": 10, "y": 5, "w": 10, "h": 10, "keep": "b"},  # bottom (15, 15): runoff
        {"frame": 7, "x": 70, "y": 5, "w": 10, "h": 10, "keep": "c"},  # runoff, conf 0.2
        {"frame": 8, "x": 10, "y": 5, "w": 10, "h": 10, "keep": "d"},  # frame not segmented
    ]
    out = R.tag_boxes(rows, {7: (labels, conf)}, min_conf=0.5)
    assert [r["keep"] for r in out] == ["a", "b", "c", "d"]  # nothing dropped or reordered
    assert [r["region_class"] for r in out] == [
        "parking_paddock", "runoff_grass", "uncertain", "not_segmented",
    ]  # fmt: skip
    assert out[0]["region_point"] == "bottom_centre" and out[0]["region_y"] == 50
    assert out[2]["region_raw_class"] == "runoff_grass"
    assert rows[0] == {"frame": 7, "x": 10, "y": 30, "w": 10, "h": 20, "keep": "a"}  # unchanged


def test_metrics_ignore_unlabelled_and_uncertain_truth():
    gt = np.full((10, 10), R.UNLABELLED, np.uint8)
    gt[:5] = 0  # track
    gt[5:8] = 1  # runoff
    gt[8:] = R.UNCERTAIN
    pred = np.zeros((10, 10), np.uint8)
    pred[5:7] = 1
    pred[7] = 3  # one runoff row predicted parking
    sc = R.per_class_scores(R.confusion(gt, pred))
    assert sc["track"]["iou"] == 1.0  # the uncertain rows predicted "track" are ignored
    assert sc["runoff_grass"]["gt_pixels"] == 30
    assert sc["runoff_grass"]["iou"] == pytest.approx(20 / 30, abs=1e-4)  # rounded to 4 places
    assert sc["runoff_grass"]["dice"] == pytest.approx(40 / 50, abs=1e-4)
    assert sc["pit"]["iou"] is None  # absent class: undefined, not zero


def test_split_by_video_and_only_reviewed_frames(tmp_path):
    (tmp_path / "s.yaml").write_text(yaml.safe_dump({"train": ["a"], "val": ["a"]}))
    with pytest.raises(R.RegionError):
        load_split(tmp_path / "s.yaml")
    vd = VideoDir(tmp_path, "a")
    img = np.zeros((60, 100, 3), np.uint8)
    for f, approve in ((0, True), (24, False)):
        vd.frame_path(f).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(vd.frame_path(f)), img)
        rec = _record()
        rec["frame"] = f
        rec["status"] = R.DRAFT
        if approve:
            R.approve(rec, "Reviewer")
        vd.save(rec, "test", "made")
    usable, refused = reviewed_frames(tmp_path, ["a"])
    assert [u["frame"] for u in usable] == [0] and refused[0]["why"] == f"status {R.DRAFT}"
    man = pd.read_csv(tmp_path / "a" / "manifest.csv")
    assert list(man.status) == [R.REVIEWED, R.DRAFT] and (tmp_path / "a" / "changes.csv").exists()


def test_annotation_session_edits_then_saves_as_not_reviewed():
    ann = _script("annotate_regions")
    rec = R.new_record("v", 0, "i", (100, 60))
    ses = ann.Session(rec, "Annotator")
    ses.label = "fixed_scene"
    ses.fill_background()
    ses.label = "track"
    for p in ((0, 20), (99, 20), (99, 39)):
        ses.add_point(*p)
    assert ses.close() and ses.dirty
    out = ses.finish()
    m = R.rasterise(out)
    assert out["status"] == R.IN_PROGRESS and m[0, 0] == R.BY_NAME["fixed_scene"].id
    assert (m == R.BY_NAME["track"].id).any()
    R.approve(out, "Reviewer")
    with pytest.raises(R.RegionError):
        ann.Session(out, "Annotator")  # reviewed: reopen before editing


def test_scripts_refuse_without_reviewed_masks_or_model(tmp_path):
    vd = VideoDir(tmp_path, "v")
    vd.frame_path(0).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(vd.frame_path(0)), np.zeros((60, 100, 3), np.uint8))
    rec = _record()
    rec["frame"] = 0
    vd.save(rec, "test", "made")  # status unlabelled-with-shapes: not reviewed
    r = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "eval_regions.py"),
                        "--root", str(tmp_path), "--video", "v", "--pred-dir", str(tmp_path),
                        "--out-dir", str(tmp_path / "e")],
                       capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 3 and "BLOCKED" in r.stdout
    r = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "segment_regions.py"),
                        "--backend", "onnx", "--model", str(tmp_path / "none.onnx"),
                        "--frames-dir", str(vd.dir / "frames"),
                        "--out-dir", str(tmp_path / "o")],
                       capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 2 and "NO SEGMENTATION MODEL" in r.stdout


def test_eraser_shapes_and_recorded_review_date():
    rec = _record()
    rec["shapes"].append({"label": "unlabelled", "points": [[0, 0], [20, 0], [20, 10], [0, 10]]})
    m = R.rasterise(rec)
    assert m[5, 5] == R.UNLABELLED and m[30, 50] == R.BY_NAME["track"].id  # overlay erased
    R.approve(rec, "Yuxuan Wei", reviewed_on="2026-10-17", note="confirmed in chat")
    assert rec["reviewed_at"] == "2026-10-17" and rec["reviewer"] == "Yuxuan Wei"
    assert "confirmed in chat" in rec["history"][-1]["what"]
    assert R.usable_for_training(rec, m)
