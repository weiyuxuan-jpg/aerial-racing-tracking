"""scripts/make_finetune_manifest.py: video-level folds, refusals, frames without boxes."""

import json
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd

from aerialrace.config import PROJECT_ROOT

SCRIPT = str(PROJECT_ROOT / "scripts" / "make_finetune_manifest.py")


def _video(root, name, frames, boxed, checked="Yuxuan Wei", size=(64, 48)):
    d = root / name
    (d / "frames").mkdir(parents=True)
    for f in frames:
        cv2.imwrite(str(d / "frames" / f"{f:06d}.jpg"), np.zeros((size[1], size[0], 3), np.uint8))
    base = {"x": 1, "y": 1, "w": 10, "h": 8, "checked_by": checked, "review_status": "checked"}
    rows = [{"video": f"{name}.mov", "frame": f, "annotator": "test"} | base for f in boxed]
    pd.DataFrame(rows).to_csv(d / "boxes_ai_draft.csv", index=False)
    (d / "sampling.json").write_text(json.dumps({"width": 64, "height": 48, "fps": 25}))
    return d


def _run(out, *videos):
    args = [sys.executable, SCRIPT, "--out", str(out)]
    for name, d in videos:
        args += ["--video", f"{name}={d}"]
    return subprocess.run(args, capture_output=True, text=True)


def test_folds_are_by_video_and_frames_without_boxes_are_left_out(tmp_path):
    a = _video(tmp_path, "a", [0, 10, 20], [0, 10])
    b = _video(tmp_path, "b", [0, 5], [0, 5])
    r = _run(tmp_path / "m.json", ("a", a), ("b", b))
    assert r.returncode == 0, r.stderr
    m = json.loads((tmp_path / "m.json").read_text())
    va = next(v for v in m["videos"] if v["name"] == "a")
    assert va["labelled_frames"] == [0, 10] and va["excluded_frames"] == [20]
    folds = {f["fold"]: f for f in m["folds"]}
    assert folds["fold1"]["train"] == ["a"] and folds["fold1"]["val"] == ["b"]
    assert folds["fold2"]["train"] == ["b"] and folds["fold2"]["val"] == ["a"]
    assert folds["final"]["val"] == [] and folds["final"]["train_frames"] == 4


def test_unreviewed_tables_wrong_sizes_and_f1_start_are_refused(tmp_path):
    a = _video(tmp_path, "a", [0], [0], checked="")
    r = _run(tmp_path / "m.json", ("a", a))
    assert r.returncode != 0 and "checked_by" in (r.stdout + r.stderr)
    big = _video(tmp_path, "big", [0], [0], size=(80, 48))
    r = _run(tmp_path / "m.json", ("big", big))
    assert r.returncode != 0 and "sampling.json says" in (r.stdout + r.stderr)
    f1 = _video(tmp_path, "f1_start_crash", [0], [0])
    r = _run(tmp_path / "m.json", ("f1_start_crash", f1))
    assert r.returncode != 0 and "F1 Start" in (r.stdout + r.stderr)


def test_named_splits_groups_and_table_override(tmp_path):
    a = _video(tmp_path, "a", [0, 10], [0, 10])
    b = _video(tmp_path, "b", [0], [0])
    c = _video(tmp_path, "c", [0], [0])
    (c / "sampling.json").unlink()  # size taken from the JPGs
    alt = c / "reviewed.csv"
    (c / "boxes_ai_draft.csv").rename(alt)
    args = [sys.executable, SCRIPT, "--out", str(tmp_path / "m.json")]
    for n, d in (("a", a), ("b", b), ("c", c)):
        args += ["--video", f"{n}={d}"]
    args += ["--table", f"c={alt}", "--group", "a=venue1", "--group", "c=venue1"]
    args += ["--split", "s1:train=a,b:val=c", "--split", "s2:train=b:val=a,c"]
    r = subprocess.run(args, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    m = json.loads((tmp_path / "m.json").read_text())
    folds = {f["fold"]: f for f in m["folds"]}
    assert set(folds) == {"s1", "s2"}
    assert folds["s1"]["same_group_in_train_and_val"] == ["venue1"]
    assert folds["s2"]["same_group_in_train_and_val"] == []
    vc = next(v for v in m["videos"] if v["name"] == "c")
    assert vc["frame_size"] == [64, 48] and "JPG" in vc["frame_size_from"]
    bad = subprocess.run([*args[:-4], "--split", "x:train=a:val=a"], capture_output=True, text=True)
    assert bad.returncode != 0 and "both sides" in (bad.stdout + bad.stderr)


def test_solberg_is_refused(tmp_path):
    s = _video(tmp_path, "solberg_crash", [0], [0])
    r = _run(tmp_path / "m.json", ("solberg_crash", s))
    assert r.returncode != 0 and "licence" in (r.stdout + r.stderr)
