"""Candidate packages (task D-2) and reviewer labels (task D-3)."""

import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import pytest

from aerialrace.config import PROJECT_ROOT
from aerialrace.events.package import make_items, make_package, quality_marks, simple_render
from aerialrace.video import H264Writer

FPS = 10.0


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _video(path, n=60):
    with H264Writer(path, FPS) as w:
        for i in range(n):
            img = np.full((96, 128, 3), 80, np.uint8)
            img[40:56, (2 * i) % 110 : (2 * i) % 110 + 16] = (0, 0, 255)
            w.write(img)
    return path


def _cands():
    return [
        {"start_s": 4.0, "peak_s": 4.5, "end_s": 5.0, "score": 0.9, "v_ref": 20.0, "v_min": 0.5,
         "q_v": 1.0, "background_check": {"verdict": "something there (possibly a stopped car)"}},
        {"start_s": 1.0, "peak_s": 1.2, "end_s": 1.5, "score": 0.5, "v_ref": 18.0, "v_min": 2.0,
         "q_v": 0.9},
    ]  # fmt: skip


def test_quality_marks_cover_the_candidate_frames():
    invalid = np.zeros(20, bool)
    invalid[5:7] = True
    flags = {"parked": np.zeros(20, bool), "jump": np.zeros(20, bool)}
    flags["jump"][6] = True
    q = quality_marks(4, 7, invalid, flags, "verdict", None)
    assert q == {"registration_invalid_fraction": 0.5, "monitor_events": ["jump"],
                 "background_check": "verdict", "in_zone_fraction": None}  # fmt: skip
    assert quality_marks(0, 3)["monitor_events"] is None  # no monitor: not "no events"


def test_every_candidate_gets_json_thumb_and_clip(tmp_path):
    video = _video(tmp_path / "v.mp4")
    t = np.arange(60) / FPS
    items = make_items("shot", "M-auto / C2 / RTS-smoothed", _cands(), t, "px_ref/s")
    assert [it.cid for it in items] == ["shot_c000", "shot_c001"]  # ordered by start time
    assert items[0].record["background_check"] is None and items[1].record["v_min"] == 0.5
    render = simple_render(t, np.full(60, 10.0), [(1.0, 1.5), (4.0, 5.0)], width=128)
    root = tmp_path / "candidates"
    (root / "shot_c009").mkdir(parents=True)  # a candidate of an older run
    (root / "shot_c009" / "candidate.json").write_text("{}")
    (root / "review_labels.csv").write_text("candidate_id,label\nshot_c009,true_stop\n")
    table = make_package(root, items, video, FPS, render, 60, context_s=1.0)
    assert list(table["candidate_id"]) == ["shot_c000", "shot_c001"]
    assert not (root / "shot_c009").exists() and (root / "review_labels.csv").exists()
    for cid in ("shot_c000", "shot_c001"):
        d = root / cid
        assert (d / "thumb.jpg").stat().st_size > 0 and (d / "clip.mp4").stat().st_size > 0
    rec = json.loads((root / "shot_c001" / "candidate.json").read_text())
    assert rec["clip_frames"] == [30, 60 - 1] and rec["reviewer_label"] is None
    assert rec["clip_start_s"] == pytest.approx(3.0, abs=0.11)
    assert set(pd.read_csv(root / "candidates.csv").columns) >= {"score", "monitor_events"}
    make_package(root, items[:1], video, FPS, render, 60, clips=False)
    assert not (root / "shot_c000" / "clip.mp4").exists()  # clips off: no stale clip left
    assert json.loads((root / "shot_c000" / "candidate.json").read_text())["clip"] is None


def test_reviewer_labels_and_precision_after_review(tmp_path):
    tool = _script("review_candidates")
    root = tmp_path / "candidates"
    for k, (a, b) in enumerate([(1.0, 2.0), (4.0, 5.0), (7.0, 8.0)]):
        d = root / f"shot_c{k:03d}"
        d.mkdir(parents=True)
        d.joinpath("candidate.json").write_text(json.dumps({
            "candidate_id": d.name, "shot": "shot", "configuration": "M-auto / C2 / RTS-smoothed",
            "start_s": a, "end_s": b}))  # fmt: skip
    pkg = tool.Package(root)
    with pytest.raises(ValueError, match="reviewer"):
        pkg.label(0, "true_stop", "", "")
    pkg.label(0, "true_stop", "", "Person")
    pkg.label(1, "false_alarm", "tracker on a parked car", "Person")
    pkg.label(2, "cannot_determine", "", "Person")
    pkg.label(1, "false_alarm", "tracker parked on scenery", "Person")  # changed: one row each
    labels = pd.read_csv(root / "review_labels.csv")
    assert list(labels["candidate_id"]) == ["shot_c000", "shot_c001", "shot_c002"]
    assert labels.loc[1, "apparent_cause"] == "tracker parked on scenery"
    s = tool.summary([root])
    assert (s["true_stop"], s["false_alarm"], s["cannot_determine"], s["unlabelled"]) == (
        1,
        1,
        1,
        0,
    )
    assert s["precision_after_review"] == pytest.approx(0.5)  # cannot_determine left out
    # a rebuilt package whose candidate moved: its old label no longer applies
    (root / "shot_c001" / "candidate.json").write_text(json.dumps({
        "candidate_id": "shot_c001", "shot": "shot", "configuration": "M-auto / C2 / RTS-smoothed",
        "start_s": 4.5, "end_s": 5.5}))  # fmt: skip
    s = tool.summary([root])
    assert s["stale"] == ["shot_c001"] and s["unlabelled"] == 1
