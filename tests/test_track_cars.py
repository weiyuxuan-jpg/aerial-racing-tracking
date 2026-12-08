"""scripts/track_cars.py: no silent fallback without a detector, and --export to a single-target
draft that the existing real_shots tools can load."""

import importlib.util
import json
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd

from aerialrace.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config


def _script():
    spec = importlib.util.spec_from_file_location(
        "track_cars", PROJECT_ROOT / "scripts" / "track_cars.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_detector_source_without_weights_stops_and_writes_nothing(tmp_path):
    video = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for _ in range(5):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    out = tmp_path / "out"
    script = str(PROJECT_ROOT / "scripts" / "track_cars.py")
    for extra in ([], ["--detector-weights", str(tmp_path / "missing.onnx")]):
        run = subprocess.run(
            [sys.executable, script, str(video), "--shot", "t", "--source", "detector",
             "--out-dir", str(out), *extra],
            capture_output=True,
            text=True,
        )  # fmt: skip
        assert run.returncode == 2 and "NO DETECTOR" in run.stdout
        assert not out.exists()


def test_export_writes_a_loadable_single_target_draft(tmp_path, monkeypatch):
    mod = _script()
    monkeypatch.setattr(mod, "PROJECT_ROOT", tmp_path)
    (tmp_path / "configs" / "generated").mkdir(parents=True)
    base = tmp_path / "base.yaml"
    base.write_text(
        f"extends: {DEFAULT_CONFIG}\n"
        "multi_shots:\n  clip:\n    video: v.mp4\n    registration: {direct: {max_rms_px: 3.0}}\n",
        encoding="utf-8",
    )
    out = tmp_path / "multi" / "clip"
    out.mkdir(parents=True)
    rows = [
        (4, 7, 100, 50, 40, 20, False, ""),
        (5, 7, 104, 50, 40, 20, True, ""),
        (6, 7, 108, 50, 40, 20, True, "resumed"),
    ]
    cols = ["frame", "track_id", "x", "y", "w", "h", "matched", "reasons"]
    pd.DataFrame(rows, columns=cols).to_csv(out / "tracks.csv", index=False)
    summ = {"source": "motion", "video": "v.mp4", "overlay_boxes": [[1.0, 2.0, 3.0, 4.0]]}
    (out / "summary.json").write_text(json.dumps(summ), encoding="utf-8")

    path = mod.export_track(out, "clip", 7, base, force=False)
    text = path.read_text(encoding="utf-8")
    assert "MOVING-OBJECT track" in text and "resumed" in text
    shot = load_config(path)["real_shots"]["clip_track7"]
    assert shot["init_frame"] == 5 and shot["init_box"] == [104, 50, 40, 20]
    assert shot["approx_px_per_m"] is None and shot["car_size_m"] is None
    assert shot["registration"] == {"direct": {"max_rms_px": 3.0}}
    assert shot["overlay_boxes"] == [[1, 2, 3, 4]]
    assert "shot01" in load_config(path)["real_shots"]  # the base's entries are still there
