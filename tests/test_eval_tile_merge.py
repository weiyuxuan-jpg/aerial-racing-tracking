"""scripts/eval_tile_merge.py on a toy run: it checks the run's own merge, nms or contained."""

import json
import subprocess
import sys

import pandas as pd

from aerialrace import detection as D
from aerialrace.config import PROJECT_ROOT

SCRIPT = str(PROJECT_ROOT / "scripts" / "eval_tile_merge.py")
FRAME = (1600, 1000)
RAW = [  # pass, tile (x, y, w, h), box, score: a large car cut by the tile at x 0..640
    ("tile", (0, 0, 640, 640), (560, 400, 80, 200), 0.5),
    ("tile", (480, 0, 640, 640), (560, 400, 300, 200), 0.9),
    ("full", (0, 0, *FRAME), (560, 400, 300, 200), 0.9),
]


def _run(tmp_path, merge):
    run = tmp_path / merge
    run.mkdir()
    raw = [
        {"video": "toy.mp4", "frame": 0, "pass": p, "tile_x": t[0], "tile_y": t[1],
         "tile_w": t[2], "tile_h": t[3], "x": b[0], "y": b[1], "w": b[2], "h": b[3],
         "score": s, "label": "car", "source": "detector:toy"}
        for p, t, b, s in RAW
    ]  # fmt: skip
    pd.DataFrame(raw).to_csv(run / "raw_boxes.csv", index=False)
    spec = D.DetectorSpec(weights="x", tile=640, tile_overlap=0.25, class_aware_nms=True,
                          tile_merge=merge)  # fmt: skip
    found = [
        D.TileBox(D.Detection(b, s, "car", "detector:toy"), t if p == "tile" else None)
        for p, t, b, s in RAW
    ]
    dets = [
        {"video": "toy.mp4", "frame": 0, "x": d.box[0], "y": d.box[1], "w": d.box[2],
         "h": d.box[3], "score": d.score, "label": d.label, "source": d.source, "labelled": True}
        for d in D.merge_tile_boxes(found, spec, FRAME)
    ]  # fmt: skip
    pd.DataFrame(dets).to_csv(run / "detections.csv", index=False)
    meta = {
        "video": "toy.mp4",
        "frame_size": list(FRAME),
        "labelled_frames": [0],
        "model": {"name": "toy", "weights": "x"},
        "inference": {"tile": 640, "tile_overlap": 0.25, "full_frame": True,
                      "merge": "per-class NMS at IoU 0.5 over tiles + full frame, then clip",
                      "tile_merge": merge, "contained_frac": 0.8, "border_margin": 4.0,
                      "large_frac": 0.25, "score_floor": 0.05},
    }  # fmt: skip
    (run / "run.json").write_text(json.dumps(meta))
    truth = tmp_path / "truth.csv"
    pd.DataFrame(
        [("toy.mp4", 0, 560, 400, 300, 200, "full", "A", "A")],
        columns=["video", "frame", "x", "y", "w", "h", "visibility", "annotator", "checked_by"],
    ).to_csv(truth, index=False)
    cmd = [sys.executable, SCRIPT, "--truth", str(truth), "--run-dir", str(run),
           "--merges", "nms,border"]  # fmt: skip
    return run, subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT_ROOT)


def test_contained_and_nms_runs_are_both_checked_and_scored(tmp_path):
    for merge in ("contained", "nms"):
        run, r = _run(tmp_path, merge)
        assert r.returncode == 0, r.stdout + r.stderr
        t = pd.read_csv(run / "tile_merge.csv")
        car = t[t["setting"] == "car"].set_index("merge")
        assert car.at["nms", "false_boxes"] == 1  # the partial box
        assert car.at["border", "false_boxes"] == 0
        assert set(car.index) == {"nms", "border", merge}  # the run's own merge is added


def test_a_run_its_own_merge_does_not_reproduce_is_refused(tmp_path):
    run, _ = _run(tmp_path, "contained")
    meta = json.loads((run / "run.json").read_text())
    meta["inference"]["tile_merge"] = "nms"  # claims nms, but holds contained detections
    (run / "run.json").write_text(json.dumps(meta))
    cmd = [sys.executable, SCRIPT, "--truth", str(tmp_path / "truth.csv"), "--run-dir", str(run)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT_ROOT)
    assert r.returncode == 1 and "NO MATCH" in r.stdout
