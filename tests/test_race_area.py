"""aerialrace.race_area and scripts/filter_race_area.py on toy configs (no video needed)."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from aerialrace.config import PROJECT_ROOT
from aerialrace.race_area import RaceAreaError, load_race_area

SCRIPT = str(PROJECT_ROOT / "scripts" / "filter_race_area.py")
LOT = [[0, 0], [100, 0], [100, 100], [0, 100]]


def _write(tmp_path, cfg, name="area.yaml"):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return p


def test_no_config_means_no_area():
    assert load_race_area(None) is None


def test_image_zones_exclude_and_include(tmp_path):
    cfg = {"coords": "image", "exclude": [{"name": "lot", "polygon": LOT}]}
    area = load_race_area(_write(tmp_path, cfg))
    assert area.zone_of(0, [[50, 50], [150, 50]]) == ["lot", None]
    cfg["include"] = [{"name": "track", "polygon": [[0, 0], [300, 0], [300, 300], [0, 300]]}]
    cfg["exclude"][0]["frames"] = [5, 9]  # the lot only counts on frames 5-9
    area = load_race_area(_write(tmp_path, cfg))
    assert area.zone_of(0, [[50, 50], [400, 50]]) == [None, "outside_include"]
    assert area.zone_of(7, [[50, 50]]) == ["lot"]


def test_reference_zones_follow_the_camera(tmp_path):
    H = np.stack([np.array([[1.0, 0, 10 * k], [0, 1, 0], [0, 0, 1]]) for k in range(3)])
    np.savez(tmp_path / "h.npz", H_C2=H)  # frame k -> reference: shift right by 10k
    cfg = {
        "coords": "reference",
        "homographies": {"file": str(tmp_path / "h.npz"), "key": "H_C2"},
        "exclude": [{"name": "lot", "polygon": LOT}],
    }
    area = load_race_area(_write(tmp_path, cfg))
    # the lot spans reference x 0-100, i.e. frame-2 x -20..80
    assert area.zone_of(2, [[75, 50], [90, 50]]) == ["lot", None]


def test_unusable_configs_are_refused(tmp_path):
    with pytest.raises(RaceAreaError, match="not found"):
        load_race_area(tmp_path / "none.yaml")
    with pytest.raises(RaceAreaError, match="homographies"):
        load_race_area(_write(tmp_path, {"coords": "reference", "exclude": []}))
    with pytest.raises(RaceAreaError, match=">= 3"):
        load_race_area(_write(tmp_path, {"exclude": [{"polygon": [[0, 0], [1, 1]]}]}))


def _dets(tmp_path):
    rows = [(0, 40, 40, 20, 10, 0.9, "car"), (0, 200, 40, 20, 10, 0.8, "car")]
    d = pd.DataFrame(rows, columns=["frame", "x", "y", "w", "h", "score", "label"])
    d.insert(0, "video", "v.mp4")
    p = tmp_path / "detections.csv"
    d.to_csv(p, index=False)
    return p


def test_filter_keeps_everything_without_an_area(tmp_path):
    out = tmp_path / "o"
    r = subprocess.run(
        [sys.executable, SCRIPT, "--dets", str(_dets(tmp_path)), "--out-dir", str(out)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0 and "nothing" not in r.stderr
    assert len(pd.read_csv(out / "detections_in_area.csv")) == 2
    assert json.loads((out / "area_summary.json").read_text())["removed"] == 0


def test_filter_splits_boxes_and_records_where(tmp_path):
    area = _write(tmp_path, {"coords": "image", "exclude": [{"name": "lot", "polygon": LOT}]})
    out = tmp_path / "o"
    base = [sys.executable, SCRIPT, "--dets", str(_dets(tmp_path)), "--out-dir", str(out)]
    r = subprocess.run([*base, "--race-area", str(area)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    kept = pd.read_csv(out / "detections_in_area.csv")
    gone = pd.read_csv(out / "detections_outside_area.csv")
    assert list(kept.x) == [200] and list(gone.zone) == ["lot"] and gone.cx[0] == 50
    # a truth box inside an excluded zone stops the run before anything is written
    t = tmp_path / "t.csv"
    pd.DataFrame(
        {"video": ["v.mp4"], "frame": [0], "x": [45], "y": [45], "w": [20], "h": [10]}
    ).to_csv(t, index=False)
    out2 = tmp_path / "o2"
    base2 = [*base[:-1], str(out2), "--race-area", str(area), "--truth", str(t)]
    r = subprocess.run(base2, capture_output=True, text=True)
    assert r.returncode == 3 and "TRUTH OUTSIDE AREA" in r.stdout
    assert not (out2 / "detections_in_area.csv").exists()
    bad = _write(tmp_path, {"coords": "reference", "exclude": []}, "bad.yaml")
    r = subprocess.run([*base, "--race-area", str(bad)], capture_output=True, text=True)
    assert r.returncode == 2 and "Nothing was filtered" in r.stdout


def test_tag_mode_keeps_every_box_and_truth_outside_the_area(tmp_path):
    area = _write(tmp_path, {"coords": "image", "exclude": [{"name": "lot", "polygon": LOT}]})
    t = tmp_path / "t.csv"
    pd.DataFrame(
        {
            "video": ["v.mp4", "v.mp4"],
            "frame": [0, 0],
            "x": [45, 200],
            "y": [45, 40],
            "w": [20, 20],
            "h": [10, 10],
            "annotator": ["a", "a"],
        }
    ).to_csv(t, index=False)  # fmt: skip  (the first car has left the track into the lot)
    out = tmp_path / "o"
    r = subprocess.run(
        [sys.executable, SCRIPT, "--dets", str(_dets(tmp_path)), "--out-dir", str(out),
         "--race-area", str(area), "--truth", str(t), "--mode", "tag"],
        capture_output=True, text=True,
    )  # fmt: skip
    assert r.returncode == 0 and "NOTE: 1 truth box" in r.stdout
    tagged = pd.read_csv(out / "detections_tagged.csv")
    assert len(tagged) == 2 and list(tagged.zone) == ["lot", "in_area"]
    assert list(pd.read_csv(out / "truth_tagged.csv").zone) == ["lot", "in_area"]
    assert not (out / "detections_in_area.csv").exists()
    assert json.loads((out / "area_summary.json").read_text())["deleted"] == 0


def test_zone_scores_add_up_to_the_full_frame(tmp_path):
    area = _write(tmp_path, {"coords": "image", "status": "candidate",
                             "exclude": [{"name": "lot", "polygon": LOT}]})  # fmt: skip
    t = tmp_path / "t.csv"
    pd.DataFrame(
        {"video": ["v.mp4"] * 3, "frame": [0, 0, 0], "x": [45, 200, 300], "y": [45, 40, 40],
         "w": [20, 20, 20], "h": [10, 10, 10], "annotator": ["a"] * 3}
    ).to_csv(t, index=False)  # fmt: skip
    rows = [(0, 46, 45, 20, 10, 0.9, "car"), (0, 200, 40, 20, 10, 0.8, "car"),
            (0, 10, 10, 20, 10, 0.7, "car"), (0, 500, 40, 20, 10, 0.6, "car")]  # fmt: skip
    d = pd.DataFrame(rows, columns=["frame", "x", "y", "w", "h", "score", "label"])
    d.insert(0, "video", "v.mp4")
    d["source"] = "detector:x"
    dp = tmp_path / "d.csv"
    d.to_csv(dp, index=False)
    out = tmp_path / "z.json"
    script = str(PROJECT_ROOT / "scripts" / "eval_zones.py")
    r = subprocess.run(
        [sys.executable, script, "--truth", str(t), "--pred", str(dp), "--video", "v.mp4",
         "--race-area", str(area), "--out", str(out)],
        capture_output=True, text=True,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    z = json.loads(out.read_text())
    f, i, o = z["full_frame"], z["in_area"], z["outside_area"]
    assert (f["true_positives"], f["misses"], f["false_boxes"]) == (2, 1, 2)
    assert (o["true_positives"], o["false_boxes"]) == (1, 1)  # the car in the lot still counts
    assert (i["true_positives"], i["misses"], i["false_boxes"]) == (1, 1, 1)
    assert z["race_area"]["provisional"] is True


def test_left_area_candidates_need_runs_inside_then_outside():
    from aerialrace.race_area import left_area_events

    rows = []
    zones = ["in_area"] * 4 + ["lot"] * 3 + ["in_area"] * 2  # leaves, then comes back
    for k, z in enumerate(zones):
        rows.append({"frame": k, "track_id": 1, "x": 10 * k, "y": 0, "w": 10, "h": 5,
                     "matched": True, "zone": z})  # fmt: skip
    rows += [
        {"frame": k, "track_id": 2, "x": 0, "y": 0, "w": 10, "h": 5, "matched": True, "zone": z}
        for k, z in enumerate(["lot"] * 5)
    ]  # fmt: skip  (parked: never inside)
    rows += [{"frame": k, "track_id": 3, "x": 0, "y": 0, "w": 10, "h": 5, "matched": k != 5,
              "zone": "in_area" if k < 5 else "lot"} for k in range(7)]  # fmt: skip
    ev = left_area_events(rows, min_frames=3)
    assert [
        (e["track_id"], e["last_inside_frame"], e["first_outside_frame"], e["zone"]) for e in ev
    ] == [(1, 3, 4, "lot")]  # track 3 is outside on only 1 matched frame
    assert left_area_events([], 3) == []


def test_track_cars_tags_zones_and_previews_a_car_leaving(tmp_path):
    import importlib.util

    import cv2

    spec = importlib.util.spec_from_file_location(
        "track_cars", PROJECT_ROOT / "scripts" / "track_cars.py"
    )
    tc = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = tc
    spec.loader.exec_module(tc)

    video = tmp_path / "v.avi"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (200, 120))
    for _ in range(8):
        vw.write(np.full((120, 200, 3), 90, np.uint8))
    vw.release()
    area = load_race_area(_write(tmp_path, {"coords": "image", "exclude": [
        {"name": "lot", "polygon": [[0, 0], [200, 0], [200, 40], [0, 40]]}]}))  # fmt: skip
    ys = [90, 80, 70, 60, 20, 15, 10, 5]  # drives up into the lot at frame 4
    tracks = pd.DataFrame([{"frame": k, "track_id": 7, "x": 50.0, "y": y - 5.0, "w": 20.0,
                            "h": 10.0, "matched": True} for k, y in enumerate(ys)])  # fmt: skip
    tracks["zone"] = tc.tag_zones(area, tracks)
    assert len(tracks) == 8  # nothing dropped, only tagged
    assert list(tracks.zone) == ["in_area"] * 4 + ["lot"] * 4
    left = tc.left_area_events(tracks, 3)
    assert [(e["last_inside_frame"], e["first_outside_frame"]) for e in left] == [(3, 4)]
    tc.area_previews(str(video), area, tracks, left, tmp_path / "ev")
    img = cv2.imread(str(tmp_path / "ev" / "track7_frame4.jpg"))
    assert img is not None and img.shape[1] == 400  # last-inside and first-outside side by side
