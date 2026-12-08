"""Road-departure rule, road mapping, reviewer hidden spans / overlay masks, analysis copy."""

import json
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
import pytest

from aerialrace.config import PROJECT_ROOT
from aerialrace.events.offtrack_rule import OfftrackParams, detect_offtrack, signed_distance
from aerialrace.pipeline.offtrack import RoadMap, ground_point, offtrack_signals, road_in_frame
from aerialrace.pipeline.real import LOST, TRACKING, overlay_mask
from aerialrace.video import probe

FPS = 25.0
SQUARE = [np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)]


def series(segments):
    """[(seconds, distance), ...] -> t, d at 25 fps."""
    d = np.concatenate([np.full(int(round(s * FPS)), v, float) for s, v in segments])
    return np.arange(len(d)) / FPS, d


def test_signed_distance():
    assert signed_distance((50, 50), SQUARE) == pytest.approx(-50)
    assert signed_distance((130, 50), SQUARE) == pytest.approx(30)
    assert signed_distance((50, 50), []) == float("inf")
    two = SQUARE + [SQUARE[0] + [200, 0]]
    assert signed_distance((210, 50), two) == pytest.approx(-10)


def test_departure_and_return():
    t, d = series([(2, -1.0), (2, 1.0), (2, -1.0)])
    (c,) = detect_offtrack(t, d, np.ones(len(t), bool), OfftrackParams())
    assert c.start_idx == 50 and c.end_idx == 99 and not c.open_at_end
    assert c.peak_distance == 1.0 and c.valid_fraction == 1.0


def test_jitter_inside_the_hysteresis_band_raises_nothing():
    t = np.arange(150) / FPS
    d = 0.1 * np.sin(np.arange(150))  # within +-0.15 of the edge
    assert detect_offtrack(t, d, np.ones(150, bool), OfftrackParams()) == []


def test_short_excursion_and_brief_return():
    t, d = series([(2, -1.0), (0.12, 1.0), (2, -1.0)])  # 3 frames outside < min_out_s
    assert detect_offtrack(t, d, np.ones(len(t), bool), OfftrackParams()) == []
    t, d = series([(2, -1.0), (1, 1.0), (0.28, -1.0), (1, 1.0)])  # 0.28 s back on the road
    long_back = detect_offtrack(t, d, np.ones(len(t), bool), OfftrackParams(min_back_s=0.4))
    short_back = detect_offtrack(t, d, np.ones(len(t), bool), OfftrackParams(min_back_s=0.2))
    assert len(long_back) == 1 and long_back[0].open_at_end
    assert len(short_back) == 2


def test_invalid_frames_never_end_a_candidate():
    t, d = series([(2, -1.0), (1, 1.0), (1, -1.0), (1, 1.0)])
    valid = np.ones(len(t), bool)
    valid[75:100] = False  # the return to the road is not observed
    (c,) = detect_offtrack(t, d, valid, OfftrackParams())
    assert c.start_idx == 50 and c.open_at_end and c.valid_fraction < 1


def test_road_map_and_mapping(tmp_path):
    doc = {
        "keyframes": {
            "10": {"polygons": [SQUARE[0].tolist()], "use_for": [5, 20]},
            "30": {"polygons": [SQUARE[0].tolist()], "use_for": [21, 40]},
            "50": {"polygons": [SQUARE[0].tolist()], "use_for": None},
        }
    }
    (tmp_path / "road.json").write_text(json.dumps(doc))
    road = RoadMap.load(tmp_path / "road.json")
    assert road.keyframe_for(4) is None and road.keyframe_for(20) == 10
    assert road.keyframe_for(21) == 30 and road.keyframe_for(50) is None
    # camera panned 5 px right per frame: frame t = frame 0 shifted by -5 t
    H = np.array([np.array([[1, 0, 5.0 * t], [0, 1, 0], [0, 0, 1]]) for t in range(41)])
    poly = road_in_frame(road, 10, 14, H)[0]  # H_{14<-10}: x - 20
    np.testing.assert_allclose(poly[1], [80, 0])
    np.testing.assert_allclose(ground_point((10, 20, 40, 20), "box_centre"), [30, 30])
    np.testing.assert_allclose(ground_point((10, 20, 40, 20), "bottom_centre"), [30, 40])


def test_offtrack_signals_validity():
    road = RoadMap({0: SQUARE}, {0: (0, 9)})
    boxes = np.full((12, 4), np.nan)
    boxes[2:12] = [40, 40, 20, 20]  # centre (50, 50): inside; 20 px car
    boxes[8] = [140, 40, 20, 20]  # outside by 50 px = 2.5 car sizes
    fe = {
        "t": np.arange(12) / FPS,
        "boxes": boxes,
        "H_C1": np.repeat(np.eye(3)[None], 12, 0),
        "q_c1_inlier_ratio": np.ones(12),
    }
    cfg = {
        "ground_point": "box_centre",
        "max_chain_frames": 120,
        "min_step_inlier_ratio": 0.5,
        "min_chain_quality": 0.7,
    }
    sig = offtrack_signals(fe, road, cfg)
    assert not sig.valid[:2].any() and "no measurement" in sig.why[0]
    assert sig.d[5] == pytest.approx(-2.5) and sig.d[8] == pytest.approx(2.5)  # 50 px / 20 px
    assert not sig.valid[10] and sig.why[10] == "no road map for this frame"


def test_overlay_mask():
    m = overlay_mask((50, 80), [[10, 5, 20, 10]])
    assert m[10, 15] == 0 and m[20, 15] == 255 and m[10, 40] == 255


def test_hidden_span_stops_measuring_until_the_reinit():
    from test_real import front_end  # synthetic car crossing a static scene

    fe = front_end(
        target={
            "hidden_spans": [[10, 14]],
            "reinit_boxes": {15: (180, 110, 28, 14)},
            "overlay_boxes": [[0, 0, 60, 30]],
        }
    )
    st = fe["state"]
    assert (st[10:15] == LOST).all() and st[15] == TRACKING
    assert list(fe["lost_reasons"][:1]) == ["hidden"] and int(fe["lost_frames"][0]) == 10
    measured = np.all(np.isfinite(fe["boxes"]), axis=1)
    assert measured[2:10].all() and not measured[10:15].any() and measured[15]


def test_analysis_copy_removes_pauses_and_repeats(tmp_path):
    rng = np.random.default_rng(0)
    src = [
        cv2.GaussianBlur((rng.random((96, 128, 3)) * 255).astype(np.uint8), (0, 0), 2)
        for _ in range(8)
    ]
    rec = tmp_path / "rec.mp4"
    w = cv2.VideoWriter(str(rec), cv2.VideoWriter_fourcc(*"mp4v"), 34.0, (128, 112))
    pattern = [10] + [2, 3, 1, 2, 3, 2, 2] + [6]  # paused start, repeats, paused end
    for k, reps in enumerate(pattern[:-1]):
        for _ in range(reps):
            w.write(
                np.vstack(
                    [np.zeros((8, 128, 3), np.uint8), src[k], np.zeros((8, 128, 3), np.uint8)]
                )
            )
    for _ in range(pattern[-1]):
        w.write(
            np.vstack([np.zeros((8, 128, 3), np.uint8), src[7], np.zeros((8, 128, 3), np.uint8)])
        )
    w.release()
    out = tmp_path / "copy.mp4"
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "make_analysis_copy.py"),
        str(rec),
        str(out),
        "--crop-y",
        "8",
        "104",
        "--source-fps",
        "25",
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    info = probe(out)
    # 8 distinct source frames; the paused tail repeats the last one
    assert info.frame_count == 8 and (info.width, info.height) == (128, 96) and info.fps == 25
    side = pd.read_csv(tmp_path / "copy_frames.csv")
    assert side.captures.tolist() == pattern[:7] + [pattern[7] + pattern[8]]
    assert side.recording_frame[0] == 9  # last capture of the paused start
