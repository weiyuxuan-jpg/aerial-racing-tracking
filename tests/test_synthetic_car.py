"""Car sprite, motion and stop ground truth in the synthetic generator."""

import json

import cv2
import numpy as np
import pandas as pd
import pytest

from aerialrace.synthetic.generator import SyntheticSequence
from aerialrace.synthetic.track import CarMotion, CentreLine, SpeedProfile

FRAME = (480, 360)
LINE = [[100, 300], [400, 300], [700, 300], [1000, 300], [1300, 300]]  # straight, heading 0
PROFILE = [[0, 100], [1, 100], [2, 0], [4, 0], [5, 100], [6, 100]]


def flat_world(size=(600, 1400)) -> np.ndarray:
    rng = np.random.default_rng(0)
    grey = 120 + 6 * cv2.GaussianBlur(rng.standard_normal(size), (0, 0), 2)
    return cv2.cvtColor(np.clip(grey, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def scenario(**car):
    return {
        "start": {"centre": [300, 300]},
        "follow": {"lag_s": 0.0, "smoothing_s": 0.0},
        "segments": [{"duration_s": 6.0}],
        "car": {  # starts 300 px along the line, far enough from the world edge to be followed
            "speed_profile": PROFILE,
            "colour": "#ff0000",
            "centre_line": LINE,
            "start_s_px": 300.0,
            **car,
        },
    }


def test_distance_closed_form_matches_numeric_integral():
    sp = SpeedProfile(PROFILE)
    t = np.linspace(0, 6, 60001)
    numeric = np.r_[0, np.cumsum(0.5 * (sp.speed(t)[1:] + sp.speed(t)[:-1]) * np.diff(t))]
    np.testing.assert_allclose(sp.distance(t), numeric, atol=1e-6)
    assert sp.distance(-0.5) == pytest.approx(-50.0)  # constant speed before t = 0


def test_stop_intervals_follow_the_proposal_definition():
    (stop,) = SpeedProfile(PROFILE).stops(alpha=0.1)
    assert stop["stopped_s"] == pytest.approx([2.0, 4.0], abs=2e-3)
    # v = 100 (2 - t) <= 10 from t = 1.9; v = 100 (t - 4) <= 10 until t = 4.1
    assert stop["slow_s"] == pytest.approx([1.9, 4.1], abs=2e-3)
    assert stop["v_before_px_s"] == 100.0
    braking_only = SpeedProfile([[0, 100], [1, 100], [2, 40], [3, 40], [4, 100]])
    assert braking_only.stops(alpha=0.1) == []


def test_centre_line_arc_length_and_extrapolation():
    line = CentreLine(LINE)
    assert line.length == pytest.approx(1200.0, abs=0.01)
    np.testing.assert_allclose(line.point(250.0), [350.0, 300.0], atol=1e-6)
    np.testing.assert_allclose(line.point(-20.0), [80.0, 300.0], atol=1e-6)
    assert float(line.heading_deg(600.0)) == pytest.approx(0.0, abs=1e-6)


def test_car_without_centre_line_is_rejected():
    sc = scenario()
    del sc["car"]["centre_line"]
    with pytest.raises(ValueError, match="centre line"):
        SyntheticSequence(flat_world(), sc, FRAME, fps=10.0)


def test_car_is_stationary_during_a_stop():
    m = CarMotion(CentreLine(LINE), SpeedProfile(PROFILE))
    np.testing.assert_allclose(m.position(2.0), m.position(3.9), atol=1e-9)
    assert float(m.arc_length(2.0)) == pytest.approx(150.0)


def test_rendered_car_matches_its_ground_truth_box():
    seq = SyntheticSequence(flat_world(), scenario(), FRAME, fps=10.0)
    frame = seq.render(30).image  # t = 3 s, stopped
    st = seq.car_state(30)
    red = (frame[..., 2] > 170) & (frame[..., 1] < 90) & (frame[..., 0] < 90)
    ys, xs = np.nonzero(red)
    # red paint covers the body except wheels and wing, so it sits inside the ground-truth box
    assert xs.min() >= st["bbox_x"] - 1 and xs.max() <= st["bbox_x"] + st["bbox_w"] + 1
    assert ys.min() >= st["bbox_y"] - 1 and ys.max() <= st["bbox_y"] + st["bbox_h"] + 1
    assert ys.mean() == pytest.approx(st["box_centre_y"], abs=1.0)
    # body drawn 5 px above its footprint: box centre and ground point differ by that offset
    assert st["frame_y"] - st["box_centre_y"] == pytest.approx(5.0, abs=0.05)
    np.testing.assert_allclose(
        [st["tyre_centroid_x"], st["tyre_centroid_y"]], [st["frame_x"], st["frame_y"]], atol=1e-6
    )


def test_follow_camera_hides_the_motion_in_image_coordinates():
    seq = SyntheticSequence(flat_world(), scenario(), FRAME, fps=10.0)
    moving, stopped = seq.car_state(5), seq.car_state(30)
    assert moving["speed_ref_px_s"] == pytest.approx(100.0, rel=0.02)
    assert moving["speed_image_px_s"] < 2.0  # a fast car looks parked (hypothesis H1)
    assert stopped["speed_ref_px_s"] < 1e-6
    np.testing.assert_allclose([moving["frame_x"], moving["frame_y"]], [240, 180], atol=0.5)


def test_ground_truth_files(tmp_path):
    seq = SyntheticSequence(flat_world(), scenario(), FRAME, fps=10.0)
    seq.save_ground_truth(tmp_path)
    df = pd.read_csv(tmp_path / "car_track.csv")
    meta = json.loads((tmp_path / "stops.json").read_text())
    gt = np.load(tmp_path / "ground_truth.npz")
    assert len(df) == seq.n_frames == 60
    (stop,) = meta["stops"]
    assert stop["slow_frames"] == [19, 41]
    assert df.loc[df["in_stop_interval"], "frame"].tolist() == list(range(19, 42))
    assert gt["car_bbox_frame"].shape == (60, 4) and gt["car_tyres_frame"].shape == (60, 4, 2)
    np.testing.assert_allclose(gt["stops_slow_s"], [stop["slow_s"]])
