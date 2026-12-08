"""Stage D: stop rule (proposal 5.6) and one-to-one temporal-IoU matching (7.2)."""

import math

import numpy as np
import pytest

from aerialrace.events.matching import event_metrics, match_events, temporal_iou
from aerialrace.events.stop_rule import StopRuleParams, detect_stops, reference_speed

FPS = 24.0


def profile(keyframes, duration=20.0):
    t = np.arange(0, duration, 1 / FPS)
    k = np.asarray(keyframes, float)
    return t, np.interp(t, k[:, 0], k[:, 1])


STOP = [[0, 100], [6, 100], [7, 0], [10, 0], [11, 100], [20, 100]]


def test_reference_speed_is_a_lagged_median():
    t, v = profile([[0, 0], [20, 200]])  # v = 10 t
    vr = reference_speed(t, v, (3.0, 1.0))
    assert np.isnan(vr[:24]).all()  # nothing in [t-3, t-1] yet
    assert vr[int(10 * FPS)] == pytest.approx(80.0, abs=0.5)  # median of 10*[7, 9]


def test_one_stop_one_candidate_with_correct_onset():
    t, v = profile(STOP)
    (c,) = detect_stops(t, v, np.ones(len(t), bool), StopRuleParams())
    # v = 100 (7 - t) <= 10 from t = 6.9; back above 10 after t = 10.1
    assert c.start_s == pytest.approx(6.9, abs=1 / FPS)
    assert c.end_s == pytest.approx(10.1, abs=1 / FPS)
    assert 7.0 <= c.peak_s <= 10.0 and c.v_min == 0.0
    assert c.score == pytest.approx(1.0)


def test_braking_without_stopping_is_not_a_candidate():
    t, v = profile([[0, 100], [6, 100], [7, 30], [10, 30], [11, 100], [20, 100]])
    assert detect_stops(t, v, np.ones(len(t), bool), StopRuleParams()) == []


def test_dwell_shorter_than_td_is_not_a_candidate():
    t, v = profile([[0, 100], [6, 100], [6.2, 0], [6.6, 0], [6.8, 100], [20, 100]])
    assert detect_stops(t, v, np.ones(len(t), bool), StopRuleParams(dwell_s=1.0)) == []


def test_car_must_have_been_moving():
    # fast for most of the shot (v_shot = 100), then crawling at 20 (> alpha * 100, so the slow-down
    # itself is no stop) and stopping during the crawl: v_ref = 20 < beta * v_shot = 30
    t, v = profile([[0, 100], [14, 100], [14.2, 20], [17.5, 20], [17.7, 0], [19.8, 0], [20, 20]])
    assert detect_stops(t, v, np.ones(len(t), bool), StopRuleParams()) == []
    assert len(detect_stops(t, v, np.ones(len(t), bool), StopRuleParams(beta=0.01))) == 1


def test_mostly_unobserved_window_raises_nothing():
    t, v = profile(STOP)
    valid = np.ones(len(t), bool)
    valid[int(6.95 * FPS) : int(8.5 * FPS)] = False  # the onset window is mostly prediction-only
    valid[int(8.5 * FPS) :] = False
    assert detect_stops(t, v, valid, StopRuleParams()) == []


def test_noise_spike_splits_then_merges_into_one_candidate():
    t, v = profile(STOP)
    v[int(8.5 * FPS)] = 50.0  # one bad speed sample in the middle of the stop
    cands = detect_stops(t, v, np.ones(len(t), bool), StopRuleParams(merge_gap_s=2.0))
    # merged; the end comes from the second piece, whose own v_ref (and threshold) is lower
    assert len(cands) == 1 and 10.0 <= cands[0].end_s <= 10.1
    split = detect_stops(t, v, np.ones(len(t), bool), StopRuleParams(merge_gap_s=0.0))
    assert len(split) == 2


def test_excluded_time_raises_nothing():
    t, v = profile(STOP)
    p = StopRuleParams(exclude_time_s=((6.0, 11.0),))
    assert detect_stops(t, v, np.ones(len(t), bool), p) == []


def test_temporal_iou():
    assert temporal_iou((0, 2), (1, 3)) == pytest.approx(1 / 3)
    assert temporal_iou((0, 1), (2, 3)) == 0.0


def test_matching_is_one_to_one_and_greedy():
    stops = [(10.0, 14.0), (20.0, 22.0)]
    cands = [(10.2, 14.1), (11.0, 13.0), (30.0, 31.0)]  # match, duplicate, unrelated
    matches, fp, fn = match_events(cands, stops, 0.3)
    assert [(i, j) for i, j, _ in matches] == [(0, 0)]
    assert fp == [1, 2] and fn == [1]
    m = event_metrics(cands, stops, 0.3, minutes=0.5)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 2, 1)
    assert m["precision"] == pytest.approx(1 / 3) and m["recall"] == pytest.approx(0.5)
    assert m["onset_error_s"] == [pytest.approx(0.2)]
    assert m["false_alarms_per_min"] == pytest.approx(4.0)


def test_metrics_with_nothing_to_find():
    m = event_metrics([], [], 0.3, minutes=1.0)
    assert math.isnan(m["precision"]) and math.isnan(m["recall"]) and math.isnan(m["f1"])


def test_dwell_window_is_robust_to_timestamp_rounding():
    # t[80] + 1.0 = 9.0 but t[90] = 9.000000000000002: the stop must still be found
    t = np.arange(0, 20, 0.1)
    v = np.where((t >= 8) & (t <= 11), 0.0, 100.0)
    (c,) = detect_stops(t, v, np.ones(len(t), bool), StopRuleParams())
    assert c.start_s == pytest.approx(8.0) and c.end_s == pytest.approx(11.0)
    # a dwell window running past the end of the shot still raises nothing
    late = np.where(t >= 19.5, 0.0, 100.0)
    assert detect_stops(t, late, np.ones(len(t), bool), StopRuleParams()) == []


def test_a_car_stopping_in_an_exclusion_zone_raises_nothing(tmp_path):
    from aerialrace.pipeline.stage_d import counted_stops
    from aerialrace.race_area import in_zones, load_stop_zones

    cfg = tmp_path / "area.yaml"
    cfg.write_text(
        "stop_exclusion:\n  coords: reference\n  zones:\n"
        "    - {name: pit_lane, status: draft, polygon: [[0, 0], [100, 0], [100, 50], [0, 50]]}\n"
    )
    (zone,) = load_stop_zones(cfg)
    assert zone.name == "pit_lane" and zone.status == "draft" and load_stop_zones(None) == []
    t, v = profile(STOP)
    valid = np.ones(len(t), bool)
    # the car drives along y = 25 and stops at x = 50 (inside the zone) from 7 to 10 s
    x = np.where(t < 7, 50 - 100 * (7 - t), np.where(t > 10, 50 + 100 * (t - 10), 50.0))
    in_zone = in_zones([zone], np.c_[x, np.full(len(t), 25.0)])
    assert in_zone[int(8 * FPS)] and not in_zone[int(2 * FPS)]
    assert detect_stops(t, v, valid, StopRuleParams(), in_zone) == []
    assert len(detect_stops(t, v, valid, StopRuleParams())) == 1  # without the zone: one stop
    stops = [{"slow_s": [6.9, 10.1]}]
    assert counted_stops(stops, t, valid, StopRuleParams(), in_zone) == ([], [0])
    assert counted_stops(stops, t, valid, StopRuleParams()) == ([0], [])
    assert not in_zones([zone], [[np.nan, np.nan]])[0]  # no position: not in the zone
    cfg.write_text("stop_exclusion:\n  coords: image\n  zones: []\n")
    with pytest.raises(Exception, match="reference coords"):
        load_stop_zones(cfg)
