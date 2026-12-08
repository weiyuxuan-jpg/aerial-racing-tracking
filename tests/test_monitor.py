"""Track-health monitor for real footage: border, size, jump, gate, appearance, lock-on,
occlusion, overlays, episodes."""

import math

import numpy as np
import pytest

from aerialrace.tracking.kalman import KalmanParams
from aerialrace.tracking.monitor import (
    MonitorParams,
    OnlineGate,
    TrackMonitor,
    at_border,
    colour_hist,
    cv_residual,
    episodes,
    hist_distance,
    parse_boxes,
    size_ratio,
)

FPS = 24.0


def test_at_border_and_size_ratio():
    size = (100, 80)
    assert not at_border((10, 10, 20, 10), size, 3)
    assert at_border((2, 10, 20, 10), size, 3)  # left
    assert at_border((10, 10, 20, 68), size, 3)  # bottom: 10 + 68 >= 80 - 3
    assert at_border((78, 10, 20, 10), size, 3)  # right
    assert size_ratio((0, 0, 20, 10), (0, 0, 20, 10)) == 1.0
    assert size_ratio((0, 0, 10, 10), (0, 0, 20, 10)) == 2.0  # either way round
    assert size_ratio((0, 0, 20, 15), (0, 0, 20, 10)) == 1.5


def test_cv_residual_measures_the_jump_off_a_straight_line():
    t = np.arange(6) / FPS
    p = np.stack([100 + 300 * t, 50 - 120 * t], axis=1)
    t_next = 6 / FPS
    on_line = np.array([100 + 300 * t_next, 50 - 120 * t_next])
    assert cv_residual(t, p, t_next, on_line) == pytest.approx(0.0, abs=1e-9)
    assert cv_residual(t, p, t_next, on_line + [30.0, 40.0]) == pytest.approx(50.0)
    assert math.isnan(cv_residual(t[:1], p[:1], t_next, on_line))


def test_colour_histogram_distance():
    img = np.zeros((40, 80, 3), np.uint8)
    img[:, :40] = (40, 40, 220)  # red half
    img[:, 40:] = (60, 160, 60)  # green half
    red, green = colour_hist(img, (5, 5, 20, 20)), colour_hist(img, (50, 5, 20, 20))
    assert hist_distance(red, colour_hist(img, (10, 10, 20, 20))) == pytest.approx(0.0, abs=1e-6)
    assert hist_distance(red, green) > 0.9
    assert colour_hist(img, (100, 5, 20, 20)) is None  # outside the frame
    assert math.isnan(hist_distance(red, None))


def gate_params(**kw) -> KalmanParams:
    return KalmanParams(q=1000.0, r=1.0, **kw)


def test_online_gate_rejects_a_jump_then_restarts_and_ends_at_long_gaps():
    gate = OnlineGate(gate_params(max_consecutive_rejects=3, max_gap_s=0.5))
    rng = np.random.default_rng(0)
    nis = []
    for k in range(48):
        t = k / FPS
        z = np.array([200 * t, 10.0]) + rng.normal(0, 1.0, 2)
        nis.append(gate.update(t, z))
    assert math.isnan(nis[0]) and np.nanmean(nis[5:]) < 4  # ~chi-square 2 dof
    # the target jumps 40 px sideways and stays there: rejected 3 times, then a restart
    jumped = [gate.update((48 + k) / FPS, np.array([200 * (48 + k) / FPS, 50.0])) for k in range(4)]
    assert all(d > gate.p.gate_chi2 for d in jumped[:3]) and gate.rejects == 0
    assert jumped[3] < gate.p.gate_chi2  # following the new position after the restart
    # a 1 s gap without measurements ends the track: the next measurement starts a new one
    for k in range(52, 52 + 24):
        gate.update(k / FPS, None)
    assert gate.x is None and math.isnan(gate.update(76 / FPS, np.array([0.0, 0.0])))


def car_frame(x0: int, colour=(40, 40, 220), size=(160, 120)) -> np.ndarray:
    img = np.full((size[1], size[0], 3), 110, np.uint8)
    img[50:62, x0 : x0 + 24] = colour
    return img


EYE = np.eye(3)


def test_track_monitor_flags_and_loss():
    p = MonitorParams(lost_after_s=0.25, max_jump=0.5, max_appearance_dist=0.5)
    mon = TrackMonitor(p, gate_params(), (160, 120))
    box = (20, 50, 24, 12)
    mon.reset(car_frame(20), box, 0.0, np.array([32.0, 56.0]))
    f1 = mon.check(1 / FPS, car_frame(22), True, (22, 50, 24, 12), np.array([34.0, 56.0]), EYE)
    flags, vals = f1
    assert not any(flags.values()) and vals["size_ratio"] == 1.0
    assert vals["appearance"] < 0.2 and vals["car_px"] == pytest.approx(math.sqrt(24 * 12))
    assert vals["rel_speed"] == pytest.approx(2 * FPS / math.sqrt(24 * 12))  # car sizes/s
    # a box twice as wide, on grey asphalt only, 80 px off the motion: size, jump, appearance
    flags, vals = mon.check(
        2 / FPS, car_frame(24), True, (90, 20, 48, 12), np.array([114.0, 26.0]), EYE
    )
    assert flags["size_change"] and flags["jump"] and flags["appearance"] and flags["gated"]
    assert vals["jump"] > 4 and not flags["lost"]
    # CSRT failing: lost once it has failed for lost_after_s
    lost = [
        mon.check((3 + k) / FPS, car_frame(26), False, box, None, EYE)[0]["lost"] for k in range(8)
    ]
    assert lost.index(True) == 6  # failures at 3/24 .. 9/24 s: 6 frames later = 0.25 s
    # the box at the frame edge: the car is leaving the view
    flags, _ = mon.check(
        12 / FPS, car_frame(130), True, (134, 50, 24, 12), np.array([146.0, 56.0]), EYE
    )
    assert flags["at_border"] and flags["lost"]


def run_boxes(mon, xs, frames=None, H=EYE, t0=0.0):
    """Check one box per frame at x positions ``xs`` (y fixed); returns flags and values."""
    out = []
    for k, x in enumerate(xs):
        img = car_frame(int(round(x))) if frames is None else frames[k]
        box = (float(x), 50.0, 24.0, 12.0)
        flags, vals = mon.check(t0 + (k + 1) / FPS, img, True, box, None, H)
        out.append((flags, vals | {"onset": mon.onset}))
    return out


def test_parked_when_the_box_stops_dead_but_not_when_the_car_brakes():
    p = MonitorParams()
    size = (400, 120)
    # 8.5 car sizes/s (6 px per frame), then the box stops dead: CSRT latched onto scenery
    mon = TrackMonitor(p, gate_params(), size)
    mon.reset(car_frame(20, size=size), (20, 50, 24, 12), 0.0, None)
    xs = [20 + 6 * (k + 1) for k in range(20)] + [140.0] * 10
    res = run_boxes(mon, xs, [car_frame(int(x), size=size) for x in xs])
    parked = [f["parked"] for f, _ in res]
    first = parked.index(True)
    assert 20 + 2 <= first <= 20 + 5 and res[first][0]["lost"]  # after 3-6 frames
    assert res[first][1]["onset"] == pytest.approx(21 / FPS)  # the first frame standing still
    # the same speed, braking at 2 car sizes/s^2 (a hard stop for a car) to standstill
    mon = TrackMonitor(p, gate_params(), size)
    mon.reset(car_frame(20, size=size), (20, 50, 24, 12), 0.0, None)
    v, x, xs = 6.0, 20.0, []
    for _ in range(80):
        x += v
        xs.append(x)
        v = max(0.0, v - 2 * math.sqrt(24 * 12) / FPS / FPS)
    res = run_boxes(mon, xs, [car_frame(int(x), size=size) for x in xs])
    assert not any(f["parked"] for f, _ in res)


def test_reset_with_measured_speeds_lets_the_lock_on_check_fire_at_once():
    """An automatic resume hands the probe's speeds to the monitor: a box that stops dead right
    after the resume is parked. Without them nothing says the car was moving."""
    p = MonitorParams()
    size = (400, 120)
    probe = [(k / FPS, 8.5) for k in range(-12, 1)]  # 8.5 car sizes/s up to the resume at t = 0
    for speeds, parks in ((probe, True), ((), False)):
        mon = TrackMonitor(p, gate_params(), size)
        mon.reset(car_frame(140, size=size), (140, 50, 24, 12), 0.0, None, speeds)
        res = run_boxes(mon, [140.0] * 10, [car_frame(140, size=size)] * 10)
        assert any(f["parked"] for f, _ in res) == parks
        if parks:
            first = next(k for k, (f, _) in enumerate(res) if f["parked"])
            assert first <= 4 and res[first][0]["lost"]


def test_parked_judges_motion_against_the_background():
    """The camera pans 10 px per frame. A box that keeps its image position follows the car (the
    car moves with the camera); a box that moves with the background has parked."""
    p = MonitorParams()
    size = (400, 120)
    pan = np.array([[1, 0, -10.0], [0, 1, 0], [0, 0, 1]])  # H_{t<-t-1}: the scene moves left
    mon = TrackMonitor(p, gate_params(), size)
    mon.reset(car_frame(200, size=size), (200, 50, 24, 12), 0.0, None)
    still = run_boxes(mon, [200.0] * 20, [car_frame(200, size=size)] * 20, pan)
    assert not any(f["parked"] for f, _ in still)
    assert still[-1][1]["rel_speed"] == pytest.approx(10 * FPS / math.sqrt(24 * 12))
    xs = [200.0 - 10 * (k + 1) for k in range(10)]
    moving = run_boxes(mon, xs, [car_frame(int(x), size=size) for x in xs], pan, t0=20 / FPS)
    assert any(f["parked"] for f, _ in moving)
    assert moving[-1][1]["rel_speed"] == pytest.approx(0.0, abs=1e-6)


def test_occluded_after_the_colours_change_for_the_hold_time():
    p = MonitorParams(occluded_hold_s=0.12, moving_speed=None)
    mon = TrackMonitor(p, gate_params(), (160, 120))
    mon.reset(car_frame(20), (20, 50, 24, 12), 0.0, None)
    xs = [20 + 2 * (k + 1) for k in range(12)]
    frames = [car_frame(int(x)) for x in xs[:6]] + [
        car_frame(int(x), colour=(60, 160, 60))
        for x in xs[6:]  # a bush covers the car
    ]
    res = run_boxes(mon, xs, frames)
    occ = [f["occluded"] for f, _ in res]
    assert not any(occ[:6]) and occ.index(True) == 9  # 3 frames = 0.125 s >= 0.12 s
    assert res[9][0]["lost"] and res[9][1]["onset"] == pytest.approx(7 / FPS)
    assert res[6][1]["appearance_recent"] > 0.6


def test_on_overlay_and_size_against_the_zoom():
    p = MonitorParams(moving_speed=None, max_recent_dist=None)
    mon = TrackMonitor(p, gate_params(), (160, 120), overlays=[(100, 40, 50, 40)])
    mon.reset(car_frame(20), (20, 50, 24, 12), 0.0, None)
    (f, _), (g, _) = run_boxes(mon, [60.0, 110.0])
    assert not f["on_overlay"] and g["on_overlay"] and g["lost"]
    # the camera zooms out 3 % per frame about the box: a box that shrinks with it keeps its size
    zoom = np.array([[0.97, 0, 0.03 * 32], [0, 0.97, 0.03 * 56], [0, 0, 1]])
    mon = TrackMonitor(p, gate_params(), (160, 120))
    mon.reset(car_frame(20), (20, 50, 24, 12), 0.0, None)
    for k in range(1, 21):
        s = 0.97**k
        box = (32 - 12 * s, 56 - 6 * s, 24 * s, 12 * s)
        f, v = mon.check(k / FPS, car_frame(20), True, box, None, zoom)
        assert not f["size_change"] and v["size_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert v["car_px"] == pytest.approx(math.sqrt(24 * 12) * 0.97**20)
    f, v = mon.check(21 / FPS, car_frame(20), True, (20, 50, 24, 12), None, zoom)
    assert f["size_change"] and v["size_ratio"] == pytest.approx(1 / 0.97**21)


def test_episodes_merge_short_gaps():
    t = np.arange(20) / FPS
    a, b = np.zeros(20, bool), np.zeros(20, bool)
    a[[2, 3, 5]] = True  # 2-3 and 5 merge across a 1-frame gap
    b[[12, 13]] = True
    ev = episodes(t, {"jump": a, "gated": b, "csrt_fail": np.zeros(20, bool)})
    assert [(e["start"], e["end"]) for e in ev] == [(2, 5), (12, 13)]
    assert ev[0]["kinds"] == {"jump": 3} and ev[1]["kinds"] == {"gated": 2}
    assert ev[0]["frames"] == 3 and ev[1]["start_s"] == pytest.approx(0.5)
    assert episodes(t, {"jump": np.zeros(20, bool)}) == []


def test_parse_boxes():
    assert parse_boxes({"120": [1, 2, 3, 4], 7: [5, 6, 7, 8]}) == {
        120: (1.0, 2.0, 3.0, 4.0),
        7: (5.0, 6.0, 7.0, 8.0),
    }
    assert parse_boxes(None) == {}
    with pytest.raises(ValueError):
        parse_boxes({1: [1, 2, 0, 4]})
