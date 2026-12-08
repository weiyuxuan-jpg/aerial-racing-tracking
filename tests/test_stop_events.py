"""RQ3 synthetic shots (task D-4): random stops and look-alikes, families, labels, statistics."""

import importlib.util
import sys

import numpy as np
import pandas as pd
import pytest

from aerialrace.config import PROJECT_ROOT, load_config
from aerialrace.synthetic.difficulty import resolve_scenario
from aerialrace.synthetic.stop_events import FAMILIES, fit_length, label_stops, make_shot
from aerialrace.synthetic.track import SpeedProfile


def _script(name):
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))  # rq3_synthetic imports rq4_sweep
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def base():
    cfg = load_config()
    syn = cfg["synthetic"]
    return resolve_scenario(syn["scenarios"], "follow_car", syn["fps"], 10.0)


def test_shots_are_reproducible_and_carry_their_family(base):
    for fam in FAMILIES:
        a, ev_a = make_shot(base, fam, 3)
        b, ev_b = make_shot(base, fam, 3)
        assert a == b and ev_a == ev_b
        assert a != make_shot(base, fam, 4)[0]
    occ, ev = make_shot(base, "occluded", 0)
    assert len(occ["occluders"]) == 1
    assert sum(bool(e["family_effect"]) for e in ev) == 1  # one stop gets the shadow / bridge
    cam, _ = make_shot(base, "camera", 0)
    assert any(abs(s.get("zoom_per_s", 0)) >= 0.08 for s in cam["segments"])
    assert sum(s["duration_s"] for s in cam["segments"]) == pytest.approx(30.0)
    edge, _ = make_shot(base, "edge", 0)
    off = np.abs(edge["follow"]["offset_px"])
    half = np.array([960.0, 540.0]) / base["start"]["zoom"]
    assert off.max() == pytest.approx(0.72 * half[np.argmax(off)], rel=0.01)
    with pytest.raises(ValueError):
        make_shot(base, "night", 0)


def test_events_leave_a_cruise_lead_and_real_stops_last_t_d(base):
    kinds = []
    for seed in range(20):
        sc, ev = make_shot(base, "plain", seed)
        prof = SpeedProfile(sc["car"]["speed_profile"])
        t_prev = 0.0
        for e in ev:
            assert e["brake_s"] - t_prev >= 4.0 - 1e-6  # v_ref sees cruising speed
            t_prev = e["back_s"]
            kinds.append(e["kind"])
        keep, brief = label_stops(prof.stops(0.1), 1.0)
        assert len(keep) == sum(e["kind"] == "stop" for e in ev)
        assert len(brief) == sum(e["kind"] == "brief_stop" for e in ev)
        assert prof.distance(30.0) + sc["car"]["start_s_px"] <= 4400 - 100 + 1.0  # rounding
    assert {"stop", "brief_stop", "slow_corner", "crawl"} <= set(kinds)


def test_fit_length_scales_speeds_only_when_needed():
    keys = [[0, 200.0], [30, 200.0]]
    assert fit_length(keys, 7000) == keys
    short = fit_length(keys, 3000)
    assert SpeedProfile(short).distance(30) == pytest.approx(3000)


def test_wilson_bootstrap_and_false_alarm_attribution():
    rq3 = _script("rq3_synthetic")
    lo, hi = rq3.wilson(9, 10)
    assert 0.5 < lo < 0.9 and hi > 0.98
    assert np.isnan(rq3.wilson(0, 0)[0])
    per_shot = pd.DataFrame({"tp": [2, 1, 2, 2], "fp": [0, 1, 0, 0], "fn": [0, 1, 0, 0]})
    a, b = rq3.f1_bootstrap(per_shot, 500)
    assert 0.5 <= a <= b <= 1.0
    events = pd.DataFrame([
        {"shot": "s", "kind": "slow_corner", "brake_s": 5.0, "back_s": 9.0},
        {"shot": "s", "kind": "stop", "brake_s": 15.0, "back_s": 20.0},
    ])  # fmt: skip
    cands = pd.DataFrame([
        {"shot": "s", "start_s": 6.0, "end_s": 7.5, "matched_stop": None},
        {"shot": "s", "start_s": 12.0, "end_s": 13.0, "matched_stop": None},
        {"shot": "s", "start_s": 16.0, "end_s": 18.0, "matched_stop": 0},
    ])  # fmt: skip
    out = rq3.attribute(cands, events)
    assert list(out["on_event"]) == ["slow_corner", "none", ""]
