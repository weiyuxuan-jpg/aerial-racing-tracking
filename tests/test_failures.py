"""Strata by condition tag (task E-1), failure taxonomy (E-2) and signal AUCs on real data (E-3)."""

import importlib.util
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from aerialrace.config import PROJECT_ROOT
from aerialrace.evaluation.predictors import auc
from aerialrace.evaluation.strata import by_condition, measured_conditions, shot_conditions


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _shot(name, info):
    return SimpleNamespace(name=name, info=info)


def test_only_confirmed_tags_stratify_and_unknown_tags_are_refused():
    a = _shot("a", {"conditions": ["pan", "zoom"], "conditions_status": "confirmed"})
    b = _shot("b", {"conditions": ["pan"], "conditions_status": "draft"})
    assert shot_conditions(a) == ["pan", "zoom"] and shot_conditions(b) == []
    with pytest.raises(ValueError, match="unknown condition tag"):
        shot_conditions(_shot("c", {"conditions": ["fog"], "conditions_status": "confirmed"}))
    reg = SimpleNamespace(shots={"a": a, "b": b})
    df = pd.DataFrame({"shot": ["a_masked", "b"], "e": [1.0, 2.0]})
    out = by_condition(df, reg)
    assert sorted(zip(out["shot"], out["condition_tag"], strict=True)) == [
        ("a_masked", "pan"),
        ("a_masked", "zoom"),
        ("b", "untagged"),
    ]


def test_measured_conditions_suggest_pan_and_zoom():
    n, fps, w = 50, 25.0, 1000
    H = np.repeat(np.eye(3)[None], n, 0)
    H[:, 0, 2] = np.arange(n) * 4.0  # the frame centre moves 4 px per frame = 0.1 widths / s
    pf = pd.DataFrame({"key_inliers": [800] * n, "f2f_rms_px": [0.3] * n})
    m = measured_conditions(pf, H, (w, 500), fps, has_overlay=True)
    assert m["pan_widths_per_s"] == pytest.approx(0.1) and "pan" in m["suggested"]
    assert "overlays" in m["suggested"] and "zoom" not in m["suggested"]
    H2 = np.repeat(np.eye(3)[None], n, 0) * np.r_[np.exp(0.002 * np.arange(n))][:, None, None]
    H2[:, 2, :] = [0, 0, 1]
    m2 = measured_conditions(pf.assign(key_inliers=50), H2, (w, 500), fps, False)
    assert {"zoom", "low_texture"} <= set(m2["suggested"])


def test_failures_are_blamed_on_the_first_stage_that_is_off():
    tool = _script("failure_analysis")
    fc = {"reg_car_sizes": 0.1, "pos_car_sizes": 0.4, "ground_point_car_sizes": 0.3}
    base = {
        "entry": "s",
        "t_s": 0.0,
        "car_size_px": 10.0,
        "has_tyres": True,
        "reg_e_C2": 0.5,
        "monitor_events": "",
    }
    df = pd.DataFrame(
        [
            base
            | {"frame": 1, "pos_e_C2": 8.0, "mgt_C2": 2.0, "gp_box_center": 1.0},  # registration
            base | {"frame": 2, "pos_e_C2": 8.0, "mgt_C2": 0.2, "gp_box_center": 6.0},  # gp / track
            base | {"frame": 3, "pos_e_C2": 8.0, "mgt_C2": 0.2, "gp_box_center": 1.0},  # tracking
            base | {"frame": 4, "pos_e_C2": 1.0, "mgt_C2": 0.2, "gp_box_center": 1.0},  # fine
            base
            | {
                "frame": 5,
                "pos_e_C2": np.nan,
                "mgt_C2": np.nan,
                "has_tyres": False,
                "reg_e_C2": 3.0,
            },  # RQ1 failure without tyres
        ]
    )
    rows = tool.keyframe_failures(df, fc, "box_center")
    assert [(r["frame"], r["stage"]) for r in rows] == [
        (1, "registration"),
        (2, "tracking or ground point"),
        (3, "tracking"),
        (5, "registration"),
    ]
    tracked = {"s": {2: (0, 0, 10, 10)}}
    rows = tool.keyframe_failures(df, fc, "box_center", tracked, {"s": {2: (0, 0, 10, 10)}})
    assert rows[1]["stage"] == "ground point"  # the box is right: the proxy is the problem
    rows = tool.keyframe_failures(df, fc, "box_center", tracked, {"s": {2: (50, 50, 10, 10)}})
    assert rows[1]["stage"] == "tracking"
    assert tool.iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(1 / 3)


def test_real_auc_labels_and_table():
    tool = _script("rq4_real")
    df = pd.DataFrame(
        {
            "car_size_px": 10.0,
            "reg_e_C2": [0.5, 2.0, 0.4, 3.0],
            "pos_e_C2": [1, 9, 2, np.nan],
            "mgt_C2": [0.5, 1, 0.5, np.nan],
            **{s: [0.1, 0.9, 0.2, 0.8] for s in tool.SIGNALS},
        }
    )
    lab = tool.labels(df, {"reg_car_sizes": 0.1, "pos_car_sizes": 0.4})
    assert list(lab["reg"]) == [False, True, False, True]
    assert lab["track"].iloc[1] and pd.isna(lab["track"].iloc[3])
    tab = tool.auc_table(lab, None)
    reg = tab[(tab["label"] == "reg") & (tab["signal"] == "c2_residual")].iloc[0]
    assert reg["auc_real"] == 1.0 and reg["failures"] == 2 and reg["keyframes"] == 4
    assert np.isnan(auc(np.array([1.0, 2.0]), np.array([0, 0])))  # no failure: no AUC


def test_results_index_runs_dependencies_first_and_knows_every_script():
    tool = _script("make_tables")
    names = [t.name for t in tool.order(["failures"])]
    assert names.index("real_runs") < names.index("rq3_real") < names.index("failures")
    for t in tool.TABLES:  # every command names a script that exists
        for cmd in t.commands:
            assert (PROJECT_ROOT / cmd[1]).exists(), cmd
        assert all(d in tool.BY_NAME for d in t.needs)
    # test shots' target cars only in test tables, always with --test-shot (task 0-7)
    assert {"hua2", "track_parking", "karting"} <= set(tool.TEST) and "shot01" in tool.DEV
    assert not set(tool.TEST) & set(tool.DEV)
    for t in tool.TABLES:
        for cmd in t.commands:
            if set(cmd) & set(tool.TEST):
                assert t.test and "--test-shot" in cmd, (t.name, cmd)


def test_target_car_drafts_follow_moving_cars_and_flag_on_track_stops():
    import yaml

    from aerialrace import stop_candidates as SC

    tool = _script("draft_target_cars")
    # two cars: one drives 30 px per sample to the right, one is parked; static camera
    samples = [
        SC.Sample(k, k * 0.5, (800, 400), [(100 + 30 * k, 100, 20, 10), (500, 300, 20, 10)])
        for k in range(6)
    ]
    homs = [np.eye(3)] * 5
    tr = tool.follow(samples, [None] * 6, homs, 0, 0, lambda a, b: 1.0, lambda *a: None)
    assert len(tr) == 6 and tr[1][2] == pytest.approx(30 / np.sqrt(200))
    parked = tool.follow(samples, [None] * 6, homs, 0, 1, lambda a, b: 1.0, lambda *a: None)
    assert all(m == 0 for _, _, m in parked[1:])  # followed, but never driving
    assert tool.on_track_stop({"reviewed_stops": "s_c01"})
    assert not tool.on_track_stop({"reviewed_stops": "s_c21 (pit/grid)"})
    assert not tool.on_track_stop({"reviewed_stops": ""})
    shot = SimpleNamespace(name="karting", video="data/raw/karting.mp4", stratum="kart")
    r = {"x": 10.4, "y": 20.6, "w": 44.0, "h": 23.0, "frame": "0", "candidate": 3, "driving_s": 4.5}
    doc = yaml.safe_load("real_shots:\n" + tool.entry_yaml(shot, r, "test"))
    e = doc["real_shots"]["karting"]
    assert e["init_box"] == [10, 21, 44, 23] and e["car_length_px"] == 44
    assert e["car_size_m"] == 1.6 and e["reinit_boxes"] == {}
