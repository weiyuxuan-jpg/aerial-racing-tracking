"""Stage C / D cores on in-memory shots: occlusion-aware re-initialisation, quality signals."""

import cv2
import numpy as np
import pandas as pd
import pytest

from aerialrace.config import load_config
from aerialrace.events.stop_rule import StopRuleParams
from aerialrace.pipeline.stage_c import (
    QUALITY,
    invalid_fractions,
    measurements,
    registration_errors,
    registration_valid,
    reviewable,
    run_front_end,
    split_masks,
    truth_from_sequence,
)
from aerialrace.pipeline.stage_d import evaluate_shot, pooled
from aerialrace.synthetic.generator import SyntheticSequence

FRAME = (480, 360)
FPS = 10.0


def textured_world(size=(600, 1400)) -> np.ndarray:
    rng = np.random.default_rng(1)
    img = cv2.GaussianBlur((rng.random(size) * 255).astype(np.uint8), (0, 0), 2.0)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def shot(**extra) -> SyntheticSequence:
    sc = {
        "start": {"centre": [300, 300]},
        "follow": {"lag_s": 0.0, "smoothing_s": 0.0},
        "segments": [{"duration_s": 4.0}],
        "car": {
            "speed_profile": [[0, 100], [4, 100]],
            "centre_line": [[100, 300], [700, 300], [1300, 300]],
            "start_s_px": 300.0,
        },
        **extra,
    }
    return SyntheticSequence(textured_world(), sc, FRAME, FPS)


def front_end(seq: SyntheticSequence) -> tuple[dict, dict]:
    cfg = load_config()
    reg = cfg["registration"] | {"work_scale": 1.0, "max_corners": 400}
    truth = truth_from_sequence(seq)
    frames = ((f.idx, f.t, f.image) for f in seq)
    fe = run_front_end(frames, truth, reg, cfg["tracking"], FPS, seq.n_frames, progress=False)
    return fe, truth


def test_no_reinit_while_the_car_is_hidden_and_quality_is_recorded():
    seq = shot(occluders=[{"kind": "bridge", "time_s": [1.5, 2.5], "half_width_px": 60}])
    fe, truth = front_end(seq)
    hidden = ~reviewable(truth, 0.5)
    assert hidden[17:24].all() and not hidden[:13].any() and not hidden[28:].any()
    assert not fe["reinit"][hidden].any()  # nobody can redraw the box of a hidden car
    measured = np.all(np.isfinite(fe["boxes"]), axis=1)
    assert measured[~hidden].all()
    # under the bridge, the measurement is CSRT's own guess (or none), never the true box
    under = hidden & measured
    assert not np.any(np.all(np.isclose(fe["boxes"][under], truth["box"][under]), axis=1))
    for k in QUALITY:  # frame 0 has no pair and no keyframe registration
        assert np.isnan(fe[f"q_{k}"][0]) == k.startswith(("c1", "c2"))
        assert np.isfinite(fe[f"q_{k}"][1:]).all()
    assert np.nanmedian(fe["q_c1_inlier_ratio"]) > 0.9
    assert (fe["q_c2_fit_used"][1:] == 1).all() and (fe["q_c2_valid"][1:] == 1).all()
    err = registration_errors(fe, truth)
    assert np.nanmax(err["C2"]) < 1.0 and err["C0"][-1] > 100  # the camera follows the car


def test_frames_with_invalid_registration_are_not_measured():
    n, nan = 6, np.nan
    fe = {
        "t": np.arange(n) / FPS,
        "boxes": np.tile([10.0, 20.0, 4.0, 2.0], (n, 1)),
        "q_c1_valid": np.array([nan, 1, 0, 1, 1, 1]),  # frame 0: no fit, it is the reference
        "q_c2_valid": np.array([nan, 1, 1, 0, 1, 1]),
        **{f"H_{c}": np.repeat(np.eye(3)[None], n, 0) for c in ("C1", "C2", "C3")},
    }
    fe["H_C3"][4] = nan  # keyframe not anchored
    valid = registration_valid(fe)
    assert valid["C0"].all()  # no registration, nothing to fail
    np.testing.assert_array_equal(valid["C1"], [1, 1, 0, 1, 1, 1])
    np.testing.assert_array_equal(valid["C2"], [1, 1, 1, 0, 1, 1])
    np.testing.assert_array_equal(valid["C3"], [1, 1, 1, 0, 0, 1])
    z = measurements(fe, None, "auto", valid)
    assert np.isnan(z["C1"][2]).all() and np.isnan(z["C2"][3]).all()
    assert np.isfinite(np.delete(z["C1"], 2, axis=0)).all() and np.isfinite(z["C0"]).all()
    old = measurements(fe, None, "auto")  # no validity given: mapped as before
    assert np.isfinite(old["C1"]).all() and np.isfinite(old["C2"]).all()
    assert split_masks(fe, {"split_on_invalid": False}) is None
    assert split_masks(fe, {}) is None  # configs from before the switch keep the old behaviour
    np.testing.assert_array_equal(split_masks(fe, {"split_on_invalid": True})["C3"], valid["C3"])
    assert invalid_fractions(fe) == {"C1": round(1 / 6, 4), "C2": round(1 / 6, 4), "C3": 0.3333}
    # a front end cached before the quality signals were recorded
    old_fe = {k: v for k, v in fe.items() if not k.startswith("q_")}
    assert invalid_fractions(old_fe) is None
    assert split_masks(old_fe, {"split_on_invalid": False}) is None  # still runs as before
    with pytest.raises(ValueError, match="without --reuse"):
        split_masks(old_fe, {"split_on_invalid": True})


def stop_table(t, v, valid=None) -> pd.DataFrame:
    vx = np.asarray(v, float)
    return pd.DataFrame(
        {
            "t_s": t,
            "status": "measured",
            "valid": np.ones(len(t), bool) if valid is None else valid,
            **{f"{k}_{tag}": vx if k == "vx" else 0.0 for k in ("vx", "vy") for tag in "fs"},
        }
    )


def test_stage_d_core_on_in_memory_trajectories():
    t = np.arange(0, 20, 0.1)
    v = np.where((t >= 8) & (t <= 11), 0.0, 100.0)
    stops = [{"slow_s": [8.0, 11.0]}]
    trajectories = {
        ("auto", "C2"): stop_table(t, v),
        ("auto", "C3"): stop_table(t, v, valid=t < 5),  # the stop is not observed: excluded
    }
    p = StopRuleParams()
    key = {"factor": "noise_sigma", "level": 2}
    cands, stop_rows, metrics, package = evaluate_shot("s", stops, 10.0, trajectories, p, 0.3, key)
    m = pd.DataFrame(metrics)
    c2 = m[(m["condition"] == "C2") & (m["trajectory"] == "smoothed")].iloc[0]
    assert (c2["tp"], c2["fp"], c2["fn"]) == (1, 0, 0) and c2["factor"] == "noise_sigma"
    assert c2["onset_errors_s"][0] == pytest.approx(0.0, abs=0.11)
    c3 = m[m["condition"] == "C3"].iloc[0]
    assert c3["excluded_stops"] == 1 and c3["stops"] == 0
    assert len(package["candidates"]) == 1 and len(stop_rows) == 4
    pool = pooled(pd.concat([m, m]), by=("factor", "condition"))
    assert pool.set_index("condition").loc["C2", "tp"] == 4  # 2 copies x filtered + smoothed
