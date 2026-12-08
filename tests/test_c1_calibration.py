"""C1 validity bounds from dev shots (task A-5): signals, flags, revalidation, choice."""

import importlib.util
import math
import sys

import numpy as np
import pandas as pd
import pytest

from aerialrace.config import PROJECT_ROOT

QUALITY = {
    "min_inliers": 100,
    "min_inlier_ratio": 0.5,
    "max_rms_px": 2.0,
    "max_scale_change": 0.05,
    "max_rotation_deg": 2.0,
}


@pytest.fixture(scope="module")
def cal():
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))  # it imports rq4_sweep
    name = "calibrate_c1_quality"
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rot(deg: float, scale: float = 1.0) -> np.ndarray:
    a = math.radians(deg)
    return np.array(
        [
            [scale * math.cos(a), -scale * math.sin(a), 0],
            [scale * math.sin(a), scale * math.cos(a), 0],
            [0, 0, 1.0],
        ]
    )


def _front_end() -> dict:
    """Six frames; C1's steps: fine, low ratio, failed fit (identity), 3 deg roll, 8 % zoom."""
    steps = [np.eye(3), _rot(0.1), _rot(0.1), np.eye(3), _rot(3.0), _rot(0.0, 1.08)]
    H = np.array(steps)  # H_{0<-t} = H_{0<-t-1} . H_{t-1<-t}
    for i in range(1, len(steps)):
        H[i] = H[i - 1] @ steps[i]
    nan, inf = math.nan, math.inf
    return {
        "t": np.arange(6) / 24,
        "frame_size": np.array([640, 480]),
        "H_C1": H,
        "q_c1_inliers": np.array([nan, 800, 300, 0, 800, 800]),
        "q_c1_inlier_ratio": np.array([nan, 0.9, 0.4, 0.0, 0.9, 0.9]),
        "q_c1_rms_px": np.array([nan, 0.5, 0.9, inf, 0.5, 0.5]),
        "q_c1_valid": np.array([nan, 1.0, 0.0, 0.0, 0.0, 0.0]),
    }


def test_signals_and_flags_from_the_cache(cal):
    sig = cal.signals(_front_end())
    assert list(sig["frame"]) == [1, 2, 3, 4, 5]  # frame 0 is the reference
    assert sig["rotation_deg"].iloc[3] == pytest.approx(3.0)
    assert sig["scale_change"].iloc[4] == pytest.approx(0.08)
    ft = cal.flag_table(sig, QUALITY)
    assert list(ft["min_inlier_ratio"]) == [False, True, False, False, False]
    assert list(ft["fit_failed"]) == [False, False, True, False, False]
    assert not ft.loc[ft["fit_failed"], ["min_inliers", "min_inlier_ratio"]].any(axis=None)
    assert list(ft["max_rotation_deg"]) == [False, False, False, True, False]
    assert list(ft["max_scale_change"]) == [False, False, False, False, True]
    # the cached validity is reproduced by the bounds it ran with
    assert list(cal.flagged(sig, QUALITY)) == list(sig["cached_valid"] == 0)


def test_revalidate_keeps_failed_fits_and_other_bounds(cal):
    out = cal.revalidate(_front_end(), QUALITY | {"min_inlier_ratio": 0.35})["q_c1_valid"]
    assert np.isnan(out[0])
    assert list(out[1:]) == [1.0, 1.0, 0.0, 0.0, 0.0]  # only the low-ratio step becomes valid
    off = dict.fromkeys(QUALITY)  # every bound off: only the failed fit stays invalid
    assert list(cal.revalidate(_front_end(), off)["q_c1_valid"][1:]) == [1, 1, 0, 1, 1]


def test_choose_best_f1_without_mgt_regression(cal):
    def row(label, ratio, f1, invalid, pos, speed):
        return {"candidate": label, "min_inlier_ratio": ratio, "all_M-auto_f1": f1,
                "all_c1_invalid": invalid, "a_M-gt_pos_rms_m": pos,
                "a_M-gt_speed_rms_ms": speed}  # fmt: skip

    table = pd.DataFrame(
        [
            row("current", 0.5, 0.95, 0.3, 1.0, 1.0),
            row("ratio 0.4", 0.4, 0.99, 0.1, 1.0, 0.8),
            row("ratio 0.35", 0.35, 0.99, 0.05, 1.0, 0.8),
            row("ratio 0", 0.0, 1.00, 0.0, 1.1, 0.8),  # best F1, but M-GT position 10 % worse
        ]
    )
    assert cal.choose(table, ["a"], 0.02) == "ratio 0.35"  # tie on F1: fewer invalid frames
    assert cal.choose(table, ["a"], 0.2) == "ratio 0"
    assert cal.f1_all(9, 0, 10) == pytest.approx(18 / 19)  # one excluded stop = one miss
