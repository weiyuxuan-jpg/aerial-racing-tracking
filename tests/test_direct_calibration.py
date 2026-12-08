"""C2 / C3 direct-registration bounds from dev shots (task A-4): flags, choice, revalidation."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aerialrace.config import PROJECT_ROOT

BEFORE = {
    "min_overlap": 0.3,
    "min_inliers": 100,
    "min_inlier_ratio": 0.5,
    "max_rms_px": 2.0,
    "max_correction_px": 50.0,
}


@pytest.fixture(scope="module")
def cal():
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))  # it imports rq3_synthetic, rq4_sweep
    name = "calibrate_direct_quality"
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _fits(**cols):
    n = len(next(iter(cols.values())))
    base = {
        "fit_ok": [True] * n,
        "n_inliers": [500] * n,
        "inlier_ratio": [0.9] * n,
        "rms_px": [0.5] * n,
        "overlap": [0.9] * n,
        "correction_px": [1.0] * n,
        "err_fit_px": [0.1] * n,
        "set": ["a"] * n,
    }
    return pd.DataFrame(base | cols)


def test_flags_and_rates(cal):
    df = _fits(
        fit_ok=[True, True, True, False],
        inlier_ratio=[0.9, 0.2, 0.9, 0.0],
        correction_px=[1.0, 1.0, 40.0, 0.0],
        err_fit_px=[0.1, 0.3, 30.0, math.nan],
    )
    assert list(cal.flags(df, BEFORE)) == [False, True, False, True]
    assert list(cal.flags(df, BEFORE | {"max_correction_px": 25})) == [False, True, True, True]
    off = dict.fromkeys(BEFORE)  # every bound off: only the failed fit is rejected
    assert list(cal.flags(df, off)) == [False, False, False, True]
    bad = cal.bad_fits(df, 10.0)
    assert list(bad) == [False, False, True, True]  # a failed fit counts as bad
    r = cal.rates(cal.flags(df, BEFORE), bad)
    assert r["caught"] == 0.5 and r["false_flags"] == 0.5


def test_choose_respects_the_budget_then_stays_near_current(cal):
    df = _fits(
        inlier_ratio=[0.95, 0.4, 0.4, 0.95, 0.3],
        correction_px=[1.0, 1.0, 1.0, 30.0, 60.0],
        err_fit_px=[0.1, 0.2, 0.2, 15.0, 40.0],
    )
    grid = {"min_inlier_ratio": [0.0, 0.5], "max_correction_px": [25, 50, None]}
    scored = cal.score_grid(df, grid, 10.0)
    current = {"min_inlier_ratio": 0.5, "max_correction_px": 50.0}
    # flagging the two good fits at ratio 0.4 would exceed a 1 % false-flag budget
    assert cal.choose(scored, grid, current, 0.01) == {
        "min_inlier_ratio": 0.0,
        "max_correction_px": 25,
    }
    # with a loose budget, ratio 0.5 + correction 25 also catches both: equal catch, more
    # false flags, so still the first
    assert cal.choose(scored, grid, current, 1.0)["max_correction_px"] == 25


def test_revalidate_uses_cached_signals(cal):
    nan, inf = math.nan, math.inf
    fe = {
        "q_c2_inliers": np.array([nan, 400, 60, 400, 0]),
        "q_c2_inlier_ratio": np.array([nan, 0.9, 0.25, 0.9, 0.0]),
        "q_c2_rms_px": np.array([nan, 0.5, 1.2, 0.5, inf]),
        "q_c2_correction_px": np.array([nan, 1.0, 2.0, 1.0, 0.0]),
        # frame 3 passed every cached check before and still failed: its overlap was too low
        "q_c2_valid": np.array([nan, 1.0, 0.0, 0.0, 0.0]),
    }
    new = BEFORE | {"min_inliers": 0, "min_inlier_ratio": 0.1, "max_correction_px": 25}
    out = cal.revalidate(fe, new, BEFORE)["q_c2_valid"]
    assert np.isnan(out[0])  # frame 0 stays the reference
    assert list(out[1:]) == [1.0, 1.0, 0.0, 0.0]  # frame 4: the fit failed (infinite residual)
    with pytest.raises(ValueError):
        cal.revalidate(fe, new | {"min_overlap": 0.1}, BEFORE)


def test_dotted_shot_ids_keep_their_names(cal):
    root = Path("/x")
    assert cal._file(root, "rq4/dev_zoom_rate_0.05_s0", ".csv.gz").name == (
        "dev_zoom_rate_0.05_s0.csv.gz"
    )
    assert cal.f1_all(9, 0, 10) == pytest.approx(18 / 19)  # one excluded stop = one miss
