"""Synthetic RQ2 over several test realisations (task C-5): seeds and the summary across shots."""

import importlib.util
import sys

import pandas as pd
import pytest

from aerialrace.config import PROJECT_ROOT, load_config


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_realisations_get_their_own_seed_and_folder():
    tool = _script("make_synthetic")
    sc = {"seed": 4, "jitter": {"pos_px": 1.0}}
    assert tool.realisation("follow_car", sc, 0, 1000) == ("follow_car", sc)
    name, s3 = tool.realisation("follow_car", sc, 3, 1000)
    assert name == "follow_car_s3" and s3["seed"] == 3004 and sc["seed"] == 4  # not changed
    cfg = load_config()
    assert cfg["synthetic"]["seed_stride"] == cfg["rq4"]["seed_stride"]
    test = cfg["stage_c"]["test"]
    assert len(test) >= 5 and len(set(test)) == len(test)
    assert cfg["stage_c"]["dev"] not in test  # never tuned on a test shot


def test_the_summary_gives_mean_and_range_over_test_shots():
    tool = _script("stage_c_tracking")
    rows = []
    for shot, rmse in (("a", 0.4), ("b", 0.6), ("c", 0.5)):
        for traj in ("filtered", "smoothed"):
            key = {"shot": shot, "role": "test", "source": "M-auto", "condition": "C2", "q": 3e4}
            rows.append(key | {"trajectory": traj, "pos_rmse_m": rmse, "coverage": 1.0})
    across = tool.test_summary(pd.DataFrame(rows))
    sm = across[across.trajectory == "smoothed"].iloc[0]
    assert sm["shots"] == 3 and sm["pos_rmse_m_mean"] == pytest.approx(0.5)
    assert (sm["pos_rmse_m_min"], sm["pos_rmse_m_max"]) == (0.4, 0.6)
    assert "q_mean" not in across  # tuned once on the dev shot: not a result
    rec = tool.across_records(across)
    assert rec == [
        {"source": "M-auto", "condition": "C2", "shots": 3, "coverage": "1.000 [1.000, 1.000]",
         "pos_rmse_m": "0.500 [0.400, 0.600]"}
    ]  # fmt: skip
