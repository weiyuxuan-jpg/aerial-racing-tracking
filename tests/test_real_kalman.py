"""Real-data Kalman parameters: R from repeated annotations (task C-2), q tuned on real
development shots (task C-3), and how run_real_shot.py applies them."""

import importlib.util
import sys

import numpy as np
import pytest

from aerialrace.config import PROJECT_ROOT, load_config
from aerialrace.pipeline.real import apply_overrides, kalman_overrides
from aerialrace.pipeline.stage_c import tune_q


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_r_is_the_robust_per_pass_variance_in_car_sizes():
    tool = _script("annotation_jitter")
    rng = np.random.default_rng(0)
    sigma_px, size = 1.5, 30.0
    rows = []
    for f in range(400):
        x, y = rng.uniform(100, 900, 2)
        for p in (1, 2):
            dx, dy = rng.normal(0, sigma_px, 2)  # each pass: its own jitter of the box
            rows.append(
                {
                    "frame": f,
                    "pass": p,
                    "x": x + dx - 15,
                    "y": y + dy - 15,
                    "w": size,
                    "h": size,
                    "date": f"2026-12-0{p}",
                }
            )
    d, same = tool.pair_differences(rows, "box_center")
    assert len(d) == 400 and not any(same)
    r = tool.r_from_differences(d)
    assert r == pytest.approx((sigma_px / size) ** 2, rel=0.15)  # car sizes^2
    with pytest.raises(ValueError, match=">= 3 frames"):
        tool.r_from_differences(d[:2])
    frames = tool.sample_frames(np.r_[np.zeros(10, bool), np.ones(100, bool)], 20, 0)
    assert len(frames) == 20 and min(frames) >= 10 and frames == sorted(set(frames))


def test_overrides_replace_r_and_q_in_car_sizes(tmp_path):
    rc = load_config()["real"]
    ov = kalman_overrides(rc)
    assert ov["r_cs2"] is None and ov["q_cs"] is None  # default: the synthetic tuning
    assert apply_overrides(3.0, {"C2": 10.0}, 30.0, ov) == (3.0, {"C2": 10.0})
    (tmp_path / "r.yaml").write_text("r_cs2: 0.001\nsource: test\n")
    (tmp_path / "q.yaml").write_text("q_cs: {C1: 2.0, C2: 3.0}\n")
    rc = rc | {
        "kalman": rc["kalman"]
        | {"r_from_annotation": str(tmp_path / "r.yaml"), "tuned": str(tmp_path / "q.yaml")}
    }
    ov = kalman_overrides(rc)
    assert "test" in ov["sources"]["r"]
    r, qs = apply_overrides(3.0, {"C0": 1.0, "C1": 1.0, "C2": 1.0}, 30.0, ov)
    assert r == pytest.approx(0.9) and qs == pytest.approx(
        {"C0": 2700.0, "C1": 1800.0, "C2": 2700.0}
    )  # C0 takes C2's q
    (tmp_path / "q.yaml").write_text("criterion: nis\n")
    with pytest.raises(ValueError, match="has no q_cs"):
        kalman_overrides(rc)


def test_tune_q_takes_the_first_best_and_the_nis_score_targets_the_chi2_median():
    q, sc, tried = tune_q(lambda q: {"v": abs(q - 3)}, [1, 3, 5, 3], lambda r: r["v"])
    assert q == 3 and sc == 0 and len(tried) == 4
    assert tune_q(lambda q: {}, [1], lambda r: float("nan"))[0] is None
    tool = _script("tune_real_kalman")
    nis = np.random.default_rng(0).chisquare(2, 5000)
    assert tool.nis_score({"nis": nis}) < 0.05  # consistent filter: score near 0
    assert tool.nis_score({"nis": nis / 10}) > 2  # R far too large: NIS far too small
    assert np.isnan(tool.nis_score({"nis": nis[:5]}))


def test_rq3_real_counts_stops_with_their_onset_and_wilson_intervals(tmp_path, monkeypatch):
    tool = _script("rq3_real")
    assert tool.wilson(0, 0) is None
    lo, hi = tool.wilson(8, 10)
    assert lo < 0.8 < hi and 0 <= lo and hi <= 1
    counted, pit = tool.reviewed_stops("hua2")  # task 0-3's reviewed stops
    # all 22 in the pit lane since 2026-12-07 (task D-1: s_c01, the head of the queue, moved in)
    assert len(counted) == 0 and len(pit) == 22
    s_c01 = next(s for s in pit if s["stop_id"] == "s_c01")
    assert s_c01["onset_in_clip"] is False


def test_rq3_real_scores_only_the_target_cars_stops():
    """Task 0-3 reviewed every car's stops; a run follows one target car (task D-5)."""
    import pandas as pd

    tool = _script("rq3_real")
    track = pd.DataFrame(
        {
            "frame": [0, 1, 2, 40],
            "measured": [True, True, False, True],
            "csrt_x": [100.0, 102.0, 0.0, 500.0],
            "csrt_y": [100.0, 100.0, 0.0, 100.0],
            "csrt_w": [40.0, 40.0, 0.0, 40.0],
            "csrt_h": [20.0, 20.0, 0.0, 20.0],
        }
    )

    def stop(sid, box, frame):
        return {"stop_id": sid, "box": box, "box_frame": frame}

    mine = stop("s_c01", (98.0, 101.0, 42.0, 19.0), 1)
    other = stop("s_c02", (300.0, 100.0, 40.0, 20.0), 1)
    lost = stop("s_c03", (100.0, 100.0, 40.0, 20.0), 20)  # nearest tracked frame 19 away
    event = stop("s_e01", None, None)
    assert tool.stop_identity(mine, track) == "target"
    assert tool.stop_identity(other, track) == "other car"
    assert tool.stop_identity(lost, track) == "unknown: target not tracked"
    assert tool.stop_identity(event, track) == "unknown: no box"
    assert tool.stop_identity(mine, None) == "unknown: no tracker.csv"
    keep, pit, rest = tool.target_stops([mine, other, lost, event], [], track)
    assert [s["stop_id"] for s in keep] == ["s_c01", "s_e01"] and pit == []
    assert [s["stop_id"] for s in rest] == ["s_c02", "s_c03"]
    # on the real data: every reviewed stop has its candidate's box (s_c01 from the first sample)
    counted, pit = tool.reviewed_stops("hua2")
    s_c01 = next(s for s in counted + pit if s["stop_id"] == "s_c01")
    assert s_c01["box"] is not None and s_c01["box_frame"] == 0
