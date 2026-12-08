"""Task C-6 (2): the karting monitor sensitivity check (scripts/kart_monitor_sensitivity.py)."""

import importlib.util
import sys

import pandas as pd

from aerialrace.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from aerialrace.pipeline.real import shot_tracker_settings


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_variants_scale_the_configured_bounds_and_leave_off_checks_off():
    tool = _script("kart_monitor_sensitivity")
    mon = {"max_decel": 9.0, "moving_speed": 1.5, "max_jump": 0.5}
    reacq = {"min_speed": 1.5}
    assert tool.variant_overrides(mon, reacq, {}, 1.875) == {}
    ov = tool.variant_overrides(mon, reacq, tool.VARIANTS["moving_x2"][1], 1.875)
    assert ov == {"monitor": {"moving_speed": 3.0}, "reacquire": {"min_speed": 3.0}}
    ov = tool.variant_overrides(mon, reacq, tool.VARIANTS["kart_physical"][1], 3.0 / 1.6)
    assert ov["monitor"] == {"max_decel": 16.875, "moving_speed": 2.8125}
    assert ov["reacquire"] == {"min_speed": 2.8125}
    th = tool.thresholds(mon, reacq, ov)
    assert th["monitor.max_jump"] == 0.5 and th["monitor.max_decel"] == 16.875
    off = tool.variant_overrides(
        {**mon, "moving_speed": None}, reacq, {"monitor.moving_speed": 2}, 1
    )
    assert off == {}  # a check that is off stays off


def test_variant_config_extends_the_base_and_only_overrides_the_monitor(tmp_path):
    tool = _script("kart_monitor_sensitivity")
    base = load_config()
    entry = base["real_shots"]["karting"]
    path = tmp_path / "v" / "config.yaml"
    ov = {"monitor": {"max_decel": 4.5}}
    tool.write_config(path, DEFAULT_CONFIG, tmp_path / "v", "karting", entry, ov)
    cfg = load_config(path)
    assert cfg["paths"]["outputs"] == str(tmp_path / "v")
    got = cfg["real_shots"]["karting"]
    assert got["init_box"] == entry["init_box"] and got["video"] == entry["video"]
    mon, _ = shot_tracker_settings(cfg["real"], got, "karting")
    assert mon["max_decel"] == 4.5
    assert mon["moving_speed"] == base["real"]["monitor"]["moving_speed"]
    assert cfg["real_shots"]["shot01"] == base["real_shots"]["shot01"]  # other entries unchanged


def test_tracker_differences_and_verdict(tmp_path):
    tool = _script("kart_monitor_sensitivity")
    a = pd.DataFrame({"measured": [True, True, False], "csrt_x": [1.0, 2, 3], "csrt_y": [0.0] * 3,
                      "csrt_w": [5.0] * 3, "csrt_h": [5.0] * 3})  # fmt: skip
    b = a.copy()
    assert tool.tracker_differences(a, b) == {
        "frames_measured_differently": 0,
        "max_box_shift_px": 0,
    }
    b.loc[1, "csrt_x"] = 4.5
    b.loc[2, "measured"] = True
    assert tool.tracker_differences(a, b) == {
        "frames_measured_differently": 1,
        "max_box_shift_px": 2.5,
    }
    row = {"variant": "full_size", "change": "", "measured_frames": 10, "losses": "none",
           "reacquired": 0, "flag_frames": "none", "candidates_C2": 0,
           "frames_measured_differently": 0, "max_box_shift_px": 0.0}  # fmt: skip
    same = row | {"variant": "decel_x2"}
    v = tool.report([row, same], "karting", 1.875, False, tmp_path / "r.md")
    assert v["changed"] == [] and v["verdict"].startswith("no variant")
    other = row | {"variant": "jump_x0.5", "flag_frames": "jump 3", "max_box_shift_px": 4.0}
    v = tool.report([row, other], "karting", 1.875, True, tmp_path / "r.md")
    assert v["changed"] == [
        {"variant": "jump_x0.5", "differs_in": ["flag_frames", "tracker boxes"]}
    ]
    assert "DRAFT" in (tmp_path / "r.md").read_text()
