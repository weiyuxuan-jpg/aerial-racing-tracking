"""One ground point for every pipeline (task B-1): proxies, the config setting and its effect."""

import numpy as np
import pytest

from aerialrace.config import load_config
from aerialrace.pipeline import offtrack
from aerialrace.pipeline.real import condition_results
from aerialrace.pipeline.stage_c import measurements, tracker_jitter_r
from aerialrace.reference.ground_point import (
    box_bottom_centre,
    box_centre,
    ground_point,
    ground_points,
    proxy_name,
    setting,
    tyre_centroid,
)

BOX = (10.3, 20.7, 41.1, 19.9)
CONDITIONS = ("C1", "C2", "C3")


def _front_end(n: int, boxes=None) -> dict:
    """A static camera (identity registrations) and one box per frame."""
    boxes = np.tile([10.0, 20.0, 4.0, 2.0], (n, 1)) if boxes is None else boxes
    eye = {f"H_{c}": np.repeat(np.eye(3)[None], n, 0) for c in CONDITIONS}
    return {"t": np.arange(n) / 10, "boxes": boxes, "reinit": np.zeros(n, bool), **eye}


def test_proxies_in_either_spelling_and_the_box_centre_bit_for_bit():
    assert np.array_equal(ground_point(BOX, "box_center"), box_centre(BOX))
    assert np.array_equal(ground_point(BOX, "box_centre"), box_centre(BOX))
    assert np.array_equal(ground_point(BOX, "bottom_center"), box_bottom_centre(BOX))
    np.testing.assert_allclose(ground_point(BOX, "lower_centre"), [30.85, 20.7 + 0.55 * 19.9])
    boxes = np.random.default_rng(0).random((50, 4)) * 400
    boxes[3] = np.nan  # no measurement stays none
    centre = boxes[:, :2] + boxes[:, 2:] / 2
    np.testing.assert_array_equal(ground_points(boxes, "box_center"), centre)
    assert ground_points(boxes.astype(np.float32)).dtype == np.float32
    assert offtrack.ground_point is ground_point  # the road test uses the same function


def test_the_tyre_centroid_is_the_reference_not_a_box_proxy():
    with pytest.raises(ValueError, match="M-GT"):
        ground_point(BOX, "tyre_centroid")
    with pytest.raises(ValueError, match="unknown ground point"):
        proxy_name("roof")
    tyres = {"fl": (0, 0, 0, "a"), "fr": (4, 0, 0, "a"), "rl": (0, 2, 1, "a"), "rr": (4, 2, 0, "a")}
    np.testing.assert_allclose(tyre_centroid(tyres), [2, 1])
    del tyres["rr"]
    assert np.isnan(tyre_centroid(tyres)).all()  # all four or none (protocol section 6)


def test_the_setting_reaches_the_measurements():
    assert setting(load_config()) == "box_center" and setting({}) == "box_centre"
    n = 5
    fe = _front_end(n)
    default = measurements(fe, None, "auto")
    for c, z in measurements(fe, None, "auto", how="box_center").items():
        np.testing.assert_array_equal(z, default[c])
    low = measurements(fe, None, "auto", how="bottom_center")
    for c in ("C0", *CONDITIONS):  # half the box height lower
        np.testing.assert_allclose(low[c] - default[c], np.tile([0.0, 1.0], (n, 1)))
    with pytest.raises(ValueError, match="M-GT"):
        measurements(fe, None, "auto", how="tyre_centroid")
    truth = {"ground_frame": np.ones((n, 2))}  # M-GT: the true point, whatever the proxy
    np.testing.assert_array_equal(measurements(fe, truth, "gt", how="tyre_centroid")["C1"], 1.0)


def test_the_measurement_noise_follows_the_proxy():
    n = 40
    dh = np.random.default_rng(1).normal(0, 2, n)
    true = np.tile([100.0, 50.0, 20.0, 10.0], (n, 1))
    tracked = true.copy()
    tracked[:, 1] -= dh / 2  # the box grows and shrinks about a fixed centre
    tracked[:, 3] += dh
    fe, truth = _front_end(n, tracked), {"box": true}
    assert tracker_jitter_r(fe, truth) == pytest.approx(0.0, abs=1e-12)
    assert tracker_jitter_r(fe, truth, "bottom_center") > 0.1  # its bottom edge moves


def test_the_trajectory_moves_with_the_setting():
    n = 30
    boxes = np.column_stack([10 + 3.0 * np.arange(n), np.full(n, 20.0), np.full(n, 4.0),
                             np.full(n, 2.0)])  # fmt: skip
    kcfg = load_config()["tracking"]["kalman"] | {"split_on_invalid": False}
    qs = dict.fromkeys(("C0", *CONDITIONS), 50.0)
    centre = condition_results(_front_end(n, boxes), kcfg, 1.0, qs)
    same = condition_results(_front_end(n, boxes), kcfg, 1.0, qs, how="box_center")
    low = condition_results(_front_end(n, boxes), kcfg, 1.0, qs, how="bottom_center")
    np.testing.assert_array_equal(same["C2"]["x_s"], centre["C2"]["x_s"])
    shift = low["C2"]["x_s"] - centre["C2"]["x_s"]
    np.testing.assert_allclose(shift[:, :2], np.tile([0.0, 1.0], (n, 1)), atol=1e-9)
    np.testing.assert_allclose(shift[:, 2:], 0.0, atol=1e-9)  # same speeds


def test_offsets_are_grouped_by_the_heading_in_the_image():
    import importlib.util
    import sys

    from aerialrace.config import PROJECT_ROOT

    spec = importlib.util.spec_from_file_location(
        "compare_ground_points", PROJECT_ROOT / "scripts" / "compare_ground_points.py"
    )
    tool = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = tool
    spec.loader.exec_module(tool)
    G = np.diag([2.0, 2.0, 1.0])  # world -> frame: scale 2, no rotation
    assert tool.image_heading(G, (5, 5), 0.0) == pytest.approx(0.0)
    assert tool.image_heading(G, (5, 5), 90.0) == pytest.approx(90.0)
    assert tool.image_heading(G, (5, 5), 135.0) == pytest.approx(45.0)  # folded to 0-90
    np.testing.assert_allclose(tool.to_world(G, np.array([[4.0, 6.0]])), [[2.0, 3.0]])
    import pandas as pd

    off = pd.DataFrame({"source": "true box", "proxy": "bottom_center",
                        "image_heading_deg": [10.0, 80.0], "dx_m": [1.0, 0.0],
                        "dy_m": [0.0, 2.0]})  # fmt: skip
    h = tool.by_heading(off).set_index("heading")
    assert h.loc["all headings", "frames"] == 2
    assert h.loc["across the image (0-30 deg)", "median_m"] == pytest.approx(1.0)
    assert h.loc["up / down the image (60-90 deg)", "median_m"] == pytest.approx(2.0)
