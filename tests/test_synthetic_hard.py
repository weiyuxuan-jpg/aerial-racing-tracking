"""Harder synthetic shots (RQ4): rival cars, occluders and the difficulty knobs keep exact truth."""

import math

import cv2
import numpy as np
import pytest

from aerialrace.synthetic.camera import CameraPath
from aerialrace.synthetic.difficulty import (
    apply_factor,
    blur_length_px,
    resolve_scenario,
    with_blur,
    with_jitter_scale,
    with_rival,
    with_zoom_oscillation,
)
from aerialrace.synthetic.generator import SyntheticSequence
from aerialrace.synthetic.track import CarMotion, CentreLine, RivalMotion, SpeedProfile

FRAME = (480, 360)
LINE = [[100, 300], [400, 300], [700, 300], [1000, 300], [1300, 300]]  # straight, heading 0
CRUISE = [[0, 100], [6, 100]]  # constant 100 px/s


def flat_world(size=(600, 1400)) -> np.ndarray:
    rng = np.random.default_rng(0)
    grey = 120 + 6 * cv2.GaussianBlur(rng.standard_normal(size), (0, 0), 2)
    return cv2.cvtColor(np.clip(grey, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def scenario(**extra) -> dict:
    return {
        "start": {"centre": [300, 300]},
        "follow": {"lag_s": 0.0, "smoothing_s": 0.0},
        "segments": [{"duration_s": 6.0}],
        "car": {
            "speed_profile": CRUISE,
            "colour": "#ff0000",
            "centre_line": LINE,
            "start_s_px": 300.0,
        },
        **extra,
    }


def red(img: np.ndarray) -> np.ndarray:
    return (img[..., 2] > 150) & (img[..., 1] < 90) & (img[..., 0] < 90)


def box(st: dict) -> list[float]:
    return [st["bbox_x"], st["bbox_y"], st["bbox_w"], st["bbox_h"]]


def inside(mask: np.ndarray, b) -> int:
    x, y, w, h = (int(round(v)) for v in b)
    return int(mask[max(0, y) : y + h + 1, max(0, x) : x + w + 1].sum())


# ---------------------------------------------------------------- rival car


def test_rival_gap_lateral_offset_and_speed_are_exact():
    target = CarMotion(CentreLine(LINE), SpeedProfile(CRUISE), 300.0)
    rival = RivalMotion(target, [[1, -200], [3, 200]], lateral_px=30.0)
    for t, gap in ((0.0, -200.0), (2.0, 0.0), (5.0, 200.0)):
        np.testing.assert_allclose(rival.position(t), target.position(t) + [gap, 30.0], atol=1e-6)
    assert float(rival.gap(1.5)) == pytest.approx(-200 + 400 * (0.25**2 * (3 - 0.5)))
    t = np.linspace(0.2, 4.8, 47)
    numeric = (rival.arc_length(t + 1e-6) - rival.arc_length(t - 1e-6)) / 2e-6
    np.testing.assert_allclose(rival.speed(t), numeric, atol=1e-3)
    assert float(rival.speed(2.0)) == pytest.approx(100 + 1.5 * 400 / 2)  # smoothstep peak
    with pytest.raises(ValueError, match="backwards"):
        RivalMotion(target, [[1, 200], [2, -200]])  # would need to reverse at 300 px/s
    behind = RivalMotion(target, [[0, -80]])  # one keyframe: a constant gap
    np.testing.assert_allclose(behind.position(4.0), target.position(4.0) - [80.0, 0.0])
    assert float(behind.speed(4.0)) == pytest.approx(100.0)


def test_rival_is_rendered_inside_its_box_and_leaves_the_target_truth_alone():
    plain = SyntheticSequence(flat_world(), scenario(), FRAME, fps=10.0)
    sc = with_rival(scenario(), 40.0, pass_s=3.0, gap_px=100.0, approach_s=2.0)
    seq = SyntheticSequence(flat_world(), sc, FRAME, fps=10.0)
    k = 30  # alongside: gap 0 at t = 3 s
    a, b = plain.car_state(k), seq.car_state(k)
    assert {key: a[key] for key in a if key != "tyres_frame"} == {
        key: b[key] for key in b if key != "tyres_frame"
    }
    (r,) = seq.rival_states(k)
    assert r["gap_px"] == pytest.approx(0.0, abs=1e-9)
    gap_frame = r["frame"] - [b["frame_x"], b["frame_y"]]
    np.testing.assert_allclose(gap_frame, [0.0, 40.0], atol=1e-6)  # 1:1 zoom, heading 0
    mask = red(seq.render(k).image)
    assert inside(mask, r["bbox"]) > 100 and inside(mask, box(b)) > 100
    arrays, _, _ = seq.ground_truth()
    assert arrays["rival_bbox_frame"].shape == (seq.n_frames, 1, 4)
    np.testing.assert_allclose(arrays["rival_bbox_frame"][k, 0], r["bbox"])
    assert arrays["rival_lateral_px"].tolist() == [40.0]


def test_rival_needs_a_target():
    sc = scenario(rivals=[{"gap_px": [[0, 0]]}])
    del sc["car"], sc["follow"]
    with pytest.raises(ValueError, match="needs a car"):
        SyntheticSequence(flat_world(), sc, FRAME, fps=10.0)


# ---------------------------------------------------------------- occluders


def test_bridge_hides_the_car_exactly_while_its_ground_point_is_under_it():
    occ = {"kind": "bridge", "time_s": [2.0, 4.0], "half_width_px": 60}
    seq = SyntheticSequence(flat_world(), scenario(occluders=[occ]), FRAME, fps=10.0)
    (o,) = seq.occluders.items
    assert o.arc_px == pytest.approx((500.0, 700.0))  # 300 px + 100 px/s * t
    hidden = np.array([seq.car_state(k)["occluded_fraction"] for k in range(seq.n_frames)])
    assert hidden[25:36].min() == pytest.approx(1.0, abs=1e-6)  # body fully under the deck
    assert hidden[:15].max() == 0 and hidden[46:].max() == 0
    # half the body length (23 px = 0.23 s) after entering, about half is hidden
    assert hidden[20] == pytest.approx(0.5, abs=0.1) and hidden[40] == pytest.approx(0.5, abs=0.1)
    for k, expect_red in ((10, True), (30, False), (50, True)):
        n_red = inside(red(seq.render(k).image), box(seq.car_state(k)))
        assert (n_red > 100) == expect_red


def test_shadow_darkens_the_car_but_keeps_it_visible():
    occ = {"kind": "shadow", "time_s": [2.0, 4.0], "strength": 0.5, "dapple": 0.0}
    seq = SyntheticSequence(flat_world(), scenario(occluders=[occ]), FRAME, fps=10.0)
    lit, shaded = seq.render(10).image, seq.render(30).image
    st_lit, st_shaded = seq.car_state(10), seq.car_state(30)
    assert st_shaded["shaded_fraction"] == pytest.approx(1.0) and st_lit["shaded_fraction"] == 0
    assert st_shaded["occluded_fraction"] == 0

    def body_red(img, st):
        x, y, w, h = (int(round(v)) for v in box(st))
        patch = img[y : y + h, x : x + w].astype(float)
        m = (patch[..., 2] > patch[..., 1] + 40) & (patch[..., 2] > patch[..., 0] + 40)
        return patch[..., 2][m].mean(), m.sum()

    (r_lit, n_lit), (r_dark, n_dark) = body_red(lit, st_lit), body_red(shaded, st_shaded)
    assert r_dark == pytest.approx(0.5 * r_lit, rel=0.1) and n_dark > 0.8 * n_lit


def test_occluders_are_part_of_the_plane_so_true_homographies_still_align():
    occ = [{"kind": "bridge", "arc_px": [380, 480], "half_width_px": 80}]
    sc = scenario(occluders=occ, segments=[{"duration_s": 6.0, "rot_deg_s": 3.0}])
    seq = SyntheticSequence(flat_world(), sc, FRAME, fps=10.0)
    f0, f20 = seq.render(0).image, seq.render(20).image
    H = seq.H_ref_from(20)
    warped = cv2.warpPerspective(f20, H, FRAME)
    m = cv2.warpPerspective(np.full(FRAME[::-1], 255, np.uint8), H, FRAME) > 0
    for k in (0, 20):  # leave out both car positions
        x, y, w, h = (int(v) for v in box(seq.car_state(k)))
        if k == 20:
            corners = np.array([[x, y], [x + w, y + h]], np.float64).reshape(-1, 1, 2)
            (x, y), (x1, y1) = cv2.perspectiveTransform(corners, H).reshape(-1, 2).astype(int)
            w, h = x1 - x, y1 - y
        m[max(0, y - 25) : y + h + 25, max(0, x - 25) : x + w + 25] = False
    m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    deck = seq.world[290:310, 520:540].astype(float)  # the bridge (x 480-580) is in the world
    assert np.abs(deck - flat_world()[290:310, 520:540]).mean() > 5
    assert np.abs(warped.astype(float) - f0)[m].mean() < 1.5


def test_occluder_validation():
    with pytest.raises(ValueError, match="kind"):
        SyntheticSequence(
            flat_world(), scenario(occluders=[{"kind": "fog", "arc_px": [1, 2]}]), FRAME, 10.0
        )
    stopped = scenario(occluders=[{"time_s": [2, 3]}])
    stopped["car"]["speed_profile"] = [[0, 0], [6, 0]]
    with pytest.raises(ValueError, match="positive extent"):
        SyntheticSequence(flat_world(), stopped, FRAME, 10.0)


# ---------------------------------------------------------------- difficulty knobs


def test_knobs_return_copies_and_none_is_nominal():
    base = scenario(noise_sigma=2.0, jitter={"pos_px": 1.0, "rot_deg": 0.02, "zoom": 0.001})
    snapshot = repr(base)
    for factor, level in (
        ("noise_sigma", 9.0),
        ("blur_px", 12.0),
        ("zoom_rate", 0.1),
        ("jitter_scale", 4.0),
        ("rotation_deg_s", 5.0),
    ):
        out = apply_factor(base, factor, level, fps=10.0)
        assert out != base and apply_factor(base, factor, None, fps=10.0) == base
    assert apply_factor(base, "occlusion_s", 1.0, fps=10.0, occlusion_start_s=2.0)["occluders"]
    assert apply_factor(base, "rival_offset_m", 3.0, fps=10.0, rival_pass_s=3.0)["rivals"]
    assert repr(base) == snapshot  # never modified in place
    with pytest.raises(ValueError, match="unknown"):
        apply_factor(base, "fog", 1.0, fps=10.0)
    with pytest.raises(ValueError, match="occlusion_start_s"):
        apply_factor(base, "occlusion_s", 1.0, fps=10.0)


def test_blur_knob_sets_the_blur_length_at_peak_image_speed():
    sc = scenario(start={"zoom": 1.5})  # follow shot: background moves at 100 * 1.5 px/s
    out = with_blur(sc, 12.0, fps=10.0)
    assert out["exposure"] == pytest.approx(12.0 * 10.0 / 150.0)
    assert blur_length_px(out, 10.0) == pytest.approx(12.0)
    assert 12.0 / (out["blur_samples"] - 1) <= 2.0
    assert blur_length_px(with_blur(sc, 0.0, fps=10.0), 10.0) == 0.0


def test_zoom_oscillation_stays_between_the_base_zoom_and_its_peak():
    sc = scenario(rate_smoothing_s=0.0)
    sc["segments"] = [{"duration_s": 4.0, "rot_deg_s": 1.0}, {"duration_s": 2.0}]
    out = with_zoom_oscillation(sc, 0.2, half_period_s=1.5)
    assert sum(s["duration_s"] for s in out["segments"]) == pytest.approx(6.0)
    assert [s["zoom_per_s"] for s in out["segments"]] == [0.2, -0.2, 0.2, 0.2, -0.2]
    assert [s.get("rot_deg_s", 0) for s in out["segments"]] == [1, 1, 1, 0, 0]
    path = CameraPath(out | {"follow": None}, FRAME, 10.0)
    log_zoom = np.array([path.pose(t)[2] for t in np.linspace(0, 6, 61)])
    assert log_zoom.min() == pytest.approx(0.0, abs=1e-9)
    assert log_zoom.max() == pytest.approx(0.3, abs=1e-9)  # 0.2 / s for 1.5 s
    assert math.exp(path.pose(3.0)[2]) == pytest.approx(1.0)


def test_jitter_scale_scales_the_rendered_jitter():
    sc = scenario(jitter={"pos_px": 1.0, "rot_deg": 0.02, "smooth_frames": 2}, seed=3)
    a = CameraPath(sc | {"follow": None}, FRAME, 10.0)._jitter
    b = CameraPath(with_jitter_scale(sc, 7.0) | {"follow": None}, FRAME, 10.0)._jitter
    np.testing.assert_allclose(b, 7.0 * a)


def test_resolve_scenario_expands_base_and_difficulty():
    scenarios = {
        "base": scenario(noise_sigma=2.0),
        "hard": {"base": "base", "seed": 9, "difficulty": {"noise_sigma": 10, "zoom_rate": 0.1}},
        "hidden": {"base": "hard", "difficulty": {"occlusion_s": 1.0, "occlusion_start_s": 2}},
    }
    hard = resolve_scenario(scenarios, "hard", fps=10.0)
    assert hard["seed"] == 9 and hard["noise_sigma"] == 10 and len(hard["segments"]) > 1
    assert "base" not in hard and "difficulty" not in hard
    hidden = resolve_scenario(scenarios, "hidden", fps=10.0)
    assert hidden["occluders"] == [{"kind": "bridge", "time_s": [2, 3.0], "half_width_px": 90.0}]
    assert resolve_scenario(scenarios, "base", fps=10.0) == scenarios["base"]
