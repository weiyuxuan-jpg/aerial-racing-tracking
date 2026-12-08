"""Synthetic generator: camera-path integration and exactness of the ground-truth homographies."""

import math

import cv2
import numpy as np
import pytest

from aerialrace.registration.homography import apply
from aerialrace.synthetic.camera import CameraPath
from aerialrace.synthetic.generator import SyntheticSequence

FRAME = (320, 240)


def background(seed=0, size=(600, 800)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur((rng.random(size) * 255).astype(np.uint8), (0, 0), 1.5)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


SCENARIO = {
    "start": {"centre": [300, 250]},
    "segments": [
        {"duration_s": 1.0, "pan_px_s": [40, 0], "rot_deg_s": 2.0, "zoom_per_s": 0.05},
        {"duration_s": 1.0, "pan_px_s": [0, 20], "tilt_per_s": [0.02, 0.0]},
    ],
}


def test_path_integrates_segment_rates():
    path = CameraPath(SCENARIO | {"rate_smoothing_s": 0}, FRAME, fps=10.0)
    assert path.n_frames == 20
    cx, cy, log_zoom, rot, tx, _ = path.pose(2.0)
    assert (cx, cy) == pytest.approx((340.0, 270.0))
    assert math.exp(log_zoom) == pytest.approx(math.exp(0.05))
    assert rot == pytest.approx(2.0)
    assert tx == pytest.approx(0.02)
    assert path.pose(0.5)[0] == pytest.approx(320.0)  # linear within a segment


def test_rate_smoothing_keeps_velocity_continuous():
    def speed_jump(sc):
        path = CameraPath(sc, FRAME, fps=10.0)
        v = [path.pose(t + 0.01)[0] - path.pose(t)[0] for t in (0.98, 1.0)]  # across the edge
        return abs(v[1] - v[0]) / 0.01

    assert speed_jump(SCENARIO | {"rate_smoothing_s": 0}) == pytest.approx(40.0, rel=0.05)
    assert speed_jump(SCENARIO) < 5.0
    assert CameraPath(SCENARIO, FRAME, 10.0).pose(0.0)[:2] == pytest.approx((300, 250))


def test_world_centre_maps_to_frame_centre():
    path = CameraPath(SCENARIO, FRAME, fps=10.0)
    for t in (0.0, 0.7, 1.6):
        cx, cy = path.pose(t)[:2]
        np.testing.assert_allclose(apply(path.homography(t), np.array([[cx, cy]])), [[160, 120]])


def test_jitter_is_seeded_zero_mean_and_scaled():
    sc = SCENARIO | {"jitter": {"pos_px": 1.5, "rot_deg": 0.1, "smooth_frames": 2}, "seed": 7}
    a = CameraPath(sc, FRAME, fps=10.0)._jitter
    b = CameraPath(sc, FRAME, fps=10.0)._jitter
    np.testing.assert_array_equal(a, b)
    assert a[:, 0].std() == pytest.approx(1.5, rel=1e-6)
    assert abs(a[:, 0].mean()) < 1e-9
    assert not a[:, 4:].any()  # no tilt jitter


def test_true_homography_aligns_frames():
    seq = SyntheticSequence(background(), SCENARIO, FRAME, fps=10.0)
    f0, f15 = seq.render(0), seq.render(15)
    H = seq.H_ref_from(15)  # H_{0<-15}
    warped = cv2.warpPerspective(f15.image, H, FRAME)
    cover = cv2.warpPerspective(np.full(FRAME[::-1], 255, np.uint8), H, FRAME)
    m = cv2.erode(cover, np.ones((5, 5), np.uint8)) > 0
    aligned = np.abs(warped.astype(float) - f0.image.astype(float))[m].mean()
    unaligned = np.abs(f15.image.astype(float) - f0.image.astype(float)).mean()
    assert aligned < 1.5 and unaligned > 10 * aligned


def test_noise_level_and_motion_blur():
    clean = SyntheticSequence(background(), SCENARIO, FRAME, fps=10.0).render(5).image
    noisy = SyntheticSequence(background(), SCENARIO | {"noise_sigma": 4.0}, FRAME, 10.0).render(5)
    assert (noisy.image.astype(float) - clean).std() == pytest.approx(4.0, rel=0.1)

    fast = SCENARIO | {"segments": [{"duration_s": 1.0, "pan_px_s": [150, 0]}]}
    sharp = SyntheticSequence(background(), fast, FRAME, 10.0).render(5).image
    blurred = SyntheticSequence(background(), fast | {"blur_samples": 7}, FRAME, 10.0).render(5)
    lap = [
        cv2.Laplacian(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        for i in (sharp, blurred.image)
    ]
    assert lap[1] < 0.7 * lap[0]


def test_footprint_leaving_background_is_flagged():
    away = {
        "start": {"centre": [300, 250]},
        "segments": [{"duration_s": 2.0, "pan_px_s": [300, 0]}],
    }
    seq = SyntheticSequence(background(), away, FRAME, fps=10.0)
    assert seq.render(0).inside
    assert not seq.render(19).inside
