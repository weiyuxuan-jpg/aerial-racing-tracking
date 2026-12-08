"""Stage A building blocks on synthetic images with a known homography."""

import math

import cv2
import numpy as np
import pytest

from aerialrace.config import load_config
from aerialrace.registration.features import detect_corners
from aerialrace.registration.frame2frame import FrameToFrameRegistrar
from aerialrace.registration.homography import (
    corner_error,
    describe,
    fit_homography,
    ransac_trials,
    rescale,
)
from aerialrace.registration.matching import SiftReferenceRegistrar


def textured(h=480, w=640, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur((rng.random((h, w)) * 255).astype(np.uint8), (0, 0), 2.0)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def similarity(scale, angle_deg, tx, ty) -> np.ndarray:
    a = math.radians(angle_deg)
    return np.array(
        [
            [scale * math.cos(a), -scale * math.sin(a), tx],
            [scale * math.sin(a), scale * math.cos(a), ty],
            [0, 0, 1],
        ]
    )


def test_ransac_trials_matches_proposal():
    assert ransac_trials(0.5, 0.99, 4) == 72  # proposal 5.3: S ~ 72


def test_rescale_roundtrip():
    H = similarity(1.01, 0.5, 4.0, -2.0)
    H_full = rescale(H, 0.5)
    pts = np.array([[10.0, 20.0], [300.0, 100.0]])
    small = cv2.perspectiveTransform((pts * 0.5).reshape(-1, 1, 2), H).reshape(-1, 2)
    full = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H_full).reshape(-1, 2)
    np.testing.assert_allclose(full, small / 0.5, atol=1e-9)


def test_describe_similarity():
    m = describe(similarity(1.02, 1.5, 3.0, 4.0), (640, 480))
    assert m["scale"] == pytest.approx(1.02, abs=1e-9)
    assert m["rotation_deg"] == pytest.approx(1.5, abs=1e-9)


def test_fit_rejects_outliers():
    rng = np.random.default_rng(1)
    src = rng.uniform(0, 600, (200, 2))
    H_true = similarity(1.0, 1.0, 5.0, -3.0)
    dst = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H_true).reshape(-1, 2)
    dst[:40] += rng.uniform(15, 40, (40, 2))  # 20% gross outliers ("moving cars")
    fit = fit_homography(src.astype(np.float32), dst.astype(np.float32), 1.0)
    assert fit.inlier_ratio == pytest.approx(0.8, abs=0.01)
    assert corner_error(fit.H, H_true, (640, 480)) < 1e-3


def test_bucketing_spreads_corners():
    gray = cv2.cvtColor(textured(), cv2.COLOR_BGR2GRAY)
    pts = detect_corners(gray, (4, 3), per_cell=20, quality_level=0.01, min_distance=5)
    cx = np.minimum((pts[:, 0] // 160).astype(int), 3)
    cy = np.minimum((pts[:, 1] // 160).astype(int), 2)
    counts = np.zeros((3, 4), int)
    np.add.at(counts, (cy, cx), 1)
    assert (counts == 20).all()


@pytest.mark.parametrize("redetect", ["every_frame", "when_low"])
def test_registrar_recovers_known_motion(redetect):
    reg = load_config()["registration"] | {"redetect": redetect}
    f0 = textured(960, 1280)
    H_t_prev = similarity(1.005, 0.3, 6.0, -4.0)  # maps frame t-1 into frame t
    f1 = cv2.warpPerspective(f0, H_t_prev, (1280, 960))

    r = FrameToFrameRegistrar(reg)
    r.start(f0)
    res = r.step(f1)
    assert res.valid, res.flags
    # registrar returns H_{t-1<-t}, the inverse of the applied warp
    assert corner_error(res.H, np.linalg.inv(H_t_prev), (1280, 960)) < 0.5


def test_c1_frame_validity_has_its_own_bounds():
    reg = load_config()["registration"]
    f0 = textured(960, 1280)
    f1 = cv2.warpPerspective(f0, similarity(1.005, 0.3, 6.0, -4.0), (1280, 960))
    strict = reg["quality"] | {"min_inlier_ratio": 1.01}  # no fit can pass

    def step(**overrides):
        r = FrameToFrameRegistrar(reg | {"quality": strict} | overrides)
        r.start(f0)
        return r.step(f1)

    same = step(quality_valid=None)
    assert not same.valid and same.invalid_flags == same.flags  # no quality_valid: same bounds
    loose = step(quality_valid={"min_inlier_ratio": 0.1})  # merged over quality
    assert loose.flags == ["low_inlier_ratio"] and loose.frame_valid
    inherited = step(quality_valid={"min_inlier_ratio": 0.1, "max_rms_px": 0.0})
    assert inherited.invalid_flags == ["high_residual"]
    np.testing.assert_array_equal(same.H, loose.H)  # the fit is the same: only validity differs


def test_sift_reference_ignores_masked_overlays():
    rng = np.random.default_rng(3)
    img = cv2.GaussianBlur((rng.random((240, 320)) * 255).astype(np.uint8), (0, 0), 1.5)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    mask = np.full((240, 320), 255, np.uint8)
    mask[:, :160] = 0  # e.g. a logo or a watermark on the left half
    sift = SiftReferenceRegistrar(img, 1.0, mask=mask)
    assert len(sift.kp_ref) > 10 and min(k.pt[0] for k in sift.kp_ref) >= 150
    src, _ = sift.matches(img)
    assert len(src) and src[:, 0].min() >= 150
    full = SiftReferenceRegistrar(img, 1.0)  # no mask: unchanged behaviour
    assert min(k.pt[0] for k in full.kp_ref) < 150
