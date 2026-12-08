"""C1/C2/C3 composition against exact ground truth on a synthetic camera path."""

import math

import cv2
import numpy as np
import pytest

from aerialrace.config import load_config
from aerialrace.evaluation.registration import median_transfer_error
from aerialrace.registration.chains import CONDITIONS, ChainedRegistrar
from aerialrace.registration.direct import DirectRegistrar
from aerialrace.registration.homography import corner_error

W, H_IMG = 640, 480


def canvas(seed=0, size=(1100, 1400)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur((rng.random(size) * 255).astype(np.uint8), (0, 0), 2.0)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def camera(t: float) -> np.ndarray:
    """Canvas -> frame t homography: pan, slow rotation and zoom, slight tilt."""
    s, a = 1.0 + 0.002 * t, math.radians(0.15 * t)
    cx, cy = 650 + 4.0 * t, 520 + 1.5 * t  # canvas point at the frame centre
    T_c = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    R = np.array(
        [
            [s * math.cos(a), -s * math.sin(a), 0],
            [s * math.sin(a), s * math.cos(a), 0],
            [1e-6 * t, 0, 1.0],
        ]
    )
    T_f = np.array([[1, 0, W / 2], [0, 1, H_IMG / 2], [0, 0, 1.0]])
    return T_f @ R @ T_c


@pytest.fixture(scope="module")
def sequence():
    src = canvas()
    rng = np.random.default_rng(1)
    frames = []
    for t in range(40):
        f = cv2.warpPerspective(src, camera(t), (W, H_IMG), flags=cv2.INTER_LINEAR)
        noise = rng.normal(0, 2.0, f.shape)
        frames.append(np.clip(f + noise, 0, 255).astype(np.uint8))
    return frames


def cfg(**overrides) -> dict:
    return (
        load_config()["registration"] | {"work_scale": 1.0, "keyframe_interval_s": 1.0} | overrides
    )


def test_direct_registration_recovers_large_motion():
    src = canvas(2)
    target = cv2.warpPerspective(src, camera(0), (W, H_IMG))
    frame = cv2.warpPerspective(src, camera(50), (W, H_IMG))  # 200 px pan, 7.5 deg, 10 % zoom
    H_true = camera(0) @ np.linalg.inv(camera(50))  # H_{target<-frame}
    a = math.radians(1.0)
    nudge = np.array(
        [[math.cos(a), -math.sin(a), 6.0], [math.sin(a), math.cos(a), -4.0], [0, 0, 1]]
    )
    H_pred = nudge @ H_true  # prediction off by ~6 px and 1 deg

    gray = [cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (target, frame)]
    res = DirectRegistrar(cfg()).register(gray[0], gray[1], H_pred)
    assert res.fit_ok and res.inlier_ratio > 0.9
    assert corner_error(res.H, H_true, (W, H_IMG)) < 0.5


def test_fit_use_and_frame_validity_have_their_own_bounds(sequence):
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (sequence[0], sequence[3])]
    H_pred = camera(0) @ np.linalg.inv(camera(3))
    strict = cfg()["direct"] | {"min_inlier_ratio": 1.01}  # no fit can pass
    res = DirectRegistrar(cfg(direct=strict, direct_valid=None)).register(*gray, H_pred)
    assert not res.valid and res.invalid_flags == res.flags  # no direct_valid: the same bounds
    loose = {"min_inlier_ratio": 0.1}  # merged over direct; the other bounds are inherited
    res = DirectRegistrar(cfg(direct=strict, direct_valid=loose)).register(*gray, H_pred)
    assert res.flags == ["low_inlier_ratio"] and res.frame_valid
    # the chain does not use a rejected fit, whatever the frame's validity
    chain = ChainedRegistrar(cfg(direct=strict, direct_valid=loose), fps=10.0)
    chain.start(sequence[0])
    step = chain.step(sequence[1])
    assert not step.to_key.valid and step.to_key.frame_valid
    assert np.allclose(chain.H_kt, step.pair.H / step.pair.H[2, 2])  # the prediction


def test_conditions_match_ground_truth(sequence):
    chain = ChainedRegistrar(cfg(), fps=10.0)  # keyframe every 10 frames
    worst = dict.fromkeys(CONDITIONS, 0.0)
    for t, frame in enumerate(sequence):
        step = chain.start(frame) if t == 0 else chain.step(frame)
        assert step.anchored
        assert step.is_keyframe == (t % 10 == 0)
        H_true = camera(0) @ np.linalg.inv(camera(t))  # H_{0<-t}
        for c in CONDITIONS:
            worst[c] = max(worst[c], corner_error(step.H[c], H_true, (W, H_IMG)))
    assert worst["C1"] < 2.0
    assert worst["C2"] < 1.0
    assert worst["C3"] < 1.0


def test_unanchored_keyframe_disables_c3(sequence):
    # an impossible overlap requirement makes every anchor fail its quality check
    chain = ChainedRegistrar(cfg(direct=cfg()["direct"] | {"min_overlap": 1.01}), fps=10.0)
    chain.start(sequence[0])
    steps = [chain.step(f) for f in sequence[1:15]]
    assert all(s.anchored for s in steps[:9])  # frames 1-9: still on keyframe 0 = reference
    key = steps[9]  # frame 10 becomes a keyframe whose anchor fails
    assert key.is_keyframe and not key.anchored and key.H["C3"] is None
    assert key.H["C2"] is not None


def test_transfer_error_is_zero_for_true_homography():
    H_true = camera(0) @ np.linalg.inv(camera(12))
    rng = np.random.default_rng(3)
    src = rng.uniform(0, 600, (50, 2))
    dst = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H_true).reshape(-1, 2)
    assert median_transfer_error(H_true, src, dst) < 1e-9
    assert median_transfer_error(np.eye(3), src, dst) > 10
