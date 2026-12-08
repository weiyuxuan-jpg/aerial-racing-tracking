"""Stage C building blocks: Kalman filter + RTS smoother, tracker helpers, ground-point mapping."""

import cv2
import numpy as np
import pytest

from aerialrace.reference.ground_point import (
    box_bottom_centre,
    box_centre,
    to_reference,
    velocity_to,
)
from aerialrace.tracking.kalman import (
    GATED,
    INIT,
    NONE,
    PREDICTED,
    KalmanParams,
    cv_model,
    innovation_nis,
    kalman_filter,
    rts_smooth,
)
from aerialrace.tracking.tracker import CarTracker, car_mask, iou

FPS = 24.0


def noisy_line(n=240, v=(120.0, -40.0), sigma=2.0, seed=0):
    t = np.arange(n) / FPS
    truth = np.stack([100 + v[0] * t, 300 + v[1] * t], axis=1)
    z = truth + np.random.default_rng(seed).normal(0, sigma, truth.shape)
    return t, truth, z


def test_cv_model_matches_proposal_matrices():
    A, Q = cv_model(0.04, 10.0)
    np.testing.assert_allclose(A[:2, 2:], 0.04 * np.eye(2))
    np.testing.assert_allclose(Q, Q.T)
    assert np.all(np.linalg.eigvalsh(Q) >= -1e-15)


def test_filter_recovers_velocity_and_smoother_beats_filter():
    t, truth, z = noisy_line()
    p = KalmanParams(q=50.0, r=4.0)
    f = kalman_filter(t, z, p)
    xs = rts_smooth(f, p.q)
    np.testing.assert_allclose(f.x[120:, 2:].mean(axis=0), [120.0, -40.0], atol=2.0)
    err = {
        k: np.sqrt(np.mean(np.sum((x[60:, :2] - truth[60:]) ** 2, axis=1)))
        for k, x in (("raw", z), ("filtered", f.x), ("smoothed", xs))
    }
    assert err["smoothed"] < err["filtered"] < err["raw"]
    # one segment; a 99 % gate rejects ~1 % of good measurements by chance
    assert (f.segment == 0).all() and f.valid.mean() > 0.97


def test_outlier_is_gated():
    t, truth, z = noisy_line()
    z[150] += [80.0, 0.0]
    f = kalman_filter(t, z, KalmanParams(q=50.0, r=4.0))
    assert f.status[150] == GATED
    assert np.linalg.norm(f.x[150, :2] - truth[150]) < 6.0


def test_innovation_nis_is_chi_square_and_drives_the_gate():
    t, truth, z = noisy_line(n=2400)
    z[1500] += [80.0, 0.0]
    p = KalmanParams(q=50.0, r=4.0)
    f = kalman_filter(t, z, p)
    nis = innovation_nis(f, z, p.r)
    assert np.isnan(nis[0])  # first frame: no prediction yet
    assert np.nanmedian(nis[100:]) == pytest.approx(2 * np.log(2), rel=0.15)  # chi2(2) median
    assert nis[1500] > 100
    np.testing.assert_array_equal(f.status[1:] == GATED, nis[1:] > p.gate_chi2)


def test_persistent_jump_restarts_the_filter():
    t, truth, z = noisy_line()
    z[150:] += [100.0, 0.0]  # e.g. the tracker jumped to another car
    f = kalman_filter(t, z, KalmanParams(q=50.0, r=4.0, max_consecutive_rejects=3))
    # frames 150-151 were rejected, then dropped as the old segment's prediction-only tail
    assert list(f.status[150:152]) == [NONE, NONE]
    assert f.segment[149] == 0 and f.segment[152] == 1
    assert np.linalg.norm(f.x[160, :2] - z[160]) < 10.0


def test_short_gap_is_predicted_long_gap_splits():
    t, truth, z = noisy_line()
    z[50:58] = np.nan  # 0.33 s: bridged
    z[120:160] = np.nan  # 1.7 s > max_gap: split
    f = kalman_filter(t, z, KalmanParams(q=50.0, r=4.0, max_gap_s=1.0))
    assert (f.status[50:58] == PREDICTED).all()
    assert np.linalg.norm(f.x[57, :2] - truth[57]) < 5.0
    assert (f.status[120:160] == NONE).all() and np.isnan(f.x[120:160]).all()
    assert set(np.unique(f.segment)) == {-1, 0, 1}
    xs = rts_smooth(f, 50.0)
    assert np.isnan(xs[130]).all() and np.isfinite(xs[170]).all()


def test_registration_break_splits_instead_of_bridging():
    t, truth, z = noisy_line()
    z_kept = z.copy()
    z[100] = np.nan  # registration invalid on frame 100: no measurement there
    breaks = np.zeros(len(t), bool)
    breaks[100] = True
    p = KalmanParams(q=50.0, r=4.0)
    bridged = kalman_filter(t, z, p)  # without breaks: predicted across, as before
    assert bridged.status[100] == PREDICTED and (bridged.segment == 0).all()
    f = kalman_filter(t, z, p, breaks=breaks)
    np.testing.assert_array_equal(f.x[:90], bridged.x[:90])  # nothing changes before the break
    assert f.segment[90] == 0 and f.status[100] == NONE and f.segment[100] == -1
    assert f.segment[101] == 1 and f.status[101] == INIT
    # the new segment starts from the last velocity (a prior, init_speed_std wide), not from rest
    np.testing.assert_array_equal(f.x[101, 2:], f.x[99, 2:])
    assert np.linalg.norm(f.x[101, 2:] - [120.0, -40.0]) < 20.0
    xs = rts_smooth(f, p.q)  # each segment is smoothed on its own
    assert np.isnan(xs[100]).all() and np.isfinite(xs[[99, 101]]).all()
    # a break on a frame that keeps its measurement starts the new segment right there
    g = kalman_filter(t, z_kept, p, breaks=breaks)
    assert g.status[100] == INIT and g.segment[100] == 1


def test_a_cut_carries_nothing_over_not_even_the_velocity():
    t, _, z = noisy_line()
    p = KalmanParams(q=50.0, r=4.0)
    cuts = np.zeros(len(t), bool)
    cuts[100:103] = True  # frames 100-102: outside the shots (task A-2)
    z[100:103] = np.nan
    f = kalman_filter(t, z, p, cuts=cuts)
    assert (f.segment[100:103] == -1).all() and f.segment[103] == 1 and f.status[103] == INIT
    np.testing.assert_array_equal(f.x[103, 2:], [0.0, 0.0])  # a break would keep ~(120, -40)
    np.testing.assert_array_equal(f.x[:90], kalman_filter(t, z, p).x[:90])
    cuts[:] = False
    np.testing.assert_array_equal(kalman_filter(t, z, p, cuts=cuts).x, kalman_filter(t, z, p).x)


def test_ground_point_mapping_and_velocity():
    box = (10.0, 20.0, 40.0, 20.0)
    np.testing.assert_allclose(box_centre(box), [30, 30])
    np.testing.assert_allclose(box_bottom_centre(box), [30, 40])
    S = np.diag([0.5, 0.5, 1.0])  # e.g. reference -> world for a zoom-2 reference
    np.testing.assert_allclose(to_reference(S, np.array([30.0, 30.0])), [15, 15])
    assert np.isnan(to_reference(None, np.array([1.0, 2.0]))).all()
    v = velocity_to(S, np.array([[30.0, 30.0], [5.0, 5.0]]), np.array([[100.0, 0.0], [0.0, 0.0]]))
    np.testing.assert_allclose(v, [[50.0, 0.0], [0.0, 0.0]], atol=1e-6)


def test_iou_and_car_mask():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)
    m = car_mask((100, 200), (50, 40, 20, 10), dilation_px=5)
    assert m[45, 60] == 0 and m[34, 60] == 255 and m[45, 76] == 255


def test_csrt_follows_a_moving_patch():
    rng = np.random.default_rng(0)
    bg = cv2.GaussianBlur((rng.random((240, 320)) * 255).astype(np.uint8), (0, 0), 3)
    patch = np.zeros((20, 30), np.uint8)
    cv2.rectangle(patch, (2, 2), (27, 17), 230, -1)
    cv2.circle(patch, (15, 10), 4, 20, -1)
    tracker = CarTracker()
    for k in range(25):
        img = bg.copy()
        x, y = 60 + 4 * k, 100 + k
        img[y : y + 20, x : x + 30] = patch
        frame = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if k == 0:
            tracker.init(frame, (x, y, 30, 20))
            continue
        ok, box = tracker.update(frame)
    assert ok and iou(box, (x, y, 30, 20)) > 0.6 and tracker.reinits == 0
