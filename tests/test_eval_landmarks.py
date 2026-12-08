"""RQ1 against landmarks (task A-3) and the reference frame R (task B-3)."""

import numpy as np
import pytest

from aerialrace.evaluation.landmarks import (
    drift_rate,
    fit_G,
    point_errors,
    reference_positions,
    score_keyframe,
)
from aerialrace.reference.frame import ReferenceFrame
from aerialrace.registration.homography import apply

RNG = np.random.default_rng(0)
ON_R = {i: tuple(p) for i, p in enumerate(RNG.uniform(100, 900, (12, 2)))}


def _H(dx, dy, rot_deg=0.0, s=1.0):
    a = np.deg2rad(rot_deg)
    return np.array([[s * np.cos(a), -s * np.sin(a), dx], [s * np.sin(a), s * np.cos(a), dy],
                     [0, 0, 1.0]])  # fmt: skip


def _keyframe(G_R_t, ids):
    """Landmark positions on a keyframe whose true map into R is G_R_t."""
    Ginv = np.linalg.inv(G_R_t)
    return {i: tuple(apply(Ginv, np.array([ON_R[i]]))[0]) for i in ids}


def _split(ids):
    ids = sorted(ids)
    return {i: "eval" if k % 3 == 0 else "est" for k, i in enumerate(ids)}  # every 3rd: eval


def test_g_is_fitted_on_estimation_points_and_scores_on_evaluation_points():
    G = _H(40, -25, 3.0, 1.05)
    pts = _keyframe(G, ON_R)
    split = _split(ON_R)
    ref = reference_positions(ON_R, {48: pts}, {48: split})
    exact = {"C0": np.eye(3), "C1": G, "C2": _H(2, 0) @ G, "C3": None}
    sc = score_keyframe(48, 2.0, pts, split, ref, exact, np.eye(3))
    assert sc.n_est == 8 and sc.n_eval == 4 and sc.linked == 0
    assert sc.floor_px == pytest.approx(0.0, abs=1e-3)
    assert sc.errors_px["C1"] == pytest.approx(0.0, abs=1e-3)  # the true map: no error
    assert sc.errors_px["C2"] == pytest.approx(2.0, abs=1e-3)  # 2 px off everywhere
    assert sc.errors_px["C0"] > 20  # no compensation
    assert np.isnan(sc.errors_px["C3"])  # unanchored: not scored, not zero
    # a wrong point among the evaluation landmarks raises the floor, not the fit
    bad = dict(pts)
    k = next(i for i, s in split.items() if s == "eval")
    bad[k] = (bad[k][0] + 9, bad[k][1])
    sc2 = score_keyframe(48, 2.0, bad, split, ref, exact, np.eye(3))
    assert sc2.floor_px > 0 or sc2.max_errors_px["C1"] == pytest.approx(9.0, abs=1e-3)
    assert score_keyframe(48, 2.0, pts, {i: "est" for i in pts}, ref, exact, np.eye(3)) is None


def test_landmarks_unseen_on_R_are_carried_through_a_directly_linked_keyframe():
    G1, G2 = _H(30, 10), _H(80, 40, 2.0)
    seen = list(range(10))
    on_R = {i: ON_R[i] for i in seen}  # ids 10, 11 are not visible on R
    k1 = _keyframe(G1, ON_R)  # keyframe 48 sees everything
    k2 = _keyframe(G2, [*range(3, 12)])  # keyframe 96 sees only 3..11 (two of them unseen on R)
    split1, split2 = _split(k1), _split(k2)
    ref = reference_positions(on_R, {48: k1, 96: k2}, {48: split1, 96: split2})
    for i in (10, 11):
        assert ref.via[i] == 48
        np.testing.assert_allclose(ref.xy[i], ON_R[i], atol=1e-4)
    sc = score_keyframe(96, 4.0, k2, split2, ref, {"C2": G2}, np.eye(3))
    assert sc.errors_px["C2"] == pytest.approx(0.0, abs=1e-3)
    assert sc.linked == sum(1 for i, s in split2.items() if s == "eval" and i >= 10)


def test_fit_needs_five_points_and_drift_rate_is_a_slope():
    src = np.array(list(ON_R.values())[:4])
    assert fit_G(src, src) is None
    G = fit_G(np.array(list(ON_R.values())), np.array(list(ON_R.values())))
    np.testing.assert_allclose(G, np.eye(3), atol=1e-6)
    assert np.isnan(point_errors(None, src, src)).all()
    assert drift_rate([0, 2, 4, 6], [1, 2, 3, 4]) == pytest.approx(0.5)
    assert np.isnan(drift_rate([0], [1]))


def test_reference_frame_is_identity_when_registration_starts_on_R():
    rf = ReferenceFrame.for_shot("shot01", 0, 0)
    np.testing.assert_array_equal(rf.H_R_r, np.eye(3))
    H = _H(12, -7, 1.0)
    on_r = _keyframe(H, ON_R)  # registration starts on another frame: H_R<-r fitted
    rf = ReferenceFrame.for_shot("x", 0, 24, on_r, ON_R)
    np.testing.assert_allclose(rf.H_R_r, H, atol=1e-4)
    assert rf.fit_points == 12 and rf.as_dict()["fit_rms_px"] == pytest.approx(0.0, abs=1e-3)
    with pytest.raises(ValueError, match="needs >= 5 landmarks"):
        ReferenceFrame.for_shot("x", 0, 24, dict(list(on_r.items())[:3]), ON_R)
