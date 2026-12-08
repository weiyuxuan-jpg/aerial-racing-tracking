"""RQ2 on real footage against tyre-contact ground truth (task C-4, B-2's real half)."""

import numpy as np
import pytest

from aerialrace.evaluation.real_trajectory import (
    chord_speed_errors,
    heading_and_bend,
    keyframe_truth,
    mgt_errors,
    position_errors,
    proxy_offsets,
)
from aerialrace.landmarks import TYRES, split_landmarks
from aerialrace.registration.homography import apply

RNG = np.random.default_rng(1)
ON_R = {i: tuple(p) for i, p in enumerate(RNG.uniform(100, 900, (12, 2)))}


def _shift(dx, dy):
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]])


class FakeLandmarks:
    """Keyframes 0 (R), 48, 96 of a camera panning right by 30 px per keyframe; the car's tyre
    centroid moves 50 px to the right in R per keyframe."""

    reference = 0
    keyframes = [0, 48, 96]

    def __init__(self):
        self.G = {f: _shift(30 * k, 0) for k, f in enumerate(self.keyframes)}  # frame -> R
        self.tyres = {}
        for k, f in enumerate(self.keyframes):
            centre_R = np.array([400.0 + 50 * k, 300.0])
            c = apply(np.linalg.inv(self.G[f]), centre_R[None])[0]
            offs = {"fl": (10, -5), "fr": (10, 5), "rl": (-10, 5), "rr": (-10, -5)}
            self.tyres[f] = {t: [c[0] + offs[t][0], c[1] + offs[t][1], 0, "x"] for t in TYRES}

    def landmarks_on(self, f):
        if f == 0:
            return dict(ON_R)
        Ginv = np.linalg.inv(self.G[f])
        return {i: tuple(apply(Ginv, np.array([p]))[0]) for i, p in ON_R.items()}

    def split_on(self, f):
        return split_landmarks(self.landmarks_on(f), f, 0) if f else {}

    def t(self, f):
        return f / 24


def test_truth_errors_speeds_and_registration_at_the_ground_point():
    ls = FakeLandmarks()
    truth = keyframe_truth(ls, ls.keyframes)
    assert sorted(truth) == [0, 48, 96]
    np.testing.assert_allclose(truth[96].p_star, [500, 300], atol=1e-3)
    # a track in r = frame 0 px that is exactly right except 3 px too low on keyframe 48
    track = np.full((100, 2), np.nan)
    for k, f in enumerate(ls.keyframes):
        track[f] = [400 + 50 * k, 300 + (3 if f == 48 else 0)]
    e = position_errors(truth, track, np.eye(3))
    assert e[0] == pytest.approx(0, abs=1e-3) and e[48] == pytest.approx(3, abs=1e-3)
    sp = chord_speed_errors(truth, track, np.eye(3))
    assert [r["from"] for r in sp] == [0, 48]
    assert sp[0]["v_ref_px_s"] == pytest.approx(25.0, abs=1e-3)  # 50 px in 2 s
    # registration: C2 exact, C0 none (the camera pans: 30 px per keyframe), C3 unanchored on 96
    H = {f: ls.G[f] for f in ls.keyframes}
    H2 = np.full((100, 3, 3), np.nan)
    H3 = np.full((100, 3, 3), np.nan)
    for f in ls.keyframes:
        H2[f] = H[f]
    H3[0], H3[48] = H[0], H[48]
    m = mgt_errors(truth, {"C0": None, "C2": H2, "C3": H3}, np.eye(3))
    assert m["C2"][96] == pytest.approx(0, abs=1e-3) and m["C0"][96] == pytest.approx(60, abs=1e-3)
    assert np.isnan(m["C3"][96])


def test_proxies_against_the_tyre_centroid_with_heading_and_bend():
    ls = FakeLandmarks()
    truth = keyframe_truth(ls, ls.keyframes)
    boxes = np.full((100, 4), np.nan)
    for f, kt in truth.items():  # a box centred 4 px above the true ground point, 40 x 20
        gx, gy = kt.g_star
        boxes[f] = [gx - 20, gy - 4 - 10, 40, 20]
    rows = proxy_offsets(truth, boxes, size_px=np.sqrt(800))
    by = {(r["frame"], r["proxy"]): r for r in rows}
    assert by[(48, "box_center")]["offset_px"] == pytest.approx(4, abs=1e-3)
    assert by[(48, "bottom_center")]["offset_px"] == pytest.approx(6, abs=1e-3)
    hb = heading_and_bend(truth)
    assert hb[48]["heading_deg"] == pytest.approx(0, abs=1e-6) and hb[48]["bend"] is False
