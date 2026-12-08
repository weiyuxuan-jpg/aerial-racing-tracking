"""AI landmark drafts: patch matching, candidates, propagation, blind check (no real footage)."""

import argparse
import importlib.util
import sys

import cv2
import numpy as np
import pytest

from aerialrace import landmark_draft as D
from aerialrace import landmarks as L
from aerialrace.config import PROJECT_ROOT

W, H = 640, 360


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _world(size=(900, 1200), seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur((rng.random(size) * 255).astype(np.uint8), (0, 0), 2.5)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _cam(f: int) -> np.ndarray:
    """frame f <- world: the camera pans right and zooms in slowly."""
    s, tx, ty = 1.0 + 0.002 * f, -150 - 4.0 * f, -200 + 1.0 * f
    return np.array([[s, 0.01, tx], [-0.01, s, ty], [0, 0, 1.0]])


def _apply(Hm, p):
    q = Hm @ np.array([p[0], p[1], 1.0])
    return np.array([q[0] / q[2], q[1] / q[2]])


def test_match_point_is_subpixel_through_a_zoom_and_rotation():
    world = _world()
    src = cv2.warpPerspective(world, _cam(0), (W, H))
    H_t = np.array([[1.06, 0.03, -20.0], [-0.03, 1.06, 12.0], [0, 0, 1.0]])  # target <- src
    tgt = cv2.warpPerspective(src, H_t, (W, H), flags=cv2.INTER_CUBIC)
    rng = np.random.default_rng(1)
    errs = []
    for _ in range(20):
        p = rng.uniform([120, 100], [480, 260])
        noisy_prior = H_t.copy()
        noisy_prior[:2, 2] += rng.normal(0, 4, 2)  # the prior is a few px off
        m = D.match_point(src, tuple(p), noisy_prior, tgt)
        assert m.ok, m.why
        errs.append(np.hypot(*(np.array([m.x, m.y]) - _apply(H_t, p))))
    assert np.median(errs) < 0.2 and max(errs) < 0.6
    assert D.match_point(src, (5.0, 5.0), H_t, tgt).why == "out of view"


def test_repeating_stripes_are_ambiguous_and_never_proposed():
    stripes = np.zeros((H, W), np.uint8)
    for x in range(0, W, 24):  # kerb-like blocks every 24 px
        stripes[:, x : x + 12] = 220
    stripes = cv2.cvtColor(cv2.GaussianBlur(stripes, (0, 0), 1.0), cv2.COLOR_GRAY2BGR)
    assert D.self_similarity(D.gray(stripes), 300, 180, 16, 16) > 0.9
    assert D.self_similarity(D.gray(_world()), 300, 180, 16, 16) < 0.8
    shift = np.array([[1, 0, 3.0], [0, 1, 0], [0, 0, 1.0]])
    m = D.match_point(stripes, (300.0, 180.0), shift, cv2.warpAffine(stripes, shift[:2], (W, H)))
    assert not m.ok and "ambiguous" in m.why
    assert D.propose(stripes) == []


def test_candidates_stay_on_the_ground_off_cars_and_spread_out():
    img = cv2.warpPerspective(_world(), _cam(0), (W, H))
    ground = np.zeros((H, W), bool)
    ground[:, : W // 2] = True  # only the left half is ground
    car = (100.0, 150.0, 60.0, 30.0)
    c = D.propose(img, ground, boxes=[car])
    assert len(c) >= 4
    assert all(x < W // 2 for x, _, _ in c)
    assert not any(70 <= x <= 190 and 135 <= y <= 195 for x, y, _ in c)
    free = D.propose(img, grid=(4, 3))
    assert len({(int(x // (W / 4)), int(y // (H / 3))) for x, y, _ in free}) >= 8


def test_feature_homography_is_a_usable_prior():
    world = _world()
    a, b = (cv2.warpPerspective(world, _cam(f), (W, H)) for f in (0, 40))
    H_ba = D.feature_homography(a, b, scale=1.0)
    true = _cam(40) @ np.linalg.inv(_cam(0))
    p = np.array([320.0, 180.0])
    assert np.hypot(*(_apply(H_ba, p) - _apply(true, p))) < 2.0


def _shot(tmp_path):
    keyframes = [0, 10, 20, 30]
    ls = L.LandmarkSet.create(
        tmp_path / "shot", "shot", "v.mp4", (W, H), 5.0, 40, keyframes,
        {f: f / 5 for f in keyframes}, 2.0,
    )  # fmt: skip
    (ls.dir / "landmark_frames").mkdir(parents=True)
    world = _world()
    for f in keyframes:
        img = cv2.warpPerspective(world, _cam(f), (W, H), flags=cv2.INTER_CUBIC)
        cv2.imwrite(
            str(ls.dir / "landmark_frames" / f"{f:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 98]
        )
    ls.save()
    return ls


def _args(**kw):  # every option of draft_landmarks.py, at its default
    base = dict(n=12, min_per_frame=8, max_residual_px=5.0, region_root="none",
                region_video=None, car_boxes="none/{shot}.csv", redo=False,
                all_ground=False, per_cell=1, search=24, chain_step=0, static_px=3.0,
                ground_from=0.0, from_latest=False, paint=False)  # fmt: skip
    return argparse.Namespace(**(base | kw))


def test_propose_then_propagate_matches_the_true_positions(tmp_path):
    tool = _script("draft_landmarks")
    ls = _shot(tmp_path)
    frames = tool.Frames(ls.dir)
    rep = tool.propose(ls, frames, _args())
    assert rep["added"] >= 8 and ls.status(0) == L.IN_PROGRESS
    assert all(r["annotator"] == L.DRAFT for r in ls.registry.values())
    ls.points.setdefault(20, {})[1] = [*_apply(_cam(20) @ np.linalg.inv(_cam(0)),
                                                ls.landmarks_on(0)[1]), "Person"]  # fmt: skip
    ls.mark_edited(20, "Person")
    rep = tool.propagate(ls, frames, _args())
    for f in (10, 20, 30):
        true = _cam(f) @ np.linalg.inv(_cam(0))
        pts = ls.landmarks_on(f)
        assert len(pts) >= 8, rep
        ref = ls.landmarks_on(0)
        errs = [np.hypot(*(np.array(p) - _apply(true, ref[i]))) for i, p in pts.items() if i in ref]
        assert np.median(errs) < 0.5 and max(errs) < 1.5
    assert ls.annotator_of(20, 1) == "Person"  # a person's point is never overwritten
    assert ls.frame_state(20)["annotator"] == "Person"
    n_draft = ls.provenance()["ai_draft"]
    ls.approve(30, "Reviewer")
    before30 = dict(ls.landmarks_on(30))
    tool.propagate(ls, frames, _args(redo=True))
    assert ls.landmarks_on(30) == before30  # a reviewed keyframe is never touched
    assert ls.annotator_of(20, 1) == "Person" and ls.provenance()["ai_draft"] == n_draft
    back = L.LandmarkSet.load(ls.dir)
    assert back.annotator_of(10, 2) == L.DRAFT


def test_drop_drafts_keeps_people_and_reference():
    ls = L.LandmarkSet.create("x", "s", "v", (W, H), 5.0, 30, [0, 10], {0: 0.0, 10: 2.0}, 2.0)
    ls.registry = {
        1: {"description": "", "x_R": 5.0, "y_R": 5.0, "annotator": L.DRAFT},
        2: {"description": "", "x_R": None, "y_R": None, "annotator": L.DRAFT},
    }
    ls.points[10] = {1: [6.0, 6.0, L.DRAFT], 2: [7.0, 7.0, L.DRAFT]}
    assert ls.provenance() == {"ai_draft": 3, "person": 0}
    ls.points[10][1][2] = "Person"
    assert ls.drop_drafts() == 1
    assert ls.landmarks_on(10) == {1: (6.0, 6.0)} and 2 not in ls.registry
    assert ls.landmarks_on(0) == {1: (5.0, 5.0)}


def test_blind_sample_and_check(tmp_path):
    ls = L.LandmarkSet.create(tmp_path / "s", "s", "v", (W, H), 5.0, 40, [0, 10, 20],
                              {0: 0.0, 10: 2.0, 20: 4.0}, 2.0)  # fmt: skip
    for i in range(1, 21):
        ls.registry[i] = {"description": f"p{i}", "x_R": 10.0 + i, "y_R": 20.0, "annotator": "P"}
        ls.points.setdefault(10, {})[i] = [12.0 + i, 21.0, L.DRAFT]
        ls.points.setdefault(20, {})[i] = [14.0 + i, 22.0, L.DRAFT if i <= 5 else "P"]
    sample = L.blind_sample(ls, 0.1, seed=3)
    assert sample == L.blind_sample(ls, 0.1, seed=3)
    assert [f for f, _ in sample].count(10) == 2 and [f for f, _ in sample].count(20) == 1
    assert all(ls.annotator_of(f, i) == L.DRAFT for f, i in sample)
    tool = _script("annotate_landmarks")
    bc = tool.BlindCheck(ls, "Checker", 0.1, seed=3)
    assert bc.record(True) is None  # confirming needs a click
    f, i = bc.item
    dx, dy = ls.landmarks_on(f)[i]
    bc.place(dx + 3.0, dy + 4.0)
    assert bc.record(True)["distance_px"] == pytest.approx(5.0)
    bc.record(False)
    rows = L.load_blind(ls.dir)
    assert len(rows) == 2 and rows[1]["found"] == "0"
    s = L.blind_summary(rows)
    assert s == {"checked": 2, "found": 1, "not_found": 1, "median_px": 5.0, "p95_px": 5.0,
                 "max_px": 5.0, "over_limit": 1, "limit_px": 2.0}  # fmt: skip
    again = tool.BlindCheck(ls, "Checker", 0.1, seed=3)  # resumes after the checked ones
    assert len(again.items) == len(sample) - 2


def test_remove_draft_landmarks_keeps_touched_ones_and_never_reuses_ids():
    ls = L.LandmarkSet.create("x", "s", "v", (W, H), 5.0, 30, [0, 10], {0: 0.0, 10: 2.0}, 2.0)
    for i in (1, 2, 3):
        ls.registry[i] = {"description": "", "x_R": 5.0 * i, "y_R": 5.0, "annotator": L.DRAFT}
        ls.points.setdefault(10, {})[i] = [6.0 * i, 6.0, L.DRAFT]
    ls.points[10][2][2] = "Person"  # a person moved landmark 2 on keyframe 10
    assert ls.remove_draft_landmarks() == [1, 3]
    assert set(ls.registry) == {2} and ls.landmarks_on(10) == {2: (12.0, 6.0)}
    assert ls.next_id() == 4


def test_track_band_and_contrast_keep_candidates_off_plain_grass():
    labels = np.full((H, W), 1, np.uint8)  # runoff grass
    labels[150:210, :] = 0  # a straight of track
    band = D.track_band(labels, 20)
    assert band[140, 50] and not band[100, 50] and band[180, 50]
    flat = cv2.warpPerspective(_world(), _cam(0), (W, H))
    flat = cv2.addWeighted(flat, 0.03, np.full_like(flat, 120), 0.97, 0)  # grass-like, low contrast
    assert D.propose(flat) == []


def test_propagation_waits_for_eight_landmarks_on_r_and_clear_drops_drafts(tmp_path):
    tool = _script("draft_landmarks")
    ls = _shot(tmp_path)
    frames = tool.Frames(ls.dir)
    tool.propose(ls, frames, _args(n=5))
    with pytest.raises(L.LandmarkError, match="at least 8"):
        tool.propagate(ls, frames, _args())
    tool.propose(ls, frames, _args(n=10))  # the person would add these on R
    tool.propagate(ls, frames, _args())
    assert ls.provenance()["ai_draft"] > 10
    assert tool.clear(ls)["removed"] > 0
    assert all(not ls.landmarks_on(f) for f in ls.keyframes[1:])
    assert len(ls.landmarks_on(0)) == 10
