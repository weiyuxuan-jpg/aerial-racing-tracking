"""Landmark / tyre annotations: keyframes, est / eval split, files, review rules, the editor."""

import csv
import importlib.util
import sys

import cv2
import numpy as np
import pytest

from aerialrace import landmarks as L
from aerialrace.config import PROJECT_ROOT
from aerialrace.video import H264Writer, iter_frames, read_frames

W, H = 640, 360


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _true_H(f: int) -> np.ndarray:
    """Frame f <- R: the camera pans right and zooms in a little per keyframe."""
    s, tx = 1.0 + 0.01 * f / 10, -3.0 * f / 10
    return np.array([[s, 0.02, tx], [-0.01, s, 2.0], [0, 0, 1.0]])


GROUND = {i + 1: (60.0 + 55 * (i % 5) + 7 * (i // 5), 50.0 + 70 * (i // 5) + 9 * (i % 3))
          for i in range(10)}  # fmt: skip


def _map(Hm, p):
    q = Hm @ np.array([p[0], p[1], 1.0])
    return (float(q[0] / q[2]), float(q[1] / q[2]))


def _set(tmp_path, keyframes=(0, 10, 20)) -> L.LandmarkSet:
    return L.LandmarkSet.create(
        tmp_path / "shot", "shot", "v.mp4", (W, H), 5.0, 30, list(keyframes),
        {f: f / 5.0 for f in keyframes}, 2.0, seed=0,
    )  # fmt: skip


def _fill(ls: L.LandmarkSet, n=9) -> None:
    for i in range(1, n + 1):
        x, y = GROUND[i]
        ls.registry[i] = {"description": f"kerb {i}", "x_R": x, "y_R": y, "annotator": "A"}
    for f in ls.keyframes[1:]:
        ls.points[f] = {i: [*_map(_true_H(f), GROUND[i]), "A"] for i in range(1, n + 1)}
    ls.tyres[0] = {k: [300.0 + j, 200.0, 0, "A"] for j, k in enumerate(L.TYRES)}


def test_keyframes_every_interval_within_the_segment():
    assert L.keyframe_indices(557, 24.0, 2.0) == list(range(0, 557, 48))
    assert L.keyframe_indices(557, 24.0, 2.0, start=100, end=300) == [100, 148, 196, 244, 292]
    assert L.keyframe_indices(330, 25.0, 2.0)[-1] == 300


def test_split_is_reproducible_disjoint_and_never_below_5_plus_3():
    for n, n_eval in ((8, 3), (9, 3), (10, 3), (12, 4)):
        ids = list(range(1, n + 1))
        a = L.split_landmarks(ids, 48, 0)
        assert a == L.split_landmarks(list(reversed(ids)), 48, 0)  # order does not matter
        evals = [i for i, s in a.items() if s == "eval"]
        assert len(evals) == n_eval and n - n_eval >= L.MIN_EST
        assert set(a.values()) == {"est", "eval"}
    assert set(L.split_landmarks(range(7), 0, 0).values()) == {""}  # too few: no split
    splits = {tuple(sorted(L.split_landmarks(range(10), f, 0).items())) for f in range(0, 200, 10)}
    assert len(splits) > 1  # depends on the keyframe


def test_fit_link_flags_a_misplaced_landmark():
    src = {i: GROUND[i] for i in range(1, 10)}
    dst = {i: _map(_true_H(20), p) for i, p in src.items()}
    Hm, res = L.fit_link(src, dst)
    assert max(res.values()) < 0.01
    dst[4] = (dst[4][0] + 20, dst[4][1])  # clicked the wrong kerb corner
    Hm, res = L.fit_link(src, dst)
    assert res[4] > 15 and max(r for i, r in res.items() if i != 4) < 0.5
    assert L.fit_link({1: (0, 0)}, {1: (1, 1)}) == (None, {})


def test_files_round_trip_with_split_and_digest(tmp_path):
    ls = _set(tmp_path)
    _fill(ls)
    ls.save("A", "test")
    back = L.LandmarkSet.load(tmp_path / "shot")
    assert back.registry[3]["description"] == "kerb 3"
    for f in ls.keyframes:
        assert back.digest(f) == ls.digest(f)
        a, b = back.landmarks_on(f), ls.landmarks_on(f)
        assert a.keys() == b.keys() and all(np.allclose(a[i], b[i], atol=0.05) for i in a)
    with (tmp_path / "shot" / L.POINTS).open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["frame"] for r in rows} == {"10", "20"}  # R positions live in the registry only
    per_frame = [r["split"] for r in rows if r["frame"] == "10"]
    assert per_frame.count("eval") == 3 and per_frame.count("est") == 6
    assert back.split_on(0) == dict.fromkeys(range(1, 10), "reference")
    assert len(back.tyres[0]) == 4 and back.t(20) == 4.0


def test_only_a_named_reviewer_reviews_and_any_change_voids_it(tmp_path):
    ls = _set(tmp_path)
    _fill(ls)
    for f in ls.keyframes:
        ls.mark_edited(f, "A")
    with pytest.raises(L.LandmarkError):
        ls.approve(10, "  ")
    ls.approve(10, "Reviewer", "2026-10-19")
    assert ls.status(10) == L.REVIEWED and ls.usable_frames() == [10]
    with pytest.raises(L.LandmarkError):
        ls.mark_edited(10, "A")  # editing a reviewed keyframe is refused
    ls.points[10][1][0] += 3.0  # changed behind the review's back
    assert ls.usable_frames() == []
    ls.reopen(10, "A", "kerb 1 moved")
    ls.mark_edited(10, "A")
    ls.points[10][2][0] = W + 50  # outside the image: an error blocks approval
    with pytest.raises(L.LandmarkError):
        ls.approve(10, "Reviewer")


def test_validate_warns_about_thin_unlinked_and_inconsistent_keyframes(tmp_path):
    ls = _set(tmp_path, (0, 10, 20, 30))
    _fill(ls)
    ls.points[20] = {i: ls.points[20][i] for i in (1, 2, 3, 4, 5)}  # too few to split
    ls.points[30] = {11: [100.0, 100.0, "A"], 12: [200.0, 100.0, "A"]}  # shares nothing
    ls.registry[11] = ls.registry[12] = {"description": "", "x_R": None, "y_R": None}
    ls.points[10][6][1] += 12  # off the homography fitted to the others
    ls.tyres[10] = {"fl": [10.0, 10.0, 0, "A"], "fr": [12.0, 10.0, 1, "A"]}
    issues = ls.validate()

    def has(frame, text):
        return any(i.frame == frame and text in i.message for i in issues)

    assert has(20, "5 landmarks: needs >= 8")
    assert has(30, "cannot be linked to R")
    assert has(10, "off the homography from keyframe 0") and has(10, "6 (")
    assert has(10, "2 of 4 tyre points")
    assert not has(10, "1 (") and not [i for i in issues if i.level == "error"]


def test_new_landmark_needs_no_description(tmp_path):
    tool = _script("annotate_landmarks")
    ls = _set(tmp_path)
    ses = tool.Session(ls, "Annotator")
    i = ses.new_landmark()  # the n key: no description asked, the next click places it
    ses.place(*GROUND[1])
    assert ls.registry[i]["description"] == ""
    assert ls.landmarks_on(0)[i] == pytest.approx(GROUND[1], abs=0.05)
    assert ses.save() == [0]


def test_draft_review_keeps_moves_deletes_undoes_and_waits_for_the_blind_check(tmp_path):
    tool = _script("annotate_landmarks")
    ls = _set(tmp_path)
    _fill(ls, 8)
    for i in range(1, 9):  # keyframe 10 drafted by the AI, keyframe 20 by a person
        ls.points[10][i][2] = L.DRAFT
    ls.save()
    assert L.blind_missing(ls) == [10]  # judging the drafts by eye first would spoil it
    L.append_blind(ls.dir, {"frame": 10, "id": 3, "found": 0, "checker": "B"})
    assert L.blind_missing(ls) == []
    rv = tool.DraftReview(ls, "Rev")
    assert rv.items == [(10, i) for i in range(1, 9)] and rv.source()[0] == 0
    p1 = tuple(ls.points[10][1][:2])
    rv.decide(L.CORRECT)
    assert tuple(ls.points[10][1][:2]) == p1 and ls.annotator_of(10, 1) == L.DRAFT  # untouched
    assert rv.decide(L.MOVED) is None  # moving needs a click
    x, y = ls.points[10][2][:2]
    rv.place(x + 3, y + 4)
    row = rv.decide(L.MOVED)
    assert row["shift_px"] == pytest.approx(5.0, abs=0.15) and ls.annotator_of(10, 2) == "Rev"
    rv.decide(L.DELETED)
    assert 3 not in ls.landmarks_on(10)
    rv.undo()  # the deletion is taken back
    assert 3 in ls.landmarks_on(10) and ls.annotator_of(10, 3) == L.DRAFT and rv.item == (10, 3)
    rows = L.load_draft_review(ls.dir)
    assert [r["decision"] for r in rows] == [L.CORRECT, L.MOVED]
    summary = L.draft_review_summary(rows)
    assert (summary["correct"], summary["moved"], summary["deleted"]) == (1, 1, 0)
    assert summary["moved_max_px"] == pytest.approx(5.0, abs=0.15)  # clicks round to 0.1 px
    again = tool.DraftReview(L.LandmarkSet.load(ls.dir), "Rev")  # a restart skips decided points
    assert again.items == [(10, i) for i in range(3, 9)]


def test_editor_session_places_predicts_undoes_and_respects_review(tmp_path):
    tool = _script("annotate_landmarks")
    ls = _set(tmp_path)
    ses = tool.Session(ls, "Annotator")
    # reference keyframe: clicks set the registry's R positions
    for i in range(1, 9):
        ses.new_landmark(f"kerb {i}")
        ses.place(*GROUND[i])
    assert ls.landmarks_on(0)[3] == pytest.approx(GROUND[3], abs=0.05)
    assert ls.status(0) == L.IN_PROGRESS and ses.dirty
    # next keyframe: after four well-spread clicks the other landmarks are predicted from them
    ses.goto(1)
    for i in (1, 5, 6, 8):
        ses.current = i
        ses.place(*_map(_true_H(10), GROUND[i]))
    pred, res = ses.predictions()
    assert set(pred) == {2, 3, 4, 7}
    assert np.allclose(pred[7], _map(_true_H(10), GROUND[7]), atol=0.3)  # clicks round to 0.1
    assert ses.next_missing() == 2 and ses.zoom_center == pytest.approx(pred[2])
    # a precise click moves the selected point; nudge, delete, undo
    ses.place(*_map(_true_H(10), GROUND[2]), centre_zoom=False)
    before = ls.landmarks_on(10)[2]
    ses.nudge(0.5, 0)
    assert ls.landmarks_on(10)[2][0] == pytest.approx(before[0] + 0.5)
    ses.delete_nearest(*before, radius=3)
    assert 2 not in ls.landmarks_on(10)
    ses.undo()
    assert 2 in ls.landmarks_on(10)
    # tyres
    ses.set_tyre("rl")
    ses.place(320.0, 210.0)
    ses.toggle_estimated()
    assert ls.tyres[10]["rl"][2] == 1
    assert ses.save() == [0, 10] and (tmp_path / "shot" / L.TYRE_FILE).exists()
    # a reviewed keyframe cannot be edited from the editor
    ls.approve(0, "Reviewer")
    ses.goto(0)
    ses.current = 1
    ses.place(1.0, 1.0)
    assert ls.landmarks_on(0)[1] == pytest.approx(GROUND[1], abs=0.05)
    assert "reviewed" in ses.message


def test_render_and_click_mapping(tmp_path):
    tool = _script("annotate_landmarks")
    ls = _set(tmp_path)
    _fill(ls, 8)
    (tmp_path / "shot" / tool.FRAMES).mkdir(parents=True)
    rng = np.random.default_rng(0)
    for f in ls.keyframes:
        img = (rng.random((H, W, 3)) * 255).astype(np.uint8)
        cv2.imwrite(str(tmp_path / "shot" / tool.FRAMES / f"{f:06d}.jpg"), img)
    ls.registry[1]["description"] = "外侧路肩 1"  # non-ASCII text in the status bar
    ses = tool.Session(ls, "A")
    ses.goto(1)
    ses.current = 1
    ses.zoom_center = ls.landmarks_on(10)[1]
    lay = tool.Layout((W, H), 1280, 860)
    canvas = tool.render(ses, tool.Images(tmp_path / "shot"), lay, show_help=True)
    assert canvas.shape == (lay.height, lay.width, 3)
    # the zoom panel's centre pixel maps back to the pixel under the zoom centre
    x0, y0 = lay.zoom_origin
    hw = tool.PANEL // (2 * lay.factor)
    cx, cy = int(round((hw + 0.5) * lay.factor)), int(round((hw + 0.5) * lay.factor))
    where, fx, fy = lay.hit(lay.vw + cx, tool.BAR + cy)
    assert where == "zoom" and abs(fx - (x0 + hw)) < 0.1 and abs(fy - (y0 + hw)) < 0.1
    assert lay.hit(10, tool.BAR + 10)[0] == "view"
    out = tool.write_preview(ses, tool.Images(tmp_path / "shot"), 10)
    assert cv2.imread(str(out)) is not None


def test_read_frames_matches_sequential_decoding(tmp_path):
    path = tmp_path / "v.mp4"
    with H264Writer(path, 10.0) as w:
        for k in range(12):
            w.write(np.full((48, 64, 3), 20 * k, np.uint8))
    seq = {i: (t, img) for i, t, img in iter_frames(path)}
    got = list(read_frames(path, [9, 2, 5]))
    assert [i for i, _, _ in got] == [2, 5, 9]
    for i, t, img in got:
        assert t == pytest.approx(seq[i][0]) and np.array_equal(img, seq[i][1])
    assert list(read_frames(path, [])) == []
