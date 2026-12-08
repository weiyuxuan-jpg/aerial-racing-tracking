"""Target-box annotation (protocol section 7): CSV round trip, drafts never overwrite a person's
rows, approval needs a reviewer, and the tracker-vs-box metrics of rq2_real / failure_analysis."""

import csv
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import pytest

from aerialrace import target_boxes as T
from aerialrace.config import PROJECT_ROOT
from aerialrace.evaluation.box_tracking import centre_error, iou, tracker_vs_boxes


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _front_end(n=50, shift=0.0):
    """t, CSRT boxes and guarded boxes: CSRT loses the car at frame 30, has no box after 40."""
    t = np.arange(n) / 25.0
    csrt = np.array([[100 + 2 * i + shift, 50.0, 40.0, 20.0] for i in range(n)])
    csrt[41:] = np.nan
    guarded = csrt.copy()
    guarded[30:] = np.nan
    return t, csrt, guarded


def _drafted(tmp_path, frames=(0, 10, 20, 30, 40, 45)):
    tb = T.TargetBoxes.load(tmp_path / "shot")
    t, csrt, guarded = _front_end()
    tb.draft(t, csrt, guarded, list(frames), {"front_end": "x.npz"})
    return tb


def test_box_frames_every_step_plus_landmark_keyframes():
    assert T.box_frames(3, 41) == [10, 20, 30, 40]
    assert T.box_frames(0, 100, 10, extra=[48, 96, 150]) == [
        0, 10, 20, 30, 40, 48, 50, 60, 70, 80, 90, 96, 100,
    ]  # fmt: skip
    assert T.box_frames(10, 5) == []


def test_drafts_mark_lost_and_missing_csrt_boxes(tmp_path):
    tb = _drafted(tmp_path)
    r = tb.rows
    assert r[0].is_draft and r[0].annotator == "AI-draft (CSRT pre-track)"
    assert r[0].box == (100.0, 50.0, 40.0, 20.0) and r[0].visibility == "" and r[0].notes == ""
    assert r[30].notes == T.NOTE_SHADOW and r[40].notes == T.NOTE_SHADOW
    assert r[45].box is None and r[45].notes == T.NOTE_NO_BOX
    assert tb.draft_box(10) == (120.0, 50.0, 40.0, 20.0) and tb.truth(reviewed_only=False) == {}


def test_csv_round_trip_has_the_protocol_columns(tmp_path):
    tb = _drafted(tmp_path)
    tb.decide(0, "Yuxuan Wei")  # accept the draft
    tb.decide(10, "Yuxuan Wei", (118.04, 49.96, 44.0, 22.0), T.PARTIAL, note="鼻翼被树挡住")
    tb.decide(45, "Yuxuan Wei", visibility=T.NOT_VISIBLE)
    tb.save()
    with (tmp_path / "shot" / T.FILE).open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == [
            "frame", "t_s", "x", "y", "w", "h", "visibility", "annotator", "checked_by", "notes",
        ]  # fmt: skip
        raw = {int(r["frame"]): r for r in reader}
    assert raw[45]["x"] == "" and raw[45]["visibility"] == "not_visible"
    assert raw[10]["x"] == "118.0" and raw[10]["notes"] == "鼻翼被树挡住"
    back = T.TargetBoxes.load(tmp_path / "shot")
    assert back.rows == tb.rows
    assert back.meta["edits"]["0"]["action"] == T.ACCEPTED
    assert back.meta["edits"]["10"]["action"] == T.REDRAWN
    assert back.meta["edits"]["45"]["action"] == T.NOT_VISIBLE
    assert back.accepted_frames() == {0}
    assert sorted(back.truth(reviewed_only=False)) == [0, 10, 45]


def test_a_redraft_never_touches_a_persons_rows(tmp_path):
    tb = _drafted(tmp_path)
    tb.decide(10, "Yuxuan Wei", (1.0, 2.0, 30.0, 15.0))
    tb.decide(40, "Yuxuan Wei", visibility=T.NOT_VISIBLE)
    tb.save()
    human = {f: tb.rows[f] for f in (10, 40)}
    t, csrt, guarded = _front_end(shift=7.0)
    tb = T.TargetBoxes.load(tmp_path / "shot")
    n = tb.draft(t, csrt, guarded, [0, 10, 20, 30, 40, 45, 49])
    assert n["kept_human"] == 2 and n["unchanged"] == 4 and n["added"] == 1
    assert tb.rows[0].box == (100.0, 50.0, 40.0, 20.0)  # without --redraft drafts stay
    n = tb.draft(t, csrt, guarded, [0, 10, 20, 40], redraft=True)
    assert n["replaced"] == 2 and n["kept_human"] == 2 and n["dropped"] == 3
    assert tb.rows[0].box == (107.0, 50.0, 40.0, 20.0)  # untouched draft refreshed
    assert {f: tb.rows[f] for f in (10, 40)} == human
    assert tb.draft_box(10) == (120.0, 50.0, 40.0, 20.0)  # the draft a person judged is kept
    assert sorted(tb.rows) == [0, 10, 20, 40]


def test_a_decision_needs_a_person_and_a_box(tmp_path):
    tb = _drafted(tmp_path)
    with pytest.raises(T.BoxError, match="person"):
        tb.decide(0, "")
    with pytest.raises(T.BoxError, match="person"):
        tb.decide(0, T.DRAFT)
    with pytest.raises(T.BoxError, match="no box"):
        tb.decide(45, "Yuxuan Wei")  # no CSRT box to accept: draw one or mark not visible
    with pytest.raises(T.BoxError, match="visibility"):
        tb.decide(0, "Yuxuan Wei", visibility="glimpse")


def test_approval_needs_a_reviewer_and_any_later_change_voids_it(tmp_path):
    tb = _drafted(tmp_path)
    tb.decide(0, "Yuxuan Wei")
    tb.decide(10, "Yuxuan Wei", (118.0, 50.0, 44.0, 22.0))
    for who in ("", "  ", "AI-draft (CSRT pre-track)"):
        with pytest.raises(T.BoxError, match="reviewer"):
            tb.approve([0, 10], who)
    assert not tb.is_reviewed(0) and tb.rows[0].checked_by == ""
    done, drafts = tb.approve(sorted(tb.rows), "Yuxuan Wei", "2026-12-05")
    assert done == [0, 10] and drafts == [20, 30, 40, 45]  # AI drafts are never approved
    assert tb.is_reviewed(0) and tb.rows[0].checked_by == "Yuxuan Wei"
    assert sorted(tb.truth()) == [0, 10]
    with pytest.raises(T.BoxError, match="reopen"):
        tb.decide(0, "Yuxuan Wei", (1.0, 1.0, 5.0, 5.0))
    tb.save()
    back = T.TargetBoxes.load(tmp_path / "shot")
    assert sorted(back.truth()) == [0, 10]
    back.rows[10].box = (119.0, 50.0, 44.0, 22.0)  # edited by hand after the review
    assert not back.is_reviewed(10) and sorted(back.truth()) == [0]
    assert back.status()["stale_reviews"] == [10]
    assert back.reopen([0], "Yuxuan Wei", "box too loose") == [0]
    assert not back.is_reviewed(0) and back.rows[0].checked_by == ""
    back.decide(0, "Yuxuan Wei", (101.0, 50.0, 38.0, 20.0))
    assert back.meta["edits"]["0"]["action"] == T.REDRAWN


def test_checked_by_typed_by_hand_is_not_a_review(tmp_path):
    tb = _drafted(tmp_path)
    tb.decide(0, "Yuxuan Wei")
    tb.rows[0].checked_by = "Yuxuan Wei"
    assert not tb.is_reviewed(0) and tb.truth() == {}
    assert tb.status()["checked_by_without_approval"] == [0]


def test_iou_and_centre_error():
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(1 / 3, abs=1e-4)
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert iou((np.nan,) * 4, (0, 0, 10, 10)) == 0.0 and iou(None, (0, 0, 1, 1)) == 0.0
    assert centre_error((0, 0, 10, 10), (3, 4, 10, 10)) == pytest.approx(5.0)
    assert np.isnan(centre_error((np.nan,) * 4, (0, 0, 10, 10)))


def test_tracker_vs_boxes_scores_visible_frames_and_counts_lost_as_zero():
    tracked = np.full((50, 4), np.nan)
    tracked[0] = (0, 0, 10, 10)  # exact: the accepted draft
    tracked[10] = (5, 0, 10, 10)  # IoU 1/3, centre 5 px off
    tracked[30] = (0, 0, 10, 10)  # a box while the car is not visible
    truth = {
        0: T.BoxRow(0, 0.0, (0, 0, 10, 10), T.FULL, "A"),
        10: T.BoxRow(10, 0.4, (0, 0, 10, 10), T.PARTIAL, "A"),
        20: T.BoxRow(20, 0.8, (0, 0, 10, 10), T.FULL, "A"),  # tracker lost: IoU 0
        30: T.BoxRow(30, 1.2, None, T.NOT_VISIBLE, "A"),
        60: T.BoxRow(60, 2.4, (0, 0, 10, 10), T.FULL, "A"),  # beyond the run: ignored
    }
    df, s = tracker_vs_boxes(tracked, truth, car_size_px=10.0, accepted={0})
    assert list(df["frame"]) == [0, 10, 20, 30]
    assert s["frames_visible"] == 3 and s["frames_partial"] == 1 and s["frames_not_visible"] == 1
    assert s["share_iou_ge_threshold"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["iou_median"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["tracker_box_share"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["centre_error_median_car_sizes"] == pytest.approx(0.25)  # 0 and 0.5 car sizes
    assert s["tracker_box_when_not_visible"] == 1
    assert s["accepted_draft_share"] == pytest.approx(1 / 3, abs=1e-4)
    assert pd.isna(df.set_index("frame").loc[20, "centre_error_px"])


def test_failure_analysis_reads_the_annotation_tool_format(tmp_path, monkeypatch):
    tool = _script("failure_analysis")
    monkeypatch.setattr(tool, "resolve", lambda p: tmp_path / p)
    d = tmp_path / "data" / "annotations" / "s"
    tb = T.TargetBoxes.load(d)
    t, csrt, guarded = _front_end()
    tb.draft(t, csrt, guarded, [0, 10, 20, 30])
    tb.decide(0, "Yuxuan Wei")
    tb.decide(10, "Yuxuan Wei", (500.0, 500.0, 40.0, 20.0))
    tb.decide(20, "Yuxuan Wei", visibility=T.NOT_VISIBLE)
    tb.approve([0, 20], "Yuxuan Wei")
    tb.save()
    assert tool.target_boxes("s") == {0: (100.0, 50.0, 40.0, 20.0)}  # reviewed boxes only
    assert tool.target_boxes("s", include_unreviewed=True) == {
        0: (100.0, 50.0, 40.0, 20.0),
        10: (500.0, 500.0, 40.0, 20.0),
    }  # a dry run adds a person's unreviewed boxes, never the AI drafts (frame 30)
    assert tool.target_boxes("missing") == {}
    fc = {"reg_car_sizes": 0.1, "pos_car_sizes": 0.4, "ground_point_car_sizes": 0.3}
    row = {"entry": "s", "t_s": 0.0, "car_size_px": 10.0, "has_tyres": True, "reg_e_C2": 0.5,
           "monitor_events": "", "pos_e_C2": 8.0, "mgt_C2": 0.2, "gp_box_center": 6.0}  # fmt: skip
    df = pd.DataFrame([row | {"frame": 0}, row | {"frame": 10}])
    ann = {"s": tool.target_boxes("s", include_unreviewed=True)}
    rows = tool.keyframe_failures(df, fc, "box_center", {"s": guarded}, ann)
    assert [r["stage"] for r in rows] == ["ground point", "tracking"]


def test_rq2_scores_the_guarded_box_against_reviewed_boxes(tmp_path, monkeypatch):
    tool = _script("rq2_real")
    monkeypatch.setattr(tool, "resolve", lambda p: tmp_path / p)
    run = tmp_path / "run"
    run.mkdir()
    t, csrt, guarded = _front_end()
    np.savez(run / "front_end.npz", t=t, fps=25.0, init_frame=0, stopped_at=-1, boxes=guarded,
             csrt_boxes=csrt)  # fmt: skip
    (run / "summary.json").write_text(json.dumps({"target": {"init_box": [0, 0, 40, 10]}}))
    assert tool.score_boxes("s", run, False) is None  # no target_boxes.csv
    tb = T.TargetBoxes.load(tmp_path / "data" / "annotations" / "s")
    tb.draft(t, csrt, guarded, [0, 10, 20, 30, 40])
    for f in (0, 30):
        tb.decide(f, "Yuxuan Wei")  # frame 30: the CSRT shadow box was right, the guard not
    tb.decide(10, "Yuxuan Wei", (130.0, 50.0, 40.0, 20.0))  # 10 px right of the tracker
    tb.save()
    assert tool.score_boxes("s", run, False) is None  # nothing reviewed yet
    df, s = tool.score_boxes("s", run, True)
    assert s["frames_visible"] == 3 and s["car_size_px"] == 20.0
    # frame 30: the guarded box is NaN (lost), so IoU 0 although the shadow box was right
    assert s["share_iou_ge_threshold"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["accepted_draft_share"] == pytest.approx(2 / 3, abs=1e-4)
    assert df.set_index("frame").loc[10, "centre_error_car_sizes"] == pytest.approx(0.5)
    tb.approve([0, 10], "Yuxuan Wei")
    tb.save()
    _, s = tool.score_boxes("s", run, False)
    assert s["frames_visible"] == 2


def test_the_window_session_saves_each_decision_and_moves_on(tmp_path):
    tool = _script("annotate_target_boxes")
    tb = _drafted(tmp_path)
    tb.save()
    with pytest.raises(T.BoxError):
        tool.Session(tb, "")
    ses = tool.Session(tb, "Yuxuan Wei")
    assert ses.frame == 0
    ses.decide(T.FULL)
    assert ses.frame == 10 and not tb.rows[0].is_draft
    ses.pending = (121.0, 49.0, 42.0, 21.0)
    ses.decide(T.PARTIAL)
    assert tb.rows[10].box == (121.0, 49.0, 42.0, 21.0) and tb.rows[10].visibility == T.PARTIAL
    ses.goto(5)  # frame 45: no draft box
    ses.decide(T.FULL)
    assert "no box" in ses.message and tb.rows[45].is_draft
    ses.decide(T.NOT_VISIBLE)
    assert tb.rows[45].visibility == T.NOT_VISIBLE
    ses.goto(0)
    ses.next_draft()
    assert ses.frame == 20
    back = T.TargetBoxes.load(tmp_path / "shot")
    assert back.rows == tb.rows  # every decision was saved at once
    assert tool._ranges([0, 10, 20, 48, 50, 60, 100], 10) == "0-20, 48-60, 100"
