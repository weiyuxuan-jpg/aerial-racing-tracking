"""Real-stop candidates (task 0-3): stationary episodes, their evidence, the confirm files."""

import importlib.util
import sys
import types

import numpy as np

from aerialrace import stop_candidates as SC
from aerialrace.config import PROJECT_ROOT


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _pan(dx: float) -> np.ndarray:
    """H_{k+1<-k} of a camera panning right by dx px per sample (the scene moves left)."""
    return np.array([[1, 0, -dx], [0, 1, 0], [0, 0, 1.0]])


def _shot(n=10, dt=0.5, dx=30.0):
    """A car that drives in, stops 2 s at ground x = 500, and drives away; a parked car the
    whole time; a car always moving. Boxes are in each sample's own pixels (camera pans)."""
    samples = []
    for k in range(n):
        off = -dx * k  # ground x -> image x
        boxes = [(800 + off - 20, 200, 40, 20)]  # parked
        x_stop = 500 if 3 <= k <= 7 else (500 - 120 * (3 - k) if k < 3 else 500 + 120 * (k - 7))
        boxes.append((x_stop + off - 20, 100, 40, 20))
        boxes.append((100 + 150 * k + off - 20, 300, 40, 20))  # moving
        samples.append(SC.Sample(k, k * dt, (1600, 400), boxes))
    return samples, [_pan(dx)] * (n - 1)


def test_a_stop_is_found_with_its_evidence_and_parked_cars_are_marked():
    samples, homs = _shot()
    eps = SC.episodes(samples, homs, min_stop_s=1.0)
    stop = [e for e in eps if e.boxes[0] == 1]
    assert len(stop) == 1 and (stop[0].first, stop[0].last) == (3, 7)
    assert stop[0].start == "moved_in" and stop[0].end == "moved_away"
    assert stop[0].speed_before > 3  # 120 px / 0.5 s = 6 car sizes / s at sqrt(40 x 20)
    parked = [e for e in eps if e.boxes[0] == 0]
    assert len(parked) == 1 and parked[0].start == "from_first_sample"
    assert parked[0].end == "to_last_sample" and SC.rank(stop[0]) < SC.rank(parked[0])
    assert not [e for e in eps if e.boxes[0] == 2]  # never stationary


def test_short_stops_and_unknown_motion_break_episodes():
    samples, homs = _shot()
    assert [e for e in SC.episodes(samples, homs, min_stop_s=2.5) if e.boxes[0] == 1] == []
    homs[4] = None  # no camera motion between samples 4 and 5: no link across
    stop = [e for e in SC.episodes(samples, homs, min_stop_s=1.0) if e.boxes[0] == 1]
    assert [(e.first, e.last) for e in stop] == [(5, 7)]  # 3-4 is only 0.5 s long
    assert stop[0].start == "unknown"


def test_a_different_car_on_the_same_place_is_not_a_stop():
    samples, homs = _shot()
    # pretend the pack is dense: every link of the stopping car is a different car
    same = lambda k, i, j: i != 1  # noqa: E731
    assert not [e for e in SC.episodes(samples, homs, same=same) if e.boxes[0] == 1]
    tool = _script("stop_candidates")
    a = np.random.default_rng(0).random((64, 64, 3)).astype(np.float32)
    assert (
        tool.ncc(a, a) > 0.99 and abs(tool.ncc(a, np.random.default_rng(1).random(a.shape))) < 0.2
    )


def test_confirm_writes_decisions_and_stops(tmp_path):
    tool = _script("confirm_stops")
    d = tmp_path / "shot"
    d.mkdir()
    cols = ["cand_id", "start_s", "end_s", "duration_s", "region", "time_base", "start_evidence",
            "end_evidence", "speed_before_cs", "speed_after_cs", "decision", "context",
            "in_pit_or_grid", "decided_by", "decided_on"]  # fmt: skip
    rows = [{"cand_id": f"c0{i}", "start_s": i, "end_s": i + 2, "duration_s": 2, "region": "track",
             "time_base": "v.mp4"} for i in (1, 2, 3)]  # fmt: skip
    tool.write(d / "stop_candidates.csv", cols, rows)
    tool.OUT = str(tmp_path)
    sh = tool.Shot("shot")
    sh.decide(0, "stop", "Person", "unknown", pit=False)
    sh.decide(1, "not_stop", "Person")
    sh.decide(2, "stop", "Person", "congestion", pit=True)
    tool.add_stop(sh.stop_path, 9.0, 11.0, "incident", False, "Person", "missed")
    stops = tool.read(sh.stop_path)
    assert [r["stop_id"] for r in stops] == ["s_c01", "s_c03", "m1"]
    assert stops[0]["annotator"] == tool.AI and stops[0]["checked_by"] == "Person"
    assert stops[1]["in_pit_or_grid"] == "1" and stops[2]["annotator"] == "Person"
    sh.clear(2)  # back: the stop disappears, the hand-added one stays
    assert [r["stop_id"] for r in tool.read(sh.stop_path)] == ["s_c01", "m1"]
    assert [c["decision"] for c in tool.read(d / "stop_candidates.csv")] == ["stop", "not_stop", ""]


def test_a_missed_box_does_not_split_one_stop():
    samples, homs = _shot()
    del samples[5].boxes[1]  # the stopped car is missed once (index 2 -> 1 for the mover)
    stop = [e for e in SC.episodes(samples, homs, min_stop_s=1.0) if e.boxes[0] == 1]
    assert [(e.first, e.last) for e in stop] == [(3, 7)] and stop[0].boxes[2] is None
    assert len([e for e in SC.episodes(samples, homs, max_gap=0) if e.boxes[0] == 1]) == 0


def test_summary_never_pools_strata(tmp_path, capsys):
    tool = _script("confirm_stops")
    tool.OUT = str(tmp_path)
    for shot, rows in {"hua2": [("s_c01", 0), ("s_c02", 1), ("s_c03", 1)],
                       "karting": [(f"s_c{i:02d}", 0) for i in range(12)]}.items():  # fmt: skip
        stops = [{"stop_id": sid, "start_s": 0, "end_s": 2, "in_pit_or_grid": pit}
                 for sid, pit in rows]  # fmt: skip
        (tmp_path / shot).mkdir()
        tool.write(tmp_path / shot / "stops.csv", tool.STOP_COLUMNS, stops)
    tool.summary()
    out = capsys.readouterr().out
    test = "full_size / test: 1 stops outside pit / grid (1 with the onset before the clip), 2 in"
    assert test in out
    assert "full_size: 1 in 2 test shot(s) (hua2, track_parking) -> NOT met" in out
    assert "kart: 12 in 1 test shot(s) (karting) -> met (0 with the onset in the clip" in out
    assert "one test shot only; parameters from " in out
    assert "13" not in out.split("feasibility")[1]  # 1 + 12 is never reported


def test_candidates_with_decisions_are_left_alone(tmp_path):
    tool = _script("stop_candidates")
    tool.OUT = str(tmp_path)
    d = tmp_path / "shot"
    (d / "stop_candidates").mkdir(parents=True)
    tool._write(
        d / "stop_candidates.csv", ["cand_id", "decision"], [{"cand_id": "c01", "decision": "stop"}]
    )
    (d / "stop_candidates" / "c01.jpg").write_bytes(b"the evidence the decision rests on")
    before = {p: p.read_bytes() for p in d.rglob("*") if p.is_file()}
    assert tool.run(types.SimpleNamespace(name="shot"), None) == {"shot": "shot", "kept": True}
    assert {p: p.read_bytes() for p in d.rglob("*") if p.is_file()} == before


def test_stops_already_there_when_the_clip_begins_are_marked():
    tool = _script("confirm_stops")
    cands = {
        "c01": {"start_evidence": "from_first_sample"},
        "c02": {"start_evidence": "moved_in"},
        "e01": {"start_evidence": "event annotation E5 (stopped_after_collision)"},
    }
    stops = (("s_c01", 0), ("s_c02", 4.5), ("s_e01", 11.0), ("m1", 0), ("m2", 3))
    marked = [tool.onset_before_clip({"stop_id": sid, "start_s": t}, cands) for sid, t in stops]
    assert marked == [True, False, False, True, False]
