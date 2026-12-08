"""Simulated reviewer: judging check frames, the fix-and-rerun loop, flag agreement."""

import numpy as np
import pytest

from aerialrace.evaluation.review import (
    Reference,
    ReviewParams,
    box_error,
    eliminate,
    judge,
    simulate,
    span_agreement,
    spans_of,
)

N, FPS = 40, 10.0
CAR = (100.0, 50.0, 20.0, 10.0)  # the reference box on every box frame (a parked car)


def fake_front_end(reinit: dict, hidden: list, drift_at=10, lost_at=25, hidden_span=(30, 34)):
    """CSRT drifts off the car at ``drift_at`` and loses it at ``lost_at`` (until a re-init);
    the car is hidden in ``hidden_span``, where CSRT keeps a box unless a hidden span is set."""
    boxes = np.tile(np.array(CAR), (N, 1))
    state = np.ones(N, int)
    off, lost = False, False
    for i in range(N):
        if i in reinit:
            off = lost = False
        if i == drift_at and not any(r <= i for r in reinit if r >= drift_at - 5):
            off = True
        if i == lost_at and i not in reinit:
            lost = True
        if off:
            boxes[i, 0] += 30  # 1.5 box widths off
        in_hidden = any(a <= i <= b for a, b in hidden)
        if lost or in_hidden:
            boxes[i] = np.nan
            state[i] = 2
    return {"t": np.arange(N) / FPS, "fps": FPS, "init_frame": 0, "boxes": boxes, "state": state}


def reference() -> Reference:
    vis = {f: True for f in range(0, N, 5)}
    vis |= {30: False, 32: False}
    boxes = {f: CAR for f in range(0, N, 5) if f not in (30,)}
    return Reference(vis, boxes)


def test_box_error():
    assert box_error(CAR, CAR) == (0.0, 1.0)
    err, size = box_error((130.0, 50.0, 20.0, 10.0), CAR)
    assert err == pytest.approx(1.5) and size == 1.0
    assert box_error((100.0, 50.0, 40.0, 20.0), CAR)[1] == pytest.approx(2.0)


def test_judge_kinds():
    fe = fake_front_end({}, [])
    kinds = {x.frame: x.kind for x in judge(fe, reference(), ReviewParams(grace_s=0.0))}
    assert kinds[10] == "wrong_box" and kinds[25] == "missed"
    fe = fake_front_end({10: CAR}, [], lost_at=99)
    kinds = {x.frame: x.kind for x in judge(fe, reference(), ReviewParams(grace_s=0.0))}
    assert kinds == {30: "measured_hidden", 32: "measured_hidden"}
    # a track that ends by itself within the grace time after the hidden frame is not an error
    fe["state"][31:35] = 2
    fe["boxes"][31:35] = np.nan
    assert judge(fe, reference(), ReviewParams(grace_s=0.2)) == []


def test_simulate_fixes_errors_in_order():
    calls = []

    def run(reinit, hidden):
        calls.append((dict(reinit), list(hidden)))
        return fake_front_end(reinit, hidden)

    res = simulate(run, reference(), ReviewParams(grace_s=0.0))
    assert sorted(res["reinit_boxes"]) == [10, 25]
    assert res["hidden_spans"] == [(30, 34)]  # up to the frame before the next visible check
    assert res["interventions"] == 3 and res["rounds"] == len(calls) == 4
    assert res["given_up"] == {}
    assert (
        np.isnan(res["fe"]["boxes"][30:35]).all()
        and judge(res["fe"], reference(), ReviewParams()) == []
    )


def test_span_agreement_and_spans_of():
    flagged = np.array([0, 1, 1, 1, 0, 0, 1, 0], bool)
    truth = np.array([0, 0, 1, 1, 1, 0, 0, 0], bool)
    a = span_agreement(flagged, truth, np.ones(8, bool))
    assert (a["tp"], a["fp"], a["fn"], a["tn"]) == (2, 2, 1, 3)
    assert a["precision"] == 0.5 and a["recall"] == pytest.approx(2 / 3)
    assert spans_of(flagged) == [(1, 3), (6, 6)] and spans_of(np.zeros(3, bool)) == []


def test_eliminate_keeps_only_the_needed_fixes():
    """A reviewer added a re-init at 20 that nothing needed; the others are still needed."""
    run = fake_front_end
    res = eliminate(
        run, reference(), {10: CAR, 20: CAR, 25: CAR}, [(30, 34)], ReviewParams(grace_s=0)
    )
    assert res["needed_reinits"] == [10, 25] and res["needed_hidden"] == [[30, 34]]
    assert res["needed"] == 3 and res["of"] == 4 and res["dropped"] == [("reinit", 20)]
