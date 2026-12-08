"""Automatic re-acquisition after a hard loss: prior, candidates, probes, colour check."""

import math

import cv2
import numpy as np
import pytest

from aerialrace.tracking.monitor import colour_hist
from aerialrace.tracking.reacquire import ReacquireParams, Reacquirer, foreground_fraction

FPS = 25.0
SIZE = (320, 240)
PAN = 3  # the camera pans right by 3 px per frame: the scene moves left in the image
H_STEP = np.array([[1.0, 0, -PAN], [0, 1.0, 0], [0, 0, 1.0]])  # H_{t<-t-1}
BUSH = (250, 330)  # world x range of an opaque bush (rows 90-150)


def world(seed=1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur((rng.random((240, 1200)) * 255).astype(np.uint8), (0, 0), 2.0)
    return cv2.merge([g // 2, 60 + g // 3, g // 2])  # grass-like texture


def car_world_x(i: int) -> float:
    return 100.0 + 7.0 * i  # 7 px per frame against the background, 4 px per frame in the image


def true_box(i: int) -> tuple[float, float, float, float]:
    return (car_world_x(i) - PAN * i, 110.0, 24.0, 12.0)


def scene(n=50, car_out=True, decoy=False):
    """A car drives under a bush and (``car_out``) comes out again, filmed by a panning camera;
    ``decoy``: a car-coloured patch painted on the ground just past the bush (static scenery)."""
    ground = world()
    rng = np.random.default_rng(3)
    bush = cv2.GaussianBlur(
        (rng.random((60, BUSH[1] - BUSH[0])) * 255).astype(np.uint8), (0, 0), 1.5
    )
    bush = cv2.merge([bush // 4, 70 + bush // 2, bush // 4])
    if decoy:
        ground[160:172, 350:374] = (40, 40, 220)
        ground[164:168, 356:368] = (240, 240, 240)
    for i in range(n):
        w = ground.copy()
        x = int(round(car_world_x(i)))
        if car_out or x < BUSH[0]:
            w[110:122, x : x + 24] = (40, 40, 220)  # red body
            w[114:118, x + 6 : x + 18] = (240, 240, 240)  # white stripe
        w[90:150, BUSH[0] : BUSH[1]] = bush
        yield i, w[:, PAN * i : PAN * i + SIZE[0]].copy()


def drive(frames, p: ReacquireParams, onset: int, lose_at: int):
    """Feed the frames; boxes are good before ``onset``; the loss is detected at ``lose_at``."""
    finder, appearance, out = Reacquirer(p, SIZE, FPS), None, None
    for i, img in frames:
        box = true_box(i) if i < onset else None
        if i == 5:
            h = colour_hist(img, true_box(i))
            appearance = (h / h.sum()).astype(np.float32)
        finder.observe(i, i / FPS, img, H_STEP if i else None, box)
        if i == lose_at:
            assert finder.lose(i, i / FPS, onset, appearance)
        if i >= lose_at and out is None:
            out = finder.step(i, i / FPS, img, H_STEP)
    return out, finder


def hidden_share(i: int) -> float:
    x = car_world_x(i)
    return max(0.0, min(x + 24, BUSH[1]) - max(x, BUSH[0])) / 24


@pytest.mark.parametrize("sources", [("template", "motion"), ("template",), ("motion",)])
def test_finds_the_car_again_after_it_comes_out_of_the_bush(sources):
    onset = 20  # the car's front reaches the bush at frame ~21.4
    res, finder = drive(scene(), ReacquireParams(sources=sources), onset, lose_at=24)
    assert res is not None and res.source in sources
    assert len(res.frames) == ReacquireParams().confirm_frames + 1
    assert res.frames == list(range(res.frames[0], res.frames[-1] + 1))
    assert all(hidden_share(i) < 0.5 for i in res.frames)  # the car is mostly out
    for i, b in zip(res.frames, res.boxes, strict=True):
        tx, ty, tw, th = true_box(i)
        assert math.hypot(b[0] + b[2] / 2 - tx - tw / 2, b[1] + b[3] / 2 - ty - th / 2) < 12, i
        assert 0.5 < math.sqrt(b[2] * b[3] / (tw * th)) < 2.0
    assert [f for f, v in res.speeds] == res.frames[1:]  # one speed per probe update
    assert np.median([v for _, v in res.speeds]) > 5  # 7 px/frame = 8.9 car sizes/s
    assert not finder.searching  # the search ends with the resume


def test_static_scenery_that_looks_like_the_car_is_never_resumed():
    """The car stays under the bush; a car-coloured patch on the ground matches the template and
    the colours, but moves with the background: its probes die, nothing resumes."""
    p = ReacquireParams(max_lost_s=1.5)
    res, finder = drive(scene(n=60, car_out=False, decoy=True), p, onset=20, lose_at=24)
    assert res is None and not finder.searching  # given up after max_lost_s
    died = [x for e in finder.log for x in e["probes"] if x["died"]]
    assert any(x["died"] == "static" for x in died)
    started = {(x["start"], tuple(x["box"])) for e in finder.log for x in e["probes"]}
    assert started  # the decoy was probed


def test_no_search_without_a_good_box_before_the_onset():
    finder = Reacquirer(ReacquireParams(), SIZE, FPS)
    frames = list(scene(n=3))
    for i, img in frames:
        finder.observe(i, i / FPS, img, H_STEP if i else None, None)
    assert not finder.lose(2, 2 / FPS, 2) and not finder.searching


def test_unknown_camera_motion_ends_the_search():
    finder = Reacquirer(ReacquireParams(), SIZE, FPS)
    for i, img in scene(n=12):
        finder.observe(i, i / FPS, img, H_STEP if i else None, true_box(i) if i < 8 else None)
        if i == 9:
            assert finder.lose(i, i / FPS, 8)
    assert finder.searching
    finder.observe(12, 12 / FPS, img, None, None)
    assert not finder.searching


def test_foreground_fraction_tells_a_car_from_the_scenery_around_it():
    img = np.zeros((100, 200, 3), np.uint8)
    img[:] = (40, 150, 60)  # grass
    img[40:60, 50:90] = (40, 40, 220)  # red car
    h = colour_hist(img, (50, 40, 40, 20))
    target = (h / h.sum()).astype(np.float32)
    assert foreground_fraction(img, (50, 40, 40, 20), target, 0.5) == pytest.approx(1.0)
    assert foreground_fraction(img, (45, 35, 50, 30), target, 0.5) == pytest.approx(800 / 1500)
    assert foreground_fraction(img, (120, 40, 40, 20), target, 0.5) == 0.0  # grass only
    assert math.isnan(foreground_fraction(img, (300, 40, 40, 20), target, 0.5))  # outside


def test_params_from_config():
    p = ReacquireParams.from_config(
        {"sources": ["motion"], "after": ["parked"], "template_scales": [0.5, 2], "x": 1}
    )
    assert p.sources == ("motion",) and p.after == ("parked",) and p.template_scales == (0.5, 2)
    assert ReacquireParams.from_config(None) == ReacquireParams()
    with pytest.raises(ValueError, match="sources"):
        ReacquireParams.from_config({"sources": ["detector"]})
