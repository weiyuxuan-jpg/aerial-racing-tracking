"""Background-guided CSRT: local motion of a homography, overlay painting, rescaled restarts."""

import math

import cv2
import numpy as np
import pytest

from aerialrace.tracking.guided import (
    GuidedTracker,
    GuideParams,
    clip_box,
    fill_boxes,
    grey_patch,
    local_motion,
    match_scale,
    overlap_fraction,
)

SIZE = (480, 360)


def similarity(scale: float, rot_deg: float, shift=(0.0, 0.0), about=(0.0, 0.0)) -> np.ndarray:
    a = math.radians(rot_deg)
    c, s = scale * math.cos(a), scale * math.sin(a)
    cx, cy = about
    T = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1.0]])
    R = np.array([[c, -s, shift[0]], [s, c, shift[1]], [0, 0, 1.0]])
    return T @ R @ np.linalg.inv(T)


def test_local_motion_of_a_similarity_and_a_projective_map():
    H = similarity(1.2, 10.0, (5.0, -3.0))
    q, s, r = local_motion(H, (40.0, 30.0))
    np.testing.assert_allclose(q, (H @ [40, 30, 1])[:2])
    assert s == pytest.approx(1.2) and r == pytest.approx(10.0)
    P = np.array([[1.1, 0.05, 3.0], [-0.02, 0.95, 1.0], [2e-4, -1e-4, 1.0]])
    p, eps = np.array([200.0, 150.0]), 1e-3

    def f(x):
        v = P @ [x[0], x[1], 1]
        return v[:2] / v[2]

    J = np.stack([(f(p + [eps, 0]) - f(p - [eps, 0])), (f(p + [0, eps]) - f(p - [0, eps]))], 1)
    _, s, _ = local_motion(P, p)
    assert s == pytest.approx(math.sqrt(abs(np.linalg.det(J / (2 * eps)))), rel=1e-6)


def test_clip_overlap_and_fill():
    assert clip_box((-10, 5, 30, 20), (100, 80)) == (0.0, 5.0, 20.0, 20.0)
    assert clip_box((90, 70, 30, 20), (100, 80)) == (90.0, 70.0, 10.0, 10.0)
    assert overlap_fraction((0, 0, 10, 10), [(5, 0, 10, 10), (0, 0, 2, 2)]) == 0.5
    assert overlap_fraction((0, 0, 10, 10), []) == 0.0
    img = np.zeros((40, 60, 3), np.uint8)
    img[:] = (10, 200, 30)
    img[10:20, 20:40] = (255, 255, 255)  # a "logo" on a uniform scene
    out = fill_boxes(img, [(20, 10, 20, 10)])
    assert (out[10:20, 20:40] == (10, 200, 30)).all() and (img[10:20, 20:40] == 255).all()


def texture(seed=0, size=SIZE) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur((rng.random(size[::-1]) * 255).astype(np.uint8), (0, 0), 3.0)
    return cv2.cvtColor(cv2.equalizeHist(g), cv2.COLOR_GRAY2BGR)


def test_match_scale_finds_the_zoom():
    img = texture(1)
    box = (200.0, 150.0, 60.0, 40.0)
    tmpl, k = grey_patch(img, box)
    zoom = similarity(1.3, 0.0, about=(230.0, 170.0))
    zoomed = cv2.cvtColor(cv2.warpPerspective(img, zoom, SIZE), cv2.COLOR_BGR2GRAY)
    scales = np.exp(np.linspace(math.log(0.8), math.log(1.8), 11))
    s, c, score = match_scale(zoomed, tmpl, k, (236.0, 166.0), scales)
    assert s == pytest.approx(1.3, rel=0.06) and score > 0.8
    np.testing.assert_allclose(c, (230.0, 170.0), atol=3)


def car_scene(t: int, zoom_per_frame: float) -> tuple[np.ndarray, np.ndarray, tuple]:
    """A textured ground and a car, filmed by a camera that zooms about the image centre."""
    world = texture(2, (960, 720))
    cv2.rectangle(world, (440, 340), (520, 380), (40, 40, 220), -1)  # the car, parked
    cv2.rectangle(world, (455, 352), (505, 368), (240, 240, 240), -1)
    z = zoom_per_frame**t
    S = similarity(z, 0.0, about=(480.0, 360.0))
    T = np.array([[1, 0, -240], [0, 1, -180], [0, 0, 1.0]])  # world centre -> frame centre
    G = T @ S
    frame = cv2.warpPerspective(world, G, SIZE)
    x0, y0 = (G @ [440, 340, 1])[:2]
    x1, y1 = (G @ [520, 380, 1])[:2]
    return frame, G, (x0, y0, x1 - x0, y1 - y0)


@pytest.mark.parametrize("refine", [False, True])
def test_guided_tracker_follows_the_zoom(refine):
    """The camera zooms out 3 % per frame for 30 frames (to 0.40x): the guided box keeps the
    car's size within 15 %, via automatic restarts; plain CSRT lags behind."""
    zoom, n = 0.97, 30
    trackers = {
        "guided": GuidedTracker(GuideParams(rescale=True, refine_scale=refine)),
        "plain": GuidedTracker(GuideParams(rescale=False)),
    }
    frame, G_prev, truth = car_scene(0, zoom)
    for tr in trackers.values():
        tr.init(frame, truth)
    boxes = {}
    for t in range(1, n + 1):
        frame, G, truth = car_scene(t, zoom)
        H_cur_prev = G @ np.linalg.inv(G_prev)
        for name, tr in trackers.items():
            ok, box = tr.update(frame)
            boxes[name], _ = tr.follow(frame, H_cur_prev, ok, box)
        G_prev = G
    true_size = math.sqrt(truth[2] * truth[3])
    guided, plain = trackers["guided"], trackers["plain"]
    assert guided.auto_reinits >= 4 and guided.reinits == 0 and plain.auto_reinits == 0
    assert math.sqrt(boxes["guided"][2] * boxes["guided"][3]) == pytest.approx(true_size, rel=0.15)
    assert math.sqrt(boxes["plain"][2] * boxes["plain"][3]) > 1.3 * true_size  # lags behind
    c = np.array(boxes["guided"][:2]) + np.array(boxes["guided"][2:]) / 2
    np.testing.assert_allclose(c, (truth[0] + truth[2] / 2, truth[1] + truth[3] / 2), atol=4)


def test_coasting_carries_the_box_with_the_background_and_the_car():
    """While CSRT fails, the centre moves with the background (a pan) plus the car's own last
    velocity, and CSRT restarts there every ``coast_restart_frames`` failures."""
    frame = texture(3)
    tr = GuidedTracker(GuideParams(coast_restart_frames=3, coast_max_frames=6))
    tr.init(frame, (200.0, 150.0, 40.0, 20.0))  # centre (220, 160)
    pan = similarity(1.0, 0.0, (-10.0, 0.0))  # the scene moves 10 px left per frame
    for k in range(1, 4):  # the car drives 4 px right of the background per frame
        box = (200.0 - 6 * k, 150.0, 40.0, 20.0)
        _, restarted = tr.follow(frame, pan, True, box)
        assert not restarted
    np.testing.assert_allclose(tr.velocity, (4.0, 0.0), atol=1e-6)
    restarts = []
    for _ in range(8):
        box, restarted = tr.follow(frame, pan, False, (0.0, 0.0, 0.0, 0.0))
        restarts.append(restarted)
    assert restarts == [False, False, True, False, False, True, False, False]
    np.testing.assert_allclose(tr.centre, (220 - 18 - 6 * 8, 160), atol=1e-6)
    assert tr.auto_reinits == 2 and tr.reinits == 0


def test_no_restart_on_an_implausible_box():
    """A zoom that would make the box larger than half the frame does not restart CSRT."""
    frame = texture(4)
    tr = GuidedTracker(GuideParams(rescale=True))
    tr.init(frame, (200.0, 150.0, 80.0, 40.0))
    ok, box = tr.update(frame)
    out, restarted = tr.follow(frame, similarity(3.5, 0.0, about=(240.0, 170.0)), ok, box)
    assert not restarted and out == box and tr.auto_reinits == 0
    assert tr.update(frame)[0]  # CSRT still runs on its old box
