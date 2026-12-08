"""Real-footage pipeline core: front end without ground truth, Kalman scaling, stop-candidate
checks, and the config editor behind scripts/pick_box.py."""

import math

import cv2
import numpy as np
import pytest
import yaml

from aerialrace.config import DEFAULT_CONFIG, load_config, set_target_box
from aerialrace.events.stop_rule import Candidate
from aerialrace.pipeline.real import (
    LOST,
    TRACKING,
    WAITING,
    candidate_cues,
    check_candidates,
    condition_results,
    cut_frames,
    grab_patch,
    local_results,
    median_background,
    patch_ncc,
    run_real_front_end,
    scaled_kalman,
    segment_slices,
    verdict,
)
from aerialrace.pipeline.stage_c import params
from aerialrace.registration.homography import corner_error
from aerialrace.tracking.monitor import MonitorParams
from aerialrace.tracking.reacquire import ReacquireParams

FPS = 10.0
SIZE = (320, 240)


def background(seed=1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur((rng.random(SIZE[::-1]) * 255).astype(np.uint8), (0, 0), 2.0)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def draw_car(img: np.ndarray, x: float, y: float = 110) -> None:
    x0 = int(round(x))
    img[int(y) : int(y) + 14, max(x0, 0) : x0 + 28] = (40, 40, 220)  # red body
    img[int(y) + 5 : int(y) + 9, max(x0 + 6, 0) : x0 + 22] = (240, 240, 240)  # white stripe


def frames_car_exits(n=40, speed_px=8.0, x_start=60.0):
    bg = background()
    for i in range(n):
        img = bg.copy()
        draw_car(img, x_start + speed_px * i)
        yield i, i / FPS, img


def front_end(**kw):
    cfg = load_config()
    reg = cfg["registration"] | {"work_scale": 1.0, "max_corners": 400}
    gate = params(cfg["tracking"]["kalman"], 2000.0, 1.0)
    target = {"init_frame": 2, "init_box": (60 + 16, 110, 28, 14), "reinit_boxes": {}}
    target |= kw.pop("target", {})
    return run_real_front_end(
        frames_car_exits(), 40, FPS, target, reg, MonitorParams(), gate, progress=False, **kw
    )


def test_front_end_loses_the_car_at_the_frame_edge_and_keeps_a_shadow():
    fe = front_end()
    st = fe["state"]
    assert (st[:2] == WAITING).all() and st[2] == TRACKING
    assert list(fe["lost_reasons"]) == ["at_border"]
    lost = int(fe["lost_frames"][0])
    # the car's right end reaches x = 317 (320 - 3) at frame (317 - 28 - 60) / 8 ~ 28.6
    assert 27 <= lost <= 30 and (st[lost:] == LOST).all()
    measured = np.all(np.isfinite(fe["boxes"]), axis=1)
    assert measured[2:lost].all() and not measured[lost:].any() and not measured[:2].any()
    # before the loss CSRT follows the car (centre x = 74 + 8 i)
    cx = fe["boxes"][2:lost, 0] + fe["boxes"][2:lost, 2] / 2
    np.testing.assert_allclose(cx, 74 + 8 * np.arange(2, lost), atol=3)
    # the naive measurement keeps every box CSRT calls a success, also after the loss
    naive = np.all(np.isfinite(fe["naive_boxes"]), axis=1)
    assert (naive[lost:] == fe["tracker_ok"][lost:]).all()
    assert fe["flag_at_border"][lost] and fe["stopped_at"] == -1
    assert corner_error(fe["H_C2"][-1], np.eye(3), SIZE) < 0.5  # static camera

    cfg = load_config()
    res = condition_results(
        fe, cfg["tracking"]["kalman"], 1.0, dict.fromkeys(("C0", "C1", "C2", "C3"), 2000.0)
    )
    v = res["C2"]["speed_s"]
    assert np.nanmedian(v) == pytest.approx(8 * FPS, rel=0.05)  # 80 px/s
    assert np.isnan(v[lost:]).all()  # nothing measured after the loss


def test_front_end_reinit_and_stop_on_event():
    fe = front_end(target={"reinit_boxes": {10: (60 + 80, 110, 28, 14)}})
    assert fe["reinit"].sum() == 1 and fe["reinit"][10]
    fe = front_end(stop_on_event=True)
    lost = int(fe["lost_frames"][0])
    assert fe["stopped_at"] == lost and len(fe["t"]) == lost + 1


def test_scaled_kalman():
    tuning = {
        "r_px2": {"auto": 3.0},
        "q": {
            f"auto/{c}": {"q": q}
            for c, q in zip(("C0", "C1", "C2", "C3"), (1e6, 3e4, 2e4, 1e4), strict=True)
        },
    }
    r, qs, k2 = scaled_kalman(tuning, 50.0, 100.0, q_from={"C0": "C2"})
    assert k2 == 0.25 and r == 0.75
    assert qs == {"C0": 5000.0, "C1": 7500.0, "C2": 5000.0, "C3": 2500.0}


def test_patch_ncc_and_grab_patch():
    rng = np.random.default_rng(0)
    a = rng.random((12, 20))
    assert patch_ncc(a, 3 * a + 7) == pytest.approx(1.0)
    assert patch_ncc(a, -a) == pytest.approx(-1.0)
    assert math.isnan(patch_ncc(np.ones((5, 5)), a[:5, :5]))
    gray = (rng.random((60, 80)) * 255).astype(np.uint8)
    T = np.array([[1.0, 0, 30], [0, 1.0, 20], [0, 0, 1]])
    patch, inside = grab_patch(gray, T, (16, 10))
    np.testing.assert_allclose(patch, gray[20:30, 30:46])
    assert inside.all()
    T[0, 2] = 70  # half of the patch is beyond the right edge
    _, inside = grab_patch(gray, T, (16, 10))
    assert inside.mean() == pytest.approx(10 / 16)


def test_median_background_drops_a_passing_car():
    rng = np.random.default_rng(2)
    scene = rng.random((10, 20)).astype(np.float32) * 100
    patches = [scene + rng.normal(0, 1, scene.shape) for _ in range(7)]
    patches[2][2:8, 4:16] = 250  # a car drives through in two of the frames
    patches[5][2:8, 4:16] = 250
    full, edge = np.ones(scene.shape, bool), np.zeros(scene.shape, bool)
    bg, used = median_background(patches + [scene * 0], [full] * 7 + [edge])
    assert used == 7  # the patch that is outside its frame is not used
    assert patch_ncc(bg, scene) > 0.99


def cand(start_idx, end_idx) -> Candidate:
    t0, t1 = start_idx / FPS, end_idx / FPS
    return Candidate(t0, t1, (t0 + t1) / 2, 100.0, 1.0, 1.0, 0.99, start_idx, end_idx)


def test_candidate_cues_and_verdict():
    boxes = np.full((30, 4), np.nan)
    boxes[10:30] = (100, 50, 28, 14)
    boxes[10:15, 0] = 290  # the first frames of the "stop" sit at the right edge
    app = np.full(30, 0.3)
    c = candidate_cues(cand(10, 29), boxes, app, SIZE, 3, head_frames=5)
    assert c["edge_at_start"] == 1.0 and c["appearance"] == pytest.approx(0.3)
    assert verdict(c, math.nan, 0.8, 0.65).startswith("car left the view")
    inner = {"edge_at_start": 0.0, "appearance": 0.3}
    assert verdict(inner, 0.95, 0.8, 0.65).startswith("static scenery")
    assert verdict(inner, 0.2, 0.8, 0.65).startswith("review")
    assert verdict(inner, math.nan, 0.8, 0.65).startswith("unknown")
    assert verdict({"edge_at_start": 0.0, "appearance": 0.9}, 0.2, 0.8, 0.65).startswith(
        "the box no longer"
    )


def test_check_candidates_tells_a_stopped_car_from_a_box_on_scenery(tmp_path):
    """Static camera, 40 frames. A car drives through the checked spot at frame 8 (it must drop
    out of the empty-scene median) and, in the 'stopped' video, parks there from frame 20 on."""
    n, box = 40, (150, 110, 28, 14)
    bg = background(seed=3)
    paths = {}
    for name in ("scenery", "stopped"):
        path = tmp_path / f"{name}.avi"
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, SIZE)
        for i in range(n):
            img = bg.copy()
            if i == 8:
                draw_car(img, box[0])  # a passing car, outside the candidate
            if name == "stopped" and i >= 20:
                draw_car(img, box[0])
            w.write(img)
        w.release()
        paths[name] = path
    boxes = np.full((n, 4), np.nan)
    boxes[20:] = box
    fe = {
        "t": np.arange(n) / FPS,
        "H_C2": np.repeat(np.eye(3)[None], n, axis=0),
        "frame_size": np.array(SIZE),
        "sig_appearance": np.full(n, 0.3),
    }
    guard = {"sample_s": 0.2, "margin_s": 0.3, "check_frames": 5, "min_background_ncc": 0.8}
    out = {
        name: check_candidates([(cand(20, 39), boxes)], fe, path, guard, MonitorParams())[0]
        for name, path in paths.items()
    }
    assert out["scenery"]["background_ncc"] > 0.9
    assert out["scenery"]["verdict"].startswith("static scenery")
    assert out["stopped"]["background_ncc"] < 0.5
    assert out["stopped"]["verdict"].startswith("review")
    assert out["stopped"]["background_frames"] >= 5 and len(out["stopped"]["frames_checked"]) == 5


def test_set_target_box_keeps_comments_and_other_shots():
    text = DEFAULT_CONFIG.read_text(encoding="utf-8")
    new = set_target_box(text, "shot01", (100.4, 50, 56, 24), frame=3)
    new = set_target_box(new, "shot01", (1, 2, 3, 4), frame=200, reinit=True)
    new = set_target_box(new, "shot01", (5, 6, 7, 8), frame=100, reinit=True)
    new = set_target_box(new, "shot01", (9, 9, 9, 9), frame=200, reinit=True)  # replaces
    old_lines, new_lines = text.splitlines(), new.splitlines()
    changed = [i for i, (a, b) in enumerate(zip(old_lines, new_lines, strict=True)) if a != b]
    assert len(changed) == 3  # init_frame, init_box, reinit_boxes of shot01 only
    assert all("#" in new_lines[i] for i in changed[1:])  # their comments survive
    shots, old = yaml.safe_load(new)["real_shots"], yaml.safe_load(text)["real_shots"]
    assert shots["shot01"]["init_frame"] == 3 and shots["shot01"]["init_box"] == [100, 50, 56, 24]
    assert shots["shot01"]["reinit_boxes"] == {100: [5, 6, 7, 8], 200: [9, 9, 9, 9]}
    assert {k: v for k, v in shots.items() if k != "shot01"} == {
        k: v for k, v in old.items() if k != "shot01"
    }
    with pytest.raises(KeyError):
        set_target_box(text, "no_such_shot", (1, 2, 3, 4))
    with pytest.raises(ValueError):
        set_target_box(text, "shot01", (1, 2, 3, 4), reinit=True)


def frames_under_cover(n=40, speed_px=8.0, x_start=40.0, cover=(150, 230), logo=False):
    """The car drives right under an opaque cover: a bush (textured) or a static logo (flat)."""
    bg = background(seed=4)
    rng = np.random.default_rng(5)
    bush = cv2.GaussianBlur(
        (rng.random((60, cover[1] - cover[0])) * 255).astype(np.uint8), (0, 0), 1.5
    )
    bush = cv2.merge([bush // 4, 60 + bush // 2, bush // 4])
    for i in range(n):
        img = bg.copy()
        draw_car(img, x_start + speed_px * i)
        if logo:
            img[100:140, cover[0] : cover[1]] = (250, 250, 250)
            img[112:128, cover[0] + 10 : cover[1] - 10] = (30, 30, 30)
        else:
            img[90:150, cover[0] : cover[1]] = bush
        yield i, i / FPS, img


def true_car_box(i, speed_px=8.0, x_start=40.0):
    return (x_start + speed_px * i, 110.0, 28.0, 14.0)


@pytest.mark.parametrize("logo", [False, True])
def test_front_end_measures_nothing_while_the_car_is_under_a_cover(logo):
    """Whatever CSRT does under the cover (fail, latch onto it, or slide along), no measurement
    is more than half a car length off the car while it is mostly visible, nothing is measured
    while it is hidden, and the track ends there (one loss)."""
    cfg = load_config()
    reg = cfg["registration"] | {"work_scale": 1.0, "max_corners": 400}
    gate = params(cfg["tracking"]["kalman"], 2000.0, 1.0)
    target = {"init_frame": 1, "init_box": true_car_box(1), "reinit_boxes": {}}
    if logo:
        target["overlay_boxes"] = [(150, 100, 80, 40)]
    fe = run_real_front_end(
        frames_under_cover(logo=logo), 40, FPS, target, reg, MonitorParams(), gate, progress=False
    )
    measured = np.flatnonzero(np.all(np.isfinite(fe["boxes"]), axis=1))
    assert len(measured) >= 8  # the approach is measured

    def covered(i):
        x = true_car_box(i)[0]
        return max(0.0, min(x + 28, 230) - max(x, 150)) / 28

    for i in measured:
        x, _, w, _ = fe["boxes"][i]
        tx, _, tw, _ = true_car_box(i)
        assert covered(i) > 0.5 or abs(x + w / 2 - tx - tw / 2) <= 14, i
    hidden = [i for i in range(40) if covered(i) == 1.0]
    assert not np.isin(hidden, measured).any() and len(fe["lost_frames"]) == 1
    if logo:
        assert fe["lost_reasons"][0] in ("on_overlay", "parked", "occluded", "csrt_fail")


def frames_through_cover(n=72, speed_px=4.0, x_start=20.0, cover=(110, 170), out=True):
    """25 fps: the car drives under a bush and (``out``) comes out again on the other side;
    otherwise it stays hidden and a car-coloured patch lies on the ground past the bush."""
    bg = background(seed=4)
    rng = np.random.default_rng(5)
    bush = cv2.GaussianBlur(
        (rng.random((60, cover[1] - cover[0])) * 255).astype(np.uint8), (0, 0), 1.5
    )
    bush = cv2.merge([bush // 4, 60 + bush // 2, bush // 4])
    if not out:
        draw_car(bg, 200, y=170)  # static decoy
    for i in range(n):
        img = bg.copy()
        x = x_start + speed_px * i
        if out or x < cover[0]:
            draw_car(img, x)
        img[90:150, cover[0] : cover[1]] = bush
        yield i, i / 25.0, img


@pytest.mark.parametrize("car_out", [True, False])
def test_front_end_reacquires_the_car_after_a_cover_and_counts_it(car_out):
    """With re-acquisition the track resumes by itself once the car is out of the bush (one
    counted resume, no reviewer re-init) and every measurement is on the car; without it, or
    when only static scenery is left to find, nothing is measured after the loss."""
    cfg = load_config()
    reg = cfg["registration"] | {"work_scale": 1.0, "max_corners": 400}
    gate = params(cfg["tracking"]["kalman"], 2000.0, 1.0)
    target = {"init_frame": 1, "init_box": (24.0, 110, 28, 14), "reinit_boxes": {}}

    def run(reacquire):
        return run_real_front_end(
            frames_through_cover(out=car_out),
            72,
            25.0,
            target,
            reg,
            MonitorParams(),
            gate,
            progress=False,
            reacquire=reacquire,
        )

    def centre_err(i, b):
        return abs(b[0] + b[2] / 2 - (20 + 4 * i + 14))

    fe = run(ReacquireParams.from_config(cfg["real"]["reacquire"]))
    measured = np.flatnonzero(np.all(np.isfinite(fe["boxes"]), axis=1))
    hidden = [i for i in range(72) if 110 <= 20 + 4 * i <= 170 - 28]
    assert not np.isin(hidden, measured).any() and fe["reinit"].sum() == 0
    lost = int(fe["lost_frames"][0])
    if car_out:
        assert fe["reacquired"].sum() == 1 and len(fe["reacquired_frames"]) == 1
        first, decided = int(fe["reacquired_frames"][0]), int(fe["reacquired_detected"][0])
        assert fe["reacquired"][first] and first < decided <= first + 6
        assert 20 + 4 * first + 14 >= 170  # most of the car is out of the bush
        after = measured[measured >= first]
        assert list(fe["lost_reasons"][1:]) == ["at_border"]  # then it drives out of the view
        end = int(fe["lost_frames"][1])
        assert end >= 66 and (fe["state"][first:end] == TRACKING).all()
        assert list(after) == list(range(first, end))
        assert all(centre_err(i, fe["boxes"][i]) <= 14 for i in after)
    else:
        assert fe["reacquired"].sum() == 0 and not (measured > lost).any()
    off = run(ReacquireParams(enabled=False))
    assert off["reacquired"].sum() == 0 and len(off["reacquired_frames"]) == 0
    m_off = np.flatnonzero(np.all(np.isfinite(off["boxes"]), axis=1))
    assert not (m_off > int(off["lost_frames"][0])).any()


# ---------------------------------------------------------------- segments and masks (task A-2)


def test_front_end_ends_the_track_at_a_cut_and_restarts_stage_a():
    # segments 0-12 and 16-39: frames 13-15 belong to no shot; a reviewer's box resumes at 18
    segs = [[0, 12], [16, 39]]
    fe = front_end(target={"segments": segs, "reinit_boxes": {18: (60 + 8 * 18, 110, 28, 14)}})
    st, seg = fe["state"], fe["shot_segment"]
    assert seg.tolist() == [0] * 13 + [-1] * 3 + [1] * 24
    assert list(fe["lost_reasons"])[:2] == ["shot_cut", "at_border"]
    assert int(fe["lost_frames"][0]) == 13
    assert (st[13:18] == WAITING).all() and st[18] == TRACKING and fe["reinit"][18]
    assert np.isnan(fe["H_C1"][13:16]).all()  # no registration outside the segments
    np.testing.assert_allclose(fe["H_C1"][16], np.eye(3))  # frame 16 is the new reference
    assert not np.isfinite(fe["boxes"][13:18]).any()
    assert np.isfinite(fe["boxes"][3:13]).all() and np.isfinite(fe["boxes"][18:25]).all()
    assert cut_frames(fe).tolist() == [i in (13, 14, 15, 16) for i in range(40)]
    assert [(s.start, s.stop) for s in segment_slices(fe)] == [(0, 13), (16, 40)]

    cfg = load_config()
    kcfg = cfg["tracking"]["kalman"] | {"max_gap_s": 10.0}  # a gap the filter would bridge
    res = condition_results(fe, kcfg, 1.0, dict.fromkeys(("C0", "C1", "C2", "C3"), 2000.0))
    for c, r in res.items():  # no Kalman segment spans the cut, no state outside the shots
        fseg = r["filter"].segment
        before, after = set(fseg[:13]) - {-1}, set(fseg[16:]) - {-1}
        assert before and after and not before & after, c
        assert (fseg[13:16] == -1).all() and np.isnan(r["x_s"][13:16]).all(), c
        assert np.nanmedian(r["speed_s"][18:]) == pytest.approx(8 * FPS, rel=0.1), c
    loc = local_results(
        fe, kcfg, 0.01, dict.fromkeys(("C0", "C1", "C2", "C3"), 1.0), cfg["real"]["local"]
    )
    for c, r in loc.items():
        fseg = r["filter"].segment
        assert not (set(fseg[:13]) - {-1}) & (set(fseg[16:]) - {-1}), c

    # one segment covering the run is exactly the run without segments
    whole = front_end(target={"segments": [[0, 39]]})
    plain = front_end()
    assert cut_frames(whole) is None
    for k in ("boxes", "H_C1", "H_C2", "H_C3", "state"):
        np.testing.assert_array_equal(whole[k], plain[k])


def test_front_end_masks_the_shot_overlay_out_of_stage_a(monkeypatch):
    import aerialrace.pipeline.real as R

    seen = []

    class Spy(R.ChainedRegistrar):
        def start(self, frame, mask=None):
            seen.append(mask)
            return super().start(frame, mask)

    monkeypatch.setattr(R, "ChainedRegistrar", Spy)
    spec = {"boxes": [[0, 0, 40, 30]], "status": "draft"}
    front_end(target={"overlay_mask": spec, "overlay_boxes": [[300, 200, 20, 40]]})
    m = seen[-1]
    assert m[10, 10] == 0 and m[220, 310] == 0  # the shot's mask and the overlay boxes
    assert m[100, 160] == 255
    front_end()
    assert seen[-1] is None or (seen[-1][10, 10] == 255)  # no mask: as before


def test_a_shot_can_override_monitor_and_reacquire_settings():
    from aerialrace.pipeline.real import shot_tracker_settings

    rc = load_config()["real"]
    mon, reacq = shot_tracker_settings(rc, {}, "shot01")
    assert mon == rc["monitor"] and reacq == rc["reacquire"]  # nothing set: the global values
    over = {"monitor": {"max_decel": 18.0}, "reacquire": {"min_size": 0.5}}
    mon, reacq = shot_tracker_settings(rc, over, "karting")
    assert mon["max_decel"] == 18.0 and reacq["min_size"] == 0.5
    assert {k: v for k, v in mon.items() if k != "max_decel"} == {
        k: v for k, v in rc["monitor"].items() if k != "max_decel"
    }
    with pytest.raises(ValueError, match="real_shots.karting.monitor: unknown setting"):
        shot_tracker_settings(rc, {"monitor": {"max_decell": 18.0}}, "karting")
