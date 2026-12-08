"""Local reference (each frame its own reference): steps from a chain, zoom at a point, the
car-size track, the re-based Kalman filter, local speeds and stops under a zooming, rotating
camera; adaptive C2 keyframes; per-shot config overrides."""

import math

import cv2
import numpy as np
import pytest

from aerialrace.config import deep_merge, load_config
from aerialrace.events.stop_rule import StopRuleParams
from aerialrace.pipeline.real import (
    local_kalman,
    local_results,
    stop_candidates,
    trajectory_local,
)
from aerialrace.reference.local import (
    SizeParams,
    in_car_sizes,
    local_raw_speed,
    size_track,
    sound_steps,
    step_homographies,
    zoom_at,
)
from aerialrace.registration.chains import ChainedRegistrar, keyframe_due
from aerialrace.registration.homography import apply, corner_error, jacobian, local_scale
from aerialrace.tracking.kalman import GATED, KalmanParams, kalman_filter, rts_smooth

FPS = 25.0
SIZE = (1280, 720)


def similarity(scale: float, angle_deg: float, tx: float, ty: float) -> np.ndarray:
    a = math.radians(angle_deg)
    c, s = scale * math.cos(a), scale * math.sin(a)
    return np.array([[c, -s, tx], [s, c, ty], [0, 0, 1.0]])


def camera_path(n: int, zoom: float = 0.98, rot_deg: float = 1.0, pan=(6.0, -3.0)):
    """World -> frame t: zooming out 2 %/frame, rotating 1 deg/frame, panning, about the frame
    centre (the solberg_crash orbit, roughly)."""
    cx, cy = SIZE[0] / 2, SIZE[1] / 2
    G = []
    for i in range(n):
        T = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1.0]])
        R = similarity(zoom**i, rot_deg * i, 0, 0)
        Tw = np.array([[1, 0, -cx - pan[0] * i], [0, 1, -cy - pan[1] * i], [0, 0, 1.0]])
        G.append(T @ R @ Tw)
    return np.array(G)


def chain_from(G: np.ndarray) -> np.ndarray:
    """H_{0<-t} for a world -> frame path G_t."""
    return np.array([G[0] @ np.linalg.inv(g) for g in G])


# ---------------------------------------------------------------- geometry


def test_jacobian_matches_finite_differences_and_local_scale_sees_perspective():
    H = np.array([[1.02, 0.03, 5.0], [-0.01, 0.99, -3.0], [4e-5, 7e-5, 1.0]])
    p, e = np.array([900.0, 400.0]), 1e-3
    num = np.stack(
        [(apply(H, p + d)[0] - apply(H, p - d)[0]) / (2 * e) for d in (np.r_[e, 0], np.r_[0, e])],
        axis=1,
    )
    np.testing.assert_allclose(jacobian(H, p), num, rtol=1e-6)
    assert local_scale(similarity(1.7, 30, 5, 5), (123, 456)) == pytest.approx(1.7)
    # perspective terms: the zoom differs across the image (describe()'s scale is at the origin)
    assert local_scale(H, (0, 0)) > 1.0 > local_scale(H, (1200, 700))


def test_step_homographies_recover_steps_from_a_degenerate_chain():
    G = camera_path(120)  # 0.98^120 = 0.09: the chain into frame 0 zooms 11x, turns 120 deg
    steps = step_homographies(chain_from(G))
    assert np.isnan(steps[0]).all()
    for i in (1, 60, 119):
        true = G[i] @ np.linalg.inv(G[i - 1])
        assert corner_error(steps[i], true / true[2, 2], SIZE) < 1e-6
    H = chain_from(G)
    H[50] = np.nan
    s = step_homographies(H)
    assert np.isnan(s[50]).all() and np.isnan(s[51]).all() and np.isfinite(s[52]).all()


def test_sound_steps_and_zoom_at():
    steps = step_homographies(chain_from(camera_path(10)))
    ratio = np.array([np.nan, 0.9, 0.3, 0.9, np.nan, 0.9, 0.9, 0.9, 0.9, 0.9])
    s = sound_steps(steps, ratio, 0.5)
    assert np.isnan(s[2]).all() and np.isnan(s[4]).all() and np.isfinite(s[3]).all()
    z = zoom_at(s, np.tile([300.0, 200.0], (10, 1)))
    assert np.isnan(z[[0, 2, 4]]).all()
    np.testing.assert_allclose(z[[1, 3, 5]], math.log(0.98), atol=1e-9)


def test_in_car_sizes_is_consistent_with_pixel_steps():
    steps = step_homographies(chain_from(camera_path(5)))
    size = np.array([50.0, 49.0, 48.0, 47.5, 46.0])
    su = in_car_sizes(steps, size)
    p = np.array([700.0, 300.0])
    for i in range(1, 5):
        np.testing.assert_allclose(
            apply(su[i], p / size[i - 1])[0], apply(steps[i], p)[0] / size[i]
        )


# ---------------------------------------------------------------- car size


def test_size_track_follows_the_zoom_between_noisy_boxes():
    n = 100
    true = 80.0 * 0.98 ** np.arange(n)
    rng = np.random.default_rng(0)
    obs = true * np.exp(rng.normal(0, 0.2, n))
    std = np.full(n, 0.25)
    obs[0], std[0] = true[0], 0.05  # the reviewer's init box
    size, sd = size_track(np.r_[np.nan, np.full(n - 1, math.log(0.98))], obs, std, SizeParams())
    assert np.max(np.abs(np.log(size / true))) < 0.08
    assert np.all(sd > 0)


def test_size_track_removes_a_biased_zoom_between_reviewer_boxes():
    # the registration says -1 %/frame, but the car's size stays 50 px (solberg_crash, 40-148)
    n = 110
    obs, std = np.full(n, np.nan), np.full(n, 0.25)
    obs[0] = obs[-1] = 50.0
    std[0] = std[-1] = 0.05
    lz = np.r_[np.nan, np.full(n - 1, math.log(0.99))]
    with_bias, _ = size_track(lz, obs, std, SizeParams())
    no_bias, _ = size_track(lz, obs, std, SizeParams(bias_std=1e-9, bias_drift_std=1e-9))
    assert np.max(np.abs(np.log(with_bias / 50.0))) < 0.02
    # without the bias state the drift is split between the two reviewer boxes: 59 -> 42 px
    assert np.max(np.abs(np.log(no_bias / 50.0))) > 0.15


def test_size_track_without_boxes_and_across_gaps():
    nan = np.full(5, np.nan)
    size, sd = size_track(nan, nan, np.full(5, 0.25), SizeParams())
    assert np.isnan(size).all() and np.isnan(sd).all()
    obs = np.array([np.nan, 40.0, np.nan, np.nan, np.nan, 40.0])
    lz = np.array([np.nan, np.nan, 0.0, np.nan, 0.0, 0.0])
    size, sd = size_track(lz, obs, np.full(6, 0.05), SizeParams())
    assert np.isnan(size[0]) and np.all(np.isfinite(size[1:]))
    assert sd[3] > sd[1]  # the unknown step widens the uncertainty


# ---------------------------------------------------------------- local filter and speeds


def scene(n=150, stop=None, zoom=0.98, rot_deg=1.0):
    """A car (square, 4 world px/frame along +x) seen by the orbiting, zooming camera. ``stop``
    (t0, t1): the car decelerates to rest at t0 and stays there until t1."""
    t = np.arange(n) / FPS
    G = camera_path(n, zoom, rot_deg)
    v = np.full(n, 100.0)  # world px / s
    if stop:
        t0, t1 = stop
        v = np.where(t < t0 - 0.6, 100.0, np.clip((t0 - t) / 0.6, 0, 1) * 100.0)
        v[t > t1] = np.clip((t[t > t1] - t1) / 0.6, 0, 1) * 100.0
    x = np.cumsum(np.r_[0, v[:-1]] / FPS)
    world = np.stack([SIZE[0] / 2 - 150 + x, np.full(n, SIZE[1] / 2 + 20)], axis=1)
    side = 25.0  # world px: the car's size
    centres = np.array([apply(G[i], world[i])[0] for i in range(n)])
    sizes = side * zoom ** np.arange(n)
    boxes = np.column_stack([centres - sizes[:, None] / 2, sizes, sizes])
    return t, G, boxes, v / side  # true speed in car sizes / s


def fake_front_end(t, G, boxes, reinit_at=()) -> dict:
    n = len(t)
    H = chain_from(G)
    reinit = np.zeros(n, bool)
    reinit[list(reinit_at)] = True
    return {
        "t": t,
        "fps": FPS,
        "frame_size": np.array(SIZE),
        "boxes": boxes,
        "naive_boxes": boxes,
        "csrt_boxes": boxes,
        "reinit": reinit,
        "init_frame": 0,
        "H_C1": H,
        "H_C2": H,
        "q_c1_inlier_ratio": np.r_[np.nan, np.full(n - 1, 0.95)],
    }


LCFG = {"min_step_inlier_ratio": 0.5, "init_speed_std_cs_s": 6.6, "size": {}}
KCFG = load_config()["tracking"]["kalman"]


def test_local_raw_speed_is_the_car_speed_in_car_sizes():
    t, G, boxes, truth = scene(60)
    steps = step_homographies(chain_from(G))
    g = boxes[:, :2] + boxes[:, 2:] / 2
    v = local_raw_speed(t, g, steps, boxes[:, 2])
    np.testing.assert_allclose(v[1:-1], truth[1:-1], rtol=1e-6)
    assert np.isfinite(v[0]) and np.isfinite(v[-1])  # one-sided at the ends


def test_rebased_kalman_tracks_speed_under_zoom_and_rotation():
    t, G, boxes, truth = scene(150)
    steps = step_homographies(chain_from(G))
    size = boxes[:, 2]
    rng = np.random.default_rng(3)
    g = boxes[:, :2] + boxes[:, 2:] / 2
    z = g / size[:, None] + rng.normal(0, 0.02, g.shape)  # car sizes, frame t's axes
    p = KalmanParams(q=5.0, r=0.02**2, init_speed_std=10.0)
    f = kalman_filter(t, z, p, steps=in_car_sizes(steps, size))
    xs = rts_smooth(f, p.q)
    speed = np.hypot(xs[:, 2], xs[:, 3])
    assert not np.any(f.status == GATED) and len(np.unique(f.segment)) == 1
    assert np.sqrt(np.mean((speed[10:-10] - truth[10:-10]) ** 2)) < 0.2  # truth 4 car sizes/s
    # without re-basing the same measurements look like a car turning and accelerating
    f0 = kalman_filter(t, z, p)
    v0 = np.hypot(*rts_smooth(f0, p.q)[:, 2:].T)
    assert np.sqrt(np.nanmean((v0[10:-10] - truth[10:-10]) ** 2)) > 1.0


def test_rebased_kalman_splits_at_an_unsound_step():
    t, G, boxes, _ = scene(40)
    steps = in_car_sizes(step_homographies(chain_from(G)), boxes[:, 2])
    steps[20] = np.nan
    z = (boxes[:, :2] + boxes[:, 2:] / 2) / boxes[:, 2:3]
    f = kalman_filter(t, z, KalmanParams(q=5.0, r=1e-4, init_speed_std=10.0), steps=steps)
    assert f.segment[19] != f.segment[20] and f.status[20] == 1  # INIT: a new segment


def test_local_results_see_a_stop_while_the_camera_keeps_zooming():
    t, G, boxes, truth = scene(150, stop=(2.0, 4.0))
    fe = fake_front_end(t, G, boxes)
    tuning = {"r_px2": {"auto": 1.0}, "q": {f"auto/{c}": {"q": 3e4} for c in ("C0", "C1", "C2")}}
    tuning["q"]["auto/C3"] = {"q": 3e4}
    r, qs = local_kalman(tuning, 45.5)
    res = local_results(fe, KCFG, r, qs, LCFG)
    c1, c0 = res["C1"], res["C0"]
    moving, stopped = t < 1.2, (t > 2.3) & (t < 3.8)
    assert np.median(c1["speed_s"][moving]) == pytest.approx(4.0, rel=0.05)
    assert np.max(c1["speed_s"][stopped]) < 0.15
    # no compensation: the image moves although the car stands still
    assert np.median(c0["speed_s"][stopped]) > 1.0
    np.testing.assert_allclose(c1["size_px"], boxes[:, 2], rtol=1e-3)
    df = trajectory_local(t, c1, car_size_m=2.7)
    assert {"speed_s_cs_s", "speed_s_ms", "size_px", "gx_px"} <= set(df.columns)
    cands = stop_candidates(df, StopRuleParams())["smoothed"]
    assert len(cands) == 1 and 1.8 < cands[0].start_s < 2.6 and 3.6 < cands[0].end_s < 4.6


def test_a_reviewer_reinit_is_a_correction_not_motion():
    # the tracker's box creeps 0.12 car sizes off the stopped car; a reviewer re-init at frame 80
    # puts it back, a jump small enough to pass the gate (as on solberg_crash frame 290)
    t, G, boxes, truth = scene(150, stop=(2.0, 4.5))
    drift = boxes.copy()
    drift[40:80, 0] -= 0.12 * boxes[40:80, 2] * np.linspace(0, 1, 40)
    tuning = {"r_px2": {"auto": 1.0}, "q": {f"auto/C{c}": {"q": 3e4} for c in range(4)}}
    r, qs = local_kalman(tuning, 45.5)
    stopped = (t > 3.0) & (t < 4.0)  # frames 75-100, around the re-init
    peak = {}
    for restart in (True, False):
        fe = fake_front_end(t, G, drift, reinit_at=[80])
        res = local_results(fe, KCFG, r, qs, LCFG | {"restart_at_reinit": restart})["C1"]
        peak[restart] = np.nanmax(res["speed_s"][stopped])
        if restart:
            assert res["filter"].status[80] == 1  # INIT: a new segment at the re-init
    assert peak[True] < 0.15 and peak[False] > 0.8  # the jump read as motion: ~10 km/h


def test_local_kalman_divides_by_the_synthetic_car_size():
    s2 = 45.5**2
    tuning = {"r_px2": {"auto": s2}, "q": {f"auto/C{c}": {"q": s2 * (c + 1)} for c in range(4)}}
    r, q = local_kalman(tuning, 45.5, {"C0": "C2"})
    assert r == pytest.approx(1.0) and q["C1"] == pytest.approx(2.0)
    assert q["C0"] == q["C2"] == pytest.approx(3.0)  # C0 takes C2's tuned q


# ---------------------------------------------------------------- adaptive keyframes


def test_keyframe_due_checks_zoom_rotation_and_overlap():
    size = (1000, 600)
    assert keyframe_due(similarity(1.05, 2, 0, 0), size, 0.9, 0.1, 5.0, 0.8) == ""
    assert keyframe_due(similarity(0.85, 0, 0, 0), size, 0.9, 0.1, 5.0, 0.8) == "zoom"
    assert keyframe_due(similarity(1.0, -7, 0, 0), size, 0.9, 0.1, 5.0, 0.8) == "rotation"
    assert keyframe_due(np.eye(3), size, 0.5, 0.1, 5.0, 0.8) == "overlap"
    assert keyframe_due(similarity(0.5, 30, 0, 0), size, 0.1) == ""  # checks off


def test_adaptive_keyframes_follow_a_fast_zoom():
    rng = np.random.default_rng(0)
    canvas = cv2.GaussianBlur((rng.random((900, 1300)) * 255).astype(np.uint8), (0, 0), 2.0)
    canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    W, H = 480, 360

    def cam(i):  # zooming in 3 %/frame on the canvas centre, turning 0.5 deg/frame
        T = np.array([[1, 0, W / 2], [0, 1, H / 2], [0, 0, 1.0]])
        return (
            T
            @ similarity(0.6 * 1.03**i, 0.5 * i, 0, 0)
            @ np.array([[1, 0, -650], [0, 1, -450], [0, 0, 1.0]])
        )

    frames = [cv2.warpPerspective(canvas, cam(i), (W, H)) for i in range(20)]
    reg = load_config()["registration"] | {"work_scale": 1.0, "keyframe_interval_s": 10.0}
    fixed, adaptive = (
        ChainedRegistrar(reg, 10.0),
        ChainedRegistrar(reg | {"keyframe_max_zoom": 0.1, "keyframe_max_rotation_deg": 5.0}, 10),
    )
    reasons, worst = [], 0.0
    for i, f in enumerate(frames):
        a = fixed.start(f) if i == 0 else fixed.step(f)
        b = adaptive.start(f) if i == 0 else adaptive.step(f)
        assert not a.is_keyframe or i == 0  # 20 frames < the 10 s interval
        if i and b.is_keyframe:
            reasons.append(b.key_reason)
        true = cam(0) @ np.linalg.inv(cam(i))
        worst = max(worst, corner_error(b.H["C2"], true / true[2, 2], (W, H)))
    assert reasons and set(reasons) <= {"zoom", "rotation"}
    assert 3 <= len(reasons) <= 8  # 1.03^k > 1.1 every ~3-4 frames
    assert worst < 2.0


# ---------------------------------------------------------------- config


def test_deep_merge_overrides_nested_keys_only():
    base = {"a": 1, "direct": {"max_rms_px": 2.0, "min_inliers": 100}, "grid": [8, 6]}
    out = deep_merge(base, {"direct": {"max_rms_px": 3.0}, "keyframe_max_zoom": 0.1})
    assert out == {
        "a": 1,
        "direct": {"max_rms_px": 3.0, "min_inliers": 100},
        "grid": [8, 6],
        "keyframe_max_zoom": 0.1,
    }
    assert base["direct"]["max_rms_px"] == 2.0  # not modified in place
    assert deep_merge(base, None) == base


def test_default_config_selects_the_reference_per_shot():
    cfg = load_config()
    shots = cfg["real_shots"]
    assert shots["solberg_crash"]["reference"] == "local"
    assert all(
        s.get("reference", "frame0") == "frame0" for k, s in shots.items() if k != "solberg_crash"
    )
    reg = deep_merge(cfg["registration"], shots["solberg_crash"]["registration"])
    assert reg["direct"]["max_rms_px"] == 3.0 and reg["direct"]["min_inliers"] == 100
    assert cfg["registration"].get("keyframe_max_zoom") is None  # off unless a shot sets it
