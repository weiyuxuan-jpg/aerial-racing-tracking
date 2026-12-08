"""New-video preparation (aerialrace.prepare, scripts/prepare_video.py) and config ``extends``."""

import importlib.util
import sys

import cv2
import numpy as np
import pytest
import yaml

from aerialrace import prepare as P
from aerialrace.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config, set_target_box
from aerialrace.video import H264Writer


def _script():
    spec = importlib.util.spec_from_file_location(
        "prepare_video", PROJECT_ROOT / "scripts" / "prepare_video.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses in the script look their module up here
    spec.loader.exec_module(mod)
    return mod


def _texture(h: int, w: int, seed: int = 0) -> np.ndarray:
    """A textured BGR scene with corners for the registration (smoothed noise plus blocks)."""
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.uniform(0, 255, (h, w)).astype(np.float32), (0, 0), 3)
    base = cv2.normalize(base, None, 40, 200, cv2.NORM_MINMAX)
    img = cv2.cvtColor(base.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for _ in range(300):
        x, y = rng.integers(0, w - 20), rng.integers(0, h - 20)
        c = tuple(int(v) for v in rng.integers(30, 230, 3))
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(4, 18)), int(y + 6)), c, -1)
    return img


# ---------------------------------------------------------------- config extends


def test_extends_merges_over_the_base_and_leaves_plain_configs_alone(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump({"a": 1, "real_shots": {"old": {"init_frame": 0}}}))
    child = tmp_path / "gen" / "child.yaml"
    child.parent.mkdir()
    child.write_text("extends: ../base.yaml\nreal_shots:\n  new:\n    init_frame: 5\n")
    cfg = load_config(child)
    assert cfg["a"] == 1 and "extends" not in cfg
    assert cfg["real_shots"] == {"old": {"init_frame": 0}, "new": {"init_frame": 5}}
    assert load_config(base) == {"a": 1, "real_shots": {"old": {"init_frame": 0}}}
    default = load_config()  # configs/default.yaml has no extends: read as before
    assert default == yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))


def test_extends_cycle_is_refused(tmp_path):
    a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    a.write_text("extends: b.yaml\n")
    b.write_text("extends: a.yaml\n")
    with pytest.raises(ValueError, match="nested too deep"):
        load_config(a)


# ---------------------------------------------------------------- picture changes


def test_cuts_and_repeated_frames():
    diff = np.full(100, 3.0)
    diff[0] = np.nan
    diff[10:20] = 0.05  # repeated captures
    diff[60] = 60.0  # a cut
    corr = np.full(100, 0.99)
    corr[60] = 0.2
    scan = P.Scan(None, diff, corr, [], [])
    ch = P.picture_changes(scan)
    assert ch["repeated_fraction"] == pytest.approx(10 / 99, abs=1e-3)
    assert [c["frame"] for c in ch["cuts"]] == [60] and ch["cuts"][0]["confidence"] == "high"
    assert P.segments(100, [60]) == [(0, 59), (60, 99)]
    s = P.sample_frames(P.segments(100, [60]), 4, 7)
    assert s and all(7 <= f <= 59 or 67 <= f <= 99 for f in s)


def test_a_slow_drone_pan_is_not_repeated():
    diff = np.full(50, 0.35)  # shot01: the slowest frames still change by >= 0.29
    diff[0] = np.nan
    ch = P.picture_changes(P.Scan(None, diff, np.full(50, 0.99), [], []))
    assert ch["repeated_fraction"] == 0.0


# ---------------------------------------------------------------- overlays


def _logo(img, alpha=0.6):
    over = img.copy()
    cv2.putText(over, "TV1", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)
    return cv2.addWeighted(over, alpha, img, 1 - alpha, 0)


def test_overlay_found_on_a_moving_picture_and_not_trusted_on_a_still_one():
    scene = _texture(400, 900)
    moving = [_logo(scene[:, 20 * k : 20 * k + 480].copy()) for k in range(12)]
    ov, _ = P.overlay_candidates(moving, (480, 400))
    assert ov, "the semi-transparent logo should be found"
    x, y, w, h = ov[0].box
    assert x < 40 and y < 30 and x + w > 80 and ov[0].confidence > 0.8
    still = [_logo(scene[:, :480].copy()) for _ in range(12)]
    ov_still, std = P.overlay_candidates(still, (480, 400))
    assert std < 1 and all(o.confidence < 0.1 for o in ov_still)


def test_overlay_mask_clamps_boxes_that_start_outside():
    m = P.overlay_mask((100, 200), [(-30, -10, 60, 40)])
    assert m[0, 0] == 0 and m[20, 25] == 0 and m[0, 199] == 255 and m[50, 50] == 255


# ---------------------------------------------------------------- moving-object candidates


@pytest.fixture(scope="module")
def panning_video(tmp_path_factory):
    """Camera pans right 4 px/frame over a textured scene; a red car drives left 6 px/frame."""
    path = tmp_path_factory.mktemp("prep") / "pan.mp4"
    scene = _texture(360, 1400, seed=3)
    car = []
    with H264Writer(path, 25, crf=16) as w:
        for k in range(30):
            x0 = 4 * k
            img = scene[:, x0 : x0 + 640].copy()
            cx = 520 - 10 * k  # on screen: 6 px/frame own motion + 4 px/frame pan
            cv2.rectangle(img, (cx, 200), (cx + 40, 218), (40, 40, 220), -1)
            car.append((cx, 200, 40, 18))
            w.write(img)
    return path, car


def test_moving_object_found_and_persistent(panning_video):
    path, car = panning_video
    cfg = load_config()
    reg = cfg["registration"] | {"work_scale": 1.0}
    s = P.analyse_sample(path, 20, reg, [], gap=3, work_width=640)
    assert s.pairs and all(p["fit_ok"] for p in s.pairs)
    assert np.median([p["shift_px_per_frame"] for p in s.pairs]) == pytest.approx(4, abs=1)
    best = s.candidates[0]
    cx, cy = best.box[0] + best.box[2] / 2, best.box[1] + best.box[3] / 2
    gx, gy, gw, gh = car[20]
    assert abs(cx - (gx + gw / 2)) < 25 and abs(cy - (gy + gh / 2)) < 15
    assert best.persistent and best.speed_px_per_frame == pytest.approx(6, abs=3)


def test_suggestions_prefer_persistent_candidates_and_skip_overlaps():
    a = P.MotionCandidate(10, (0, 0, 10, 10), 2.0, True, 5.0, 10.0)
    b = P.MotionCandidate(10, (2, 2, 10, 10), 1.9, True, 5.0, 10.0)  # overlaps a
    c = P.MotionCandidate(10, (50, 50, 10, 10), 1.5, True, 5.0, 10.0)
    early = P.SampleResult(5, [P.MotionCandidate(5, (0, 0, 9, 9), 3.0, False, None, 9.0)], [])
    frame, targets = P.suggest_targets([early, P.SampleResult(10, [a, b, c], [])])
    assert frame == 10 and targets == [a, c]
    assert P.suggest_targets([P.SampleResult(3, [], [])]) == (None, [])
    assert (
        P.suggest_reference({"zoom_per_frame_median": 0.01, "rotation_deg_per_frame_median": 0})[0]
        == "local"
    )
    assert (
        P.suggest_reference(
            {"zoom_per_frame_median": 0.001, "rotation_deg_per_frame_median": 0.05}
        )[0]
        == "frame0"
    )


# ---------------------------------------------------------------- config draft


def test_draft_loads_keeps_existing_shots_and_takes_pick_box_edits(tmp_path):
    mod = _script()
    t = [P.MotionCandidate(40, (100.4, 50.2, 60, 30), 2.4, True, 6.0, 42.0)]
    ov = [
        P.OverlayCandidate((10, 10, 200, 60), 0.97, 0.97, 1.0),
        P.OverlayCandidate((5, 5, 9, 9), 0.5, 0.5, 1.0),
    ]
    reg = {"pairs": 4, "valid_fraction": 1.0, "inlier_ratio_median": 0.9, "rms_px_median": 1.2}
    text = mod.config_text(
        "newclip",
        DEFAULT_CONFIG.as_posix(),
        "data/raw/x.mp4",
        40,
        t,
        ov,
        ("local", "fast zoom"),
        reg,
        "now",
        "outputs/prepare/newclip/report.md",
    )
    path = tmp_path / "newclip.yaml"
    path.write_text(text)
    cfg = load_config(path)
    shot = cfg["real_shots"]["newclip_t1"]
    assert "shot01" in cfg["real_shots"]  # base entries kept
    assert shot["init_frame"] == 40 and shot["init_box"] == [100, 50, 60, 30]
    assert shot["overlay_boxes"] == [[10, 10, 200, 60]]  # only confident overlays
    assert shot["approx_px_per_m"] is None and shot["car_size_m"] is None
    assert shot["reference"] == "local" and shot["reinit_boxes"] == {}
    edited = set_target_box(text, "newclip_t1", (110, 55, 50, 25), frame=42)  # pick_box --write
    path.write_text(edited)
    shot = load_config(path)["real_shots"]["newclip_t1"]
    assert shot["init_box"] == [110, 55, 50, 25] and shot["init_frame"] == 42


def test_draft_without_candidates_has_an_empty_box_to_draw(tmp_path):
    mod = _script()
    text = mod.config_text(
        "empty",
        DEFAULT_CONFIG.as_posix(),
        "v.mp4",
        12,
        [],
        [],
        ("frame0", "small motion"),
        {},
        "now",
        "r.md",
    )
    (tmp_path / "e.yaml").write_text(text)
    shot = load_config(tmp_path / "e.yaml")["real_shots"]["empty_t1"]
    assert shot["init_box"] is None and shot["init_frame"] == 12
    assert "car_length_px" not in shot


def test_shot_names():
    mod = _script()
    from pathlib import Path

    assert mod.shot_name(Path("My Clip-2.mp4"), None) == "my_clip_2"
    assert mod.shot_name(Path("x.mp4"), "9lives") == "shot_9lives"
