"""Smoke tests: environment, config and video I/O. Real-clip tests skip when footage is absent."""

import cv2
import numpy as np
import pytest

from aerialrace.config import load_config, resolve
from aerialrace.video import iter_frames, probe

CLIP = resolve(load_config()["video"]["path"])


def test_config_has_proposal_values():
    rule = load_config()["stop_rule"]
    assert (rule["alpha"], rule["beta"], rule["dwell_s"]) == (0.1, 0.3, 1.0)


def test_csrt_available():
    assert hasattr(cv2, "TrackerCSRT"), "install opencv-contrib-python, not opencv-python"


def test_video_roundtrip(tmp_path):
    path = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 48))
    for i in range(10):
        writer.write(np.full((48, 64, 3), i * 20, np.uint8))
    writer.release()

    info = probe(path)
    assert (info.width, info.height, info.frame_count) == (64, 48, 10)
    frames = list(iter_frames(path, step=2))
    assert [i for i, _, _ in frames] == [0, 2, 4, 6, 8]
    assert frames[1][1] == pytest.approx(2 / 25.0, abs=1e-3)


def test_klt_ransac_recovers_known_shift():
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur((rng.random((240, 320)) * 255).astype(np.uint8), (0, 0), 2)
    H_true = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0], [0.0, 0.0, 1.0]])
    warped = cv2.warpPerspective(img, H_true, (320, 240))

    p0 = cv2.goodFeaturesToTrack(img, 300, 0.01, 7)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(img, warped, p0, None)
    good = st.ravel() == 1
    H, _ = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, 1.0)
    np.testing.assert_allclose(H / H[2, 2], H_true, atol=0.05)


@pytest.mark.skipif(not CLIP.exists(), reason="pilot clip not available locally")
def test_pilot_clip_readable():
    info = probe(CLIP)
    assert info.fps > 0 and info.frame_count > 0
    _, t, frame = next(iter_frames(CLIP))
    assert frame.shape == (info.height, info.width, 3) and t == pytest.approx(0.0, abs=1e-3)
