"""Overlay mask drafts (task A-2): static screen patches on a camera-compensated moving scene."""

import cv2
import numpy as np
import pytest

from aerialrace.overlay_draft import DraftParams, compare_masks, draft_overlays, plan_pairs
from aerialrace.video import H264Writer

FPS = 25.0
W, H = 480, 270
LOGO = (24, 20, 120, 48)  # x, y, w, h


def texture(w: int, h: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur((rng.random((h, w)) * 255).astype(np.uint8), (0, 0), 2.0)
    return cv2.cvtColor(cv2.equalizeHist(img), cv2.COLOR_GRAY2BGR)


def logo() -> np.ndarray:
    x, y, w, h = LOGO
    img = np.full((h, w, 3), 30, np.uint8)
    cv2.putText(img, "LOGO 3", (4, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
    cv2.rectangle(img, (1, 1), (w - 2, h - 2), (200, 200, 200), 2)
    return img


def video(path, n=100, pan_px=4.0, overlay=True, alpha=1.0):
    """A pan over a textured scene (``pan_px`` per frame), with a static logo on top."""
    scene = texture(W + int(pan_px * n) + 8, H, 3)
    x, y, w, h = LOGO
    with H264Writer(path, FPS) as out:
        for i in range(n):
            x0 = int(round(pan_px * i))
            frame = scene[:, x0 : x0 + W].copy()
            if overlay:
                patch = frame[y : y + h, x : x + w].astype(float)
                blend = alpha * logo() + (1 - alpha) * patch
                frame[y : y + h, x : x + w] = blend.astype(np.uint8)
            out.write(frame)
    return path


P = DraftParams(work_width=W)


@pytest.mark.parametrize("alpha", [1.0, 0.6])  # 0.6: semi-transparent, the scene shows through
def test_a_static_logo_on_a_pan_is_drafted_and_nothing_else(tmp_path, alpha):
    d = draft_overlays(video(tmp_path / "v.mp4", alpha=alpha), [(0, 99)], FPS, P)
    acc = [r for r in d.regions if r.accepted]
    assert len(acc) == 1, d.regions
    x, y, w, h = acc[0].box
    lx, ly, lw, lh = LOGO
    # the drafted box holds the logo (padded) and not much more
    assert x <= lx and y <= ly and x + w >= lx + lw - 12 and y + h >= ly + lh - 12
    assert w * h < 2.5 * lw * lh
    assert acc[0].overlay_share > 0.95 and acc[0].persistent
    assert d.checked_fraction > 0.5
    m = d.mask()
    assert m.shape == (H, W) and m[ly + lh // 2, lx + lw // 2] == 0 and m[200, 300] == 255


def test_no_overlay_drafts_nothing_and_a_still_camera_gives_no_evidence(tmp_path):
    d = draft_overlays(video(tmp_path / "pan.mp4", overlay=False), [(0, 99)], FPS, P)
    assert not [r for r in d.regions if r.accepted] and d.checked_fraction > 0.5
    still = draft_overlays(video(tmp_path / "still.mp4", pan_px=0.0), [(0, 99)], FPS, P)
    # nothing moved, so nothing can be told from the scene: no evidence, no draft
    assert still.checked_fraction == 0 and not still.regions
    assert (still.mask() == 255).all()


def test_pairs_stay_inside_their_segment():
    p = DraftParams(anchors_per_s=4, gaps_s=(0.2, 1.0))
    pairs = plan_pairs([(0, 49), (60, 140)], FPS, p)
    for _, a, b in pairs:
        assert (0 <= a < b <= 49) or (60 <= a < b <= 140)
    windows = {k for k, a, _ in pairs if a >= 60}
    assert windows and not windows & {k for k, a, _ in pairs if a < 60}  # windows split too


def test_compare_masks():
    a = np.full((10, 10), 255, np.uint8)
    b = a.copy()
    a[0:2, :] = 0  # 20 px
    b[0:4, :] = 0  # 40 px
    assert compare_masks(a, b) == {"iou": 0.5, "reference_covered": 0.5,
                                   "draft_inside_reference": 1.0}  # fmt: skip
    empty = np.full((10, 10), 255, np.uint8)
    assert compare_masks(empty, empty)["iou"] is None
