"""aerialrace.augment: rotated training views keep their boxes on the car."""

import numpy as np
import pytest

from aerialrace.augment import PAD, rot90, rotate


def _scene():
    img = np.zeros((60, 100, 3), np.uint8)
    img[10:20, 30:70] = 255  # a 40 x 10 "car"
    return img, np.array([[30.0, 10.0, 40.0, 10.0]])


@pytest.mark.parametrize("k", [0, 1, 2, 3, 4])
def test_rot90_moves_the_box_with_the_pixels(k):
    img, boxes = _scene()
    out, b = rot90(img, boxes, k)
    x, y, w, h = b[0].astype(int)
    patch = out[y : y + h, x : x + w, 0]
    assert patch.size and (patch == 255).all()
    assert (out[..., 0] == 255).sum() == 400  # nothing lost
    assert out.shape[:2] == ((60, 100) if k % 2 == 0 else (100, 60))


def test_rotate_grows_the_canvas_and_boxes_cover_the_car():
    img, boxes = _scene()
    out, b = rotate(img, boxes, 15.0)
    assert out.shape[0] > 60 and out.shape[1] > 100
    x, y, w, h = b[0]
    ys, xs = np.nonzero(out[..., 0] > 200)
    assert (
        xs.min() >= x - 1 and xs.max() <= x + w + 1 and ys.min() >= y - 1 and ys.max() <= y + h + 1
    )
    assert out[0, 0, 0] == PAD  # new corners are letterbox grey
    same, b0 = rotate(img, boxes, 0.0)
    assert same.shape == img.shape and b0[0] == pytest.approx(boxes[0])
    empty, eb = rotate(img, np.zeros((0, 4)), 30.0)
    assert eb.shape == (0, 4)
