"""Optional training recipes and leave-one-video-out folds for the scene-region segmenter.

No PyTorch here, so it can be tested anywhere. scripts/train_region_seg.py uses these only when
asked (--loss weighted, --aug strong, --whole-frame P); its defaults keep the first model's
recipe. scripts/lovo_region_seg.py uses lovo_folds.

- class_weights: median-frequency balancing over the learnable classes of the TRAINING masks
  (w_c = median frequency / frequency of c, clipped), so rare classes such as pit and
  parking_paddock count more in the cross-entropy. Ignored pixels (uncertain, unlabelled) are
  not counted.
- strong_view: one crop with stronger geometry and colour than the first model's views: scale
  x0.5-2 (log-uniform), rotation +-15 degrees, horizontal flip, and brightness / contrast, hue,
  saturation, gamma, blur and grey jitter. Pixels rotated in from outside the frame are ignored
  (UNLABELLED in the mask, grey 114 in the image).
- whole_frame_view: the whole frame resized to the inference input (as segment_regions.py
  does), with flip and colour jitter, so training also sees full-frame context and layout.
- lovo_folds: each video held out alone, plus each same-venue group held out together. The
  inner-validation video (checkpoint selection only) is the next video after the held-out one
  in a fixed order that has every learnable class and is not at a held-out video's venue.
"""

from __future__ import annotations

import math
import random

import cv2
import numpy as np

from aerialrace import regions as R

PAD = 114


def class_weights(
    masks, classes=R.TRAIN_CLASSES, clip: tuple[float, float] = (0.2, 5.0)
) -> list[float]:
    """Median-frequency weights per learnable class from training masks (uint8 label maps).
    A class with no training pixels gets weight 1 (it never appears in the loss)."""
    counts = np.zeros(len(classes), np.float64)
    for m in masks:
        bc = np.bincount(np.asarray(m, np.uint8).ravel(), minlength=256)
        counts += [bc[c] for c in classes]
    present = counts > 0
    if not present.any():
        return [1.0] * len(classes)
    freq = counts / counts.sum()
    med = float(np.median(freq[present]))
    w = np.ones(len(classes))
    w[present] = np.clip(med / freq[present], *clip)
    return [round(float(v), 4) for v in w]


def colour_jitter(img: np.ndarray, rng: random.Random, strong: bool = False) -> np.ndarray:
    """strong=False is the first model's jitter (p 0.8: contrast x0.8-1.2, brightness +-20)."""
    if not strong:
        if rng.random() < 0.8:
            a, b = rng.uniform(0.8, 1.2), rng.uniform(-20, 20)
            img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        return img
    if rng.random() < 0.8:
        a, b = rng.uniform(0.6, 1.4), rng.uniform(-40, 40)
        img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    if rng.random() < 0.8:
        hsv = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-10, 10)) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.6, 1.4), 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.5:
        g = rng.uniform(0.7, 1.5)
        lut = np.clip(((np.arange(256) / 255.0) ** g) * 255, 0, 255).astype(np.uint8)
        img = cv2.LUT(np.ascontiguousarray(img), lut)
    if rng.random() < 0.2:
        img = cv2.GaussianBlur(np.ascontiguousarray(img), (0, 0), rng.uniform(0.5, 1.5))
    if rng.random() < 0.1:
        img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return img


def strong_view(
    img: np.ndarray,
    mask: np.ndarray,
    rng: random.Random,
    crop: int = 512,
    scale: tuple[float, float] = (0.5, 2.0),
    max_rot: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """A crop x crop view: scale, rotate about a random centre, flip, colour jitter."""
    s = math.exp(rng.uniform(math.log(scale[0]), math.log(scale[1])))
    angle = rng.uniform(-max_rot, max_rot)
    h, w = mask.shape[:2]
    half = crop / 2
    cx = rng.uniform(half, w * s - half) if w * s > crop else w * s / 2
    cy = rng.uniform(half, h * s - half) if h * s > crop else h * s / 2
    m = cv2.getRotationMatrix2D((cx / s, cy / s), angle, s)  # about the centre, in source px
    m[:, 2] += (half - cx / s, half - cy / s)  # centre -> middle of the crop
    img = cv2.warpAffine(img, m, (crop, crop), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(PAD, PAD, PAD))  # fmt: skip
    mask = cv2.warpAffine(mask, m, (crop, crop), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=R.UNLABELLED)  # fmt: skip
    if rng.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    return colour_jitter(np.ascontiguousarray(img), rng, strong=True), np.ascontiguousarray(mask)


def whole_frame_view(
    img: np.ndarray,
    mask: np.ndarray,
    rng: random.Random,
    size: tuple[int, int],
    strong: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """The whole frame resized to size (w, h), as at inference; flip and colour jitter."""
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    if rng.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    return colour_jitter(np.ascontiguousarray(img), rng, strong), np.ascontiguousarray(mask)


def lovo_folds(order: list[str], complete: set[str], same_venue: list[set[str]]) -> list[dict]:
    """Folds {name, test, inner_val, inner_train, refit_train}: inner_train (the fold's training
    videos minus inner_val) picks the iteration on inner_val; refit_train (every video not held
    out) is trained to that iteration and tested. order: every video key (fixed order); complete:
    videos whose reviewed masks contain every learnable class; same_venue: groups of videos
    probably filmed at one venue (each group is also held out together)."""
    tests = [[v] for v in order] + [[v for v in order if v in g] for g in same_venue]
    folds = []
    for test in tests:
        mates = set(test).union(*[g for g in same_venue if g & set(test)])
        start = max(order.index(v) for v in test)
        cands = [order[(start + k) % len(order)] for k in range(1, len(order))]
        inner = next((v for v in cands if v not in mates and v in complete), None)
        if inner is None:
            raise ValueError(f"no inner-validation video for held-out {test}")
        pool = [v for v in order if v not in test]
        inner_train = [v for v in pool if v != inner]
        folds.append({"name": "+".join(test), "test": test, "inner_val": inner,
                      "inner_train": inner_train, "refit_train": pool})  # fmt: skip
    return folds
