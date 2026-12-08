"""Static occluders on the track plane: an opaque bridge deck or a soft tree shadow (RQ4).

An occluder is a band that follows the target's centre line between two arc lengths (``arc_px``)
or between the positions of the target's ground point at two times (``time_s``), and extends
``half_width_px`` to either side. It is static, so it belongs to the planar world and the true
homographies stay exact. Cars drive under it: a ``bridge`` hides them (its deck is drawn over
them), a ``shadow`` darkens them.

Rendering uses a transmission map tau (how much of a car's appearance shows through, 0 under a
bridge, 1 - strength under a shadow): frame = baked + (with_cars - ground) * tau, where baked is
the ground with every occluder applied. Ground truth is the fraction of the car body (sprite
alpha) under an opaque or a shadowing occluder, rasterised at world resolution.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from .track import CentreLine

KINDS = ("bridge", "shadow")


def band_polygon(line: CentreLine, s0: float, s1: float, half_width: float, step_px=4.0):
    """Polygon (world px) of the band along ``line`` between arc lengths s0 < s1."""
    s = np.linspace(s0, s1, max(2, int(np.ceil((s1 - s0) / step_px)) + 1))
    c, n = line.point(s), line.normal(s)
    return np.vstack([c + half_width * n, (c - half_width * n)[::-1]])


@dataclass
class Occluder:
    kind: str  # "bridge" | "shadow"
    polygon: np.ndarray  # (k, 2) world px
    arc_px: tuple[float, float]  # extent along the centre line
    time_s: tuple[float, float] | None  # when the target's ground point is under it, if given
    strength: float  # shadow: fraction of light blocked (bridge: 1)
    ys: slice  # bounding box in the world image
    xs: slice
    coverage: np.ndarray  # (h, w) float32 in [0, 1], anti-aliased; shadow: includes dappling
    deck: np.ndarray | None  # (h, w, 3) float32 bridge texture (BGR)

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "arc_px": [round(float(v), 3) for v in self.arc_px],
            "time_s": None if self.time_s is None else [float(v) for v in self.time_s],
            "strength": self.strength,
            "polygon_world_px": np.round(self.polygon, 2).tolist(),
        }


def _raster(polygon: np.ndarray, origin, size, ss: int = 4) -> np.ndarray:
    """Anti-aliased coverage of a polygon on a (w, h) grid whose pixel (0, 0) is ``origin``."""
    w, h = size
    canvas = np.zeros((h * ss, w * ss), np.uint8)
    # pixel centres at integer world coordinates; sub-pixel (ss) sample centres
    pts = (polygon - origin + 0.5) * ss - 0.5
    cv2.fillPoly(canvas, [np.round(pts * 16).astype(np.int32)], 255, cv2.LINE_8, shift=4)
    return cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def _smooth_noise(rng, shape, sigma: float) -> np.ndarray:
    n = gaussian_filter(rng.standard_normal(shape), sigma)
    return (n - n.mean()) / (n.std() + 1e-12)


def build_occluder(
    cfg: dict, line: CentreLine, motion, world_shape, rng: np.random.Generator
) -> Occluder:
    kind = cfg.get("kind", "bridge")
    if kind not in KINDS:
        raise ValueError(f"occluder kind must be one of {KINDS}, got {kind!r}")
    time_s = None
    if "time_s" in cfg:
        if motion is None:
            raise ValueError("an occluder placed by time_s needs a car")
        time_s = tuple(float(v) for v in cfg["time_s"])
        s0, s1 = (float(motion.arc_length(t)) for t in time_s)
    else:
        s0, s1 = (float(v) for v in cfg["arc_px"])
    if s1 <= s0:
        raise ValueError("an occluder needs a positive extent along the track (is the car moving?)")
    hw = float(cfg.get("half_width_px", 90.0))
    poly = band_polygon(line, s0, s1, hw)
    soft = float(cfg.get("edge_softness_px", 0.0 if kind == "bridge" else 6.0))
    pad = int(np.ceil(3 * soft)) + 2
    H, W = world_shape[:2]
    x0, y0 = np.floor(poly.min(axis=0)).astype(int) - pad
    x1, y1 = np.ceil(poly.max(axis=0)).astype(int) + pad + 1
    ys = slice(max(0, y0), min(H, y1))
    xs = slice(max(0, x0), min(W, x1))
    size = (xs.stop - xs.start, ys.stop - ys.start)
    cov = _raster(poly, np.array([xs.start, ys.start], float), size)
    if soft > 0:
        cov = cv2.GaussianBlur(cov, (0, 0), soft)
    deck, strength = None, 1.0
    if kind == "bridge":
        deck = _bridge_deck(line, s0, s1, hw, (xs.start, ys.start), size, cfg, rng)
    else:
        strength = float(cfg.get("strength", 0.55))
        dapple = 1.0 - float(cfg.get("dapple", 0.5)) * (_smooth_noise(rng, cov.shape, 5.0) > 0.4)
        cov = cov * dapple.astype(np.float32)
    return Occluder(kind, poly, (s0, s1), time_s, strength, ys, xs, cov, deck)


def _bridge_deck(line, s0, s1, hw, origin, size, cfg, rng) -> np.ndarray:
    """Concrete deck: grey with fine texture, dark expansion joints and parapets at both ends."""
    w, h = size
    grey = float(cfg.get("grey", 150.0))
    deck = grey + 9.0 * _smooth_noise(rng, (h, w), 1.5) + 5.0 * _smooth_noise(rng, (h, w), 8.0)
    lines = np.zeros((h, w), np.float32)
    o = np.asarray(origin, float)
    joints = np.arange(s0, s1, float(cfg.get("joint_spacing_px", 30.0)))[1:]
    for s, width in [(s0, 6.0), (s1, 6.0), *[(s, 1.5) for s in joints]]:
        c, n = line.point(s), line.normal(s)
        # same sub-pixel convention as _raster (4x supersampling, 4 fractional bits)
        a, b = ((p - o + 0.5) * 4 - 0.5 for p in (c - (hw + 2) * n, c + (hw + 2) * n))
        seg = np.zeros((h * 4, w * 4), np.uint8)
        cv2.line(
            seg,
            tuple(np.round(a * 16).astype(int)),
            tuple(np.round(b * 16).astype(int)),
            255,
            max(1, int(round(width * 4))),
            cv2.LINE_AA,
            shift=4,
        )
        lines = np.maximum(lines, cv2.resize(seg, (w, h), interpolation=cv2.INTER_AREA) / 255.0)
    deck = deck * (1.0 - 0.7 * lines)
    return np.repeat(np.clip(deck, 0, 255)[..., None], 3, axis=2).astype(np.float32)


class OccluderLayer:
    """All occluders of a scenario; applies them to the ground and to composited cars."""

    def __init__(self, occluders: list[Occluder]):
        self.items = occluders

    @classmethod
    def from_config(cls, cfgs: list[dict], line, motion, world_shape, seed: int) -> OccluderLayer:
        rng = np.random.default_rng(seed + 7)
        return cls([build_occluder(c, line, motion, world_shape, rng) for c in cfgs])

    def bake(self, ground: np.ndarray) -> np.ndarray:
        """The ground image with every occluder applied (uint8 copy)."""
        world = ground.copy()
        for o in self.items:
            region = world[o.ys, o.xs].astype(np.float32)
            a = o.coverage[..., None]
            if o.kind == "bridge":
                region = region * (1.0 - a) + o.deck * a
            else:
                region = region * (1.0 - o.strength * a)
            world[o.ys, o.xs] = np.clip(region + 0.5, 0, 255).astype(np.uint8)
        return world

    def _overlap(self, o: Occluder, ys: slice, xs: slice):
        y0, y1 = max(ys.start, o.ys.start), min(ys.stop, o.ys.stop)
        x0, x1 = max(xs.start, o.xs.start), min(xs.stop, o.xs.stop)
        if y1 <= y0 or x1 <= x0:
            return None
        local = (slice(y0 - ys.start, y1 - ys.start), slice(x0 - xs.start, x1 - xs.start))
        own = (slice(y0 - o.ys.start, y1 - o.ys.start), slice(x0 - o.xs.start, x1 - o.xs.start))
        return local, own

    def transmission(self, ys: slice, xs: slice) -> np.ndarray | None:
        """tau over a world region: 0 under a bridge, 1 - strength under a shadow; None = all 1."""
        tau = None
        for o in self.items:
            ov = self._overlap(o, ys, xs)
            if ov is None:
                continue
            if tau is None:
                tau = np.ones((ys.stop - ys.start, xs.stop - xs.start), np.float32)
            local, own = ov
            block = 1.0 if o.kind == "bridge" else o.strength
            tau[local] *= 1.0 - block * o.coverage[own]
        return tau

    def coverage(self, ys: slice, xs: slice, kind: str) -> np.ndarray:
        """Coverage in [0, 1] of one kind of occluder over a world region (max over occluders)."""
        cov = np.zeros((ys.stop - ys.start, xs.stop - xs.start), np.float32)
        for o in self.items:
            ov = self._overlap(o, ys, xs) if o.kind == kind else None
            if ov is not None:
                local, own = ov
                c = o.coverage[own]
                if kind == "shadow":  # where light is blocked at all, not how much
                    c = (c > 0.02).astype(np.float32)
                cov[local] = np.maximum(cov[local], c)
        return cov
