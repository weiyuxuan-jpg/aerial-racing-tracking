"""A top-down race-car sprite composited onto the planar world, plus its ground-truth geometry.

Sizes are in world px (background pixels; for the pilot background about 10 px per metre, so the
default 46 x 20 px is a 4.6 m x 2.0 m car). The car body is drawn displaced by
``body_offset_px`` from its footprint to mimic its height in an oblique view (proposal 5.4): the
box an annotator draws is then not centred on the true ground point. The shadow and the tyre
contact points stay on the ground.
"""

from __future__ import annotations

import cv2
import numpy as np

from .track import rotation


def hex_bgr(colour: str) -> tuple[int, int, int]:
    h = colour.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


class CarSprite:
    def __init__(
        self,
        size_px=(46, 20),
        colour: str = "#d62828",
        body_offset_px=(0.0, -5.0),
        shadow_offset_px=(4.0, 3.0),
        shadow_strength: float = 0.45,
        supersample: int = 4,
    ):
        self.L, self.W = (float(v) for v in size_px)
        self.body_offset = np.asarray(body_offset_px, float)
        self.shadow_offset = np.asarray(shadow_offset_px, float)
        self.shadow_strength = shadow_strength
        self.rgba = self._draw_body(hex_bgr(colour), supersample)
        self.shadow = self._draw_shadow(supersample)
        # canvas centre in low-res pixel-index coordinates after INTER_AREA downsampling
        h, w = self.rgba.shape[:2]
        self.centre = np.array([w / 2, h / 2]) + (0.5 / supersample - 0.5)
        reach = np.hypot(self.L, self.W) / 2 + 3
        self.radius = int(
            np.ceil(reach + max(np.abs(self.body_offset).max(), np.abs(self.shadow_offset).max()))
        )

    # -- drawing (local frame: +x forward, +y to the car's right; sprite centre = footprint centre)

    def _canvas(self, ss: int) -> tuple[int, int, float, float]:
        w, h = int(np.ceil(self.L + 4)) * ss, int(np.ceil(self.W + 4)) * ss
        return w, h, w / 2, h / 2

    def _draw_body(self, bgr, ss: int) -> np.ndarray:
        w, h, cx, cy = self._canvas(ss)
        img = np.zeros((h, w, 4), np.uint8)
        L, W = self.L * ss, self.W * ss

        def rect(x0, y0, x1, y1, colour):
            p0 = (int(cx + x0), int(cy + y0))
            p1 = (int(cx + x1), int(cy + y1))
            cv2.rectangle(img, p0, p1, (*colour, 255), -1, cv2.LINE_AA)

        for sx in (-0.32, 0.32):  # wheels, centred on the tyre contact points
            for sy in (-0.39, 0.39):
                rect(
                    sx * L - 0.09 * L,
                    sy * W - 0.11 * W,
                    sx * L + 0.09 * L,
                    sy * W + 0.11 * W,
                    (20, 20, 20),
                )
        body = np.array(
            [
                [-0.5 * L, -0.36 * W],
                [0.25 * L, -0.36 * W],
                [0.5 * L, -0.15 * W],
                [0.5 * L, 0.15 * W],
                [0.25 * L, 0.36 * W],
                [-0.5 * L, 0.36 * W],
            ]
        )
        cv2.fillPoly(img, [np.round(body + (cx, cy)).astype(np.int32)], (*bgr, 255), cv2.LINE_AA)
        rect(-0.5 * L, -0.5 * W, -0.42 * L, 0.5 * W, (30, 30, 30))  # rear wing
        rect(-0.4 * L, -0.06 * W, 0.45 * L, 0.06 * W, (245, 245, 245))  # centre stripe
        cv2.ellipse(
            img,
            (int(cx - 0.02 * L), int(cy)),
            (int(0.11 * L), int(0.17 * W)),
            0,
            0,
            360,
            (25, 25, 25, 255),
            -1,
            cv2.LINE_AA,
        )  # cockpit
        return cv2.resize(img, (w // ss, h // ss), interpolation=cv2.INTER_AREA)

    def _draw_shadow(self, ss: int) -> np.ndarray:
        w, h, cx, cy = self._canvas(ss)
        a = np.zeros((h, w), np.uint8)
        p0 = (int(cx - 0.5 * self.L * ss), int(cy - 0.45 * self.W * ss))
        p1 = (int(cx + 0.5 * self.L * ss), int(cy + 0.45 * self.W * ss))
        cv2.rectangle(a, p0, p1, 255, -1)
        a = cv2.GaussianBlur(a, (0, 0), 1.5 * ss)
        return cv2.resize(a, (w // ss, h // ss), interpolation=cv2.INTER_AREA)

    # -- geometry (world coordinates)

    def body_corners(self, ground_xy, heading_deg: float) -> np.ndarray:
        """Corners of the visible body (what an annotator boxes), including the height offset."""
        local = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]) * (self.L, self.W)
        return np.asarray(ground_xy) + self.body_offset + local @ rotation(heading_deg).T

    def tyre_contacts(self, ground_xy, heading_deg: float) -> np.ndarray:
        """The four tyre contact points on the ground; their centroid is the ground point."""
        local = np.array([[0.32, -0.39], [0.32, 0.39], [-0.32, 0.39], [-0.32, -0.39]])
        return np.asarray(ground_xy) + (local * (self.L, self.W)) @ rotation(heading_deg).T

    # -- compositing

    def patch(self, ground_xy, shape) -> tuple[slice, slice]:
        """World-image region the car can touch (for save/restore around compositing)."""
        x, y = np.round(ground_xy).astype(int)
        r = self.radius
        H, W = shape[:2]
        return slice(max(0, y - r), min(H, y + r + 1)), slice(max(0, x - r), min(W, x + r + 1))

    def _place(self, sprite: np.ndarray, centre_xy, heading_deg: float, origin, size) -> np.ndarray:
        R = rotation(heading_deg)
        t = np.asarray(centre_xy) - origin - R @ self.centre
        M = np.hstack([R, t[:, None]])
        return cv2.warpAffine(sprite, M, size, flags=cv2.INTER_LINEAR, borderValue=0)

    def body_alpha(self, ground_xy, heading_deg: float, shape) -> tuple[slice, slice, np.ndarray]:
        """Opacity (0..1) of the drawn body over the world region :meth:`patch` returns."""
        ys, xs = self.patch(ground_xy, shape)
        size = (xs.stop - xs.start, ys.stop - ys.start)
        if size[0] <= 0 or size[1] <= 0:
            return ys, xs, np.zeros((max(size[1], 0), max(size[0], 0)), np.float32)
        origin = np.array([xs.start, ys.start], float)
        g = np.asarray(ground_xy, float) + self.body_offset
        body = self._place(self.rgba, g, heading_deg, origin, size)
        return ys, xs, body[..., 3].astype(np.float32) / 255.0

    def composite(self, world: np.ndarray, ground_xy, heading_deg: float) -> None:
        """Draw shadow then body into ``world`` in place."""
        ys, xs = self.patch(ground_xy, world.shape)
        if ys.stop <= ys.start or xs.stop <= xs.start:
            return
        origin = np.array([xs.start, ys.start], float)
        size = (xs.stop - xs.start, ys.stop - ys.start)
        region = world[ys, xs].astype(np.float32)
        g = np.asarray(ground_xy, float)
        sa = self._place(self.shadow, g + self.shadow_offset, heading_deg, origin, size)
        region *= 1.0 - self.shadow_strength * (sa.astype(np.float32)[..., None] / 255.0)
        body = self._place(self.rgba, g + self.body_offset, heading_deg, origin, size)
        a = body[..., 3:4].astype(np.float32) / 255.0
        region = region * (1.0 - a) + body[..., :3].astype(np.float32) * a
        world[ys, xs] = np.clip(region + 0.5, 0, 255).astype(np.uint8)
