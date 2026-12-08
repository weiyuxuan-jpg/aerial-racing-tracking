"""Shared drawing helpers for review videos (OpenCV, BGR) and charts (matplotlib)."""

from __future__ import annotations

import cv2
import numpy as np

# Chart tokens: dataviz reference palette, light surface
SURFACE, INK, INK_2, MUTED, GRID, AXIS = (
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#898781",
    "#e1e0d9",
    "#c3c2b7",
)
SERIES, CRITICAL = "#2a78d6", "#d03b3b"
# Fixed categorical order, one colour per registration condition (C0 is the neutral baseline)
CONDITION_COLOURS = {"C0": INK_2, "C1": "#2a78d6", "C2": "#eb6834", "C3": "#1baf7a"}
# Diverging pair (red <-> blue) around a neutral grey midpoint, e.g. AUC around chance (0.5)
DIVERGING_NEG, DIVERGING_MID, DIVERGING_POS = "#e34948", "#f0efec", "#2a78d6"


def hex_to_bgr(hex_colour: str) -> tuple[int, int, int]:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return b, g, r


GRID_BGR, INLIER_BGR, OUTLIER_BGR = (255, 220, 0), (80, 200, 60), (60, 60, 230)


def style_axes(ax, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)


def draw_label(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.5) -> None:
    """White text on a black box, readable on any background."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 4, y - th - 5), (x + tw + 4, y + base + 3), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def grid_lines(w: int, h: int, spacing: float) -> list[np.ndarray]:
    """Polylines of a regular grid, densely sampled so they bend correctly under a homography."""
    lines = []
    for x in np.arange(spacing, w, spacing):
        lines.append(np.stack([np.full(60, x), np.linspace(0, h, 60)], axis=1))
    for y in np.arange(spacing, h, spacing):
        lines.append(np.stack([np.linspace(0, w, 60), np.full(60, y)], axis=1))
    return lines


def draw_lines(
    img: np.ndarray,
    lines: list[np.ndarray],
    H: np.ndarray | None = None,
    colour: tuple[int, int, int] = GRID_BGR,
    thickness: int = 1,
) -> None:
    for pts in lines:
        p = pts if H is None else cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)
        cv2.polylines(img, [np.round(p).astype(np.int32)], False, colour, thickness, cv2.LINE_AA)


class Panels:
    """Downscaled review panels: panel coordinates = full-resolution coordinates * ``p``."""

    def __init__(self, ref_frame: np.ndarray, panel_width: int):
        h, w = ref_frame.shape[:2]
        self.pw = panel_width
        self.p = panel_width / w
        self.ph = int(round(h * self.p)) // 2 * 2
        self.S = np.diag([self.p, self.p, 1.0])
        self.S_inv = np.linalg.inv(self.S)
        self.ref = self.small(ref_frame)
        self.ref_gray = cv2.cvtColor(self.ref, cv2.COLOR_BGR2GRAY)

    def small(self, frame: np.ndarray) -> np.ndarray:
        return cv2.resize(frame, (self.pw, self.ph), interpolation=cv2.INTER_AREA)

    def to_panel(self, H: np.ndarray) -> np.ndarray:
        """Full-resolution homography -> panel coordinates."""
        return self.S @ H @ self.S_inv

    def warp_to_ref(self, small: np.ndarray, H_r_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Warp a panel-size frame into the reference; return (warped, coverage mask)."""
        Hp = self.to_panel(H_r_t)
        size = (self.pw, self.ph)
        warped = cv2.warpPerspective(small, Hp, size)
        cover = cv2.warpPerspective(np.full(small.shape[:2], 255, np.uint8), Hp, size)
        return warped, cover

    def diff_map(self, warped: np.ndarray, cover: np.ndarray, gain: float = 3.0) -> np.ndarray:
        """|stabilised - reference|: dark = registered, edges = misregistration, blobs = cars."""
        diff = cv2.absdiff(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), self.ref_gray)
        diff = cv2.convertScaleAbs(diff, alpha=gain)
        diff[cover == 0] = 0
        out = cv2.applyColorMap(diff, cv2.COLORMAP_INFERNO)
        out[cover == 0] = (60, 30, 30)
        return out
