"""AI drafts of landmark positions, for a person to check (docs/annotation_protocol.md, sec. 14).

Every drafted point carries the annotator ``landmarks.DRAFT``; a person's click replaces it.

Candidates (``propose``): corners on the reference keyframe where the protocol wants landmarks:
the track and a narrow band beside it (kerbs, line ends, track edges; ``track_band`` of a reviewed
region mask when one exists), with enough local contrast (not grass texture, which a person
cannot find again to the pixel), away from car boxes, spread over a grid, and only where the
patch does not repeat nearby (kerb stripes would match the wrong block). On shot01 this gives
about six; the person adds the rest on R before propagation.

Propagation (``match_point``): each landmark is matched on its own, from the frame where it was
placed (R, or the keyframe a later candidate came from), by normalised cross-correlation of a
patch warped by a predicted homography, with a sub-pixel peak. The prediction comes from ORB
features between keyframes (``feature_homography``) and only sets the search window; the
pipeline's registration (C1-C3), which the landmarks are meant to score, is never used.
Matches that are weak, ambiguous or off the homography of the other matches are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

GROUND = (0, 1, 2)  # region classes on the ground: track, runoff_grass, pit (aerialrace.regions)
ROAD = (0, 2)  # track, pit


@dataclass(frozen=True)
class Match:
    x: float
    y: float
    ncc: float
    second: float  # best correlation away from the peak (ambiguity)
    ok: bool
    why: str = ""


def gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def patch_radius(width: int) -> int:
    """Corner-scale half-size: ~1 % of the frame width (38 px at 4K), at least 16 px."""
    return max(16, round(0.01 * width))


def match_radius(width: int) -> int:
    """Template half-size for matching and the repetition test: 1.5 x ``patch_radius``, so a
    kerb corner's patch takes in enough of the kerb's end or curve to be unique."""
    return round(1.5 * patch_radius(width))


def track_band(labels: np.ndarray, width_px: int) -> np.ndarray:
    """Ground pixels within ``width_px`` of the track or pit (kerbs, edges), from a region map."""
    road = np.isin(labels, ROAD).astype(np.uint8)
    near = cv2.dilate(road, np.ones((2 * width_px + 1,) * 2, np.uint8)).astype(bool)
    return near & np.isin(labels, GROUND)


def local_std(g: np.ndarray, r: int) -> np.ndarray:
    """Standard deviation of grey levels in the (2r+1)^2 window around every pixel."""
    f = g.astype(np.float32)
    k = (2 * r + 1, 2 * r + 1)
    return cv2.sqrt(np.maximum(cv2.boxFilter(f * f, -1, k) - cv2.boxFilter(f, -1, k) ** 2, 0))


def _subpixel(res: np.ndarray, iy: int, ix: int) -> tuple[float, float]:
    """Parabolic refinement of a correlation peak along x and y."""

    def off(a, b, c):
        d = a - 2 * b + c
        return 0.0 if d >= 0 else float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))

    dx = off(res[iy, ix - 1], res[iy, ix], res[iy, ix + 1]) if 0 < ix < res.shape[1] - 1 else 0.0
    dy = off(res[iy - 1, ix], res[iy, ix], res[iy + 1, ix]) if 0 < iy < res.shape[0] - 1 else 0.0
    return ix + dx, iy + dy


def _peaks(res: np.ndarray, exclude: int = 3) -> tuple[float, int, int, float]:
    """Best value and position, and the best value farther than ``exclude`` px from it."""
    iy, ix = np.unravel_index(int(np.argmax(res)), res.shape)
    best = float(res[iy, ix])
    masked = res.copy()
    masked[max(0, iy - exclude) : iy + exclude + 1, max(0, ix - exclude) : ix + exclude + 1] = -1
    return best, int(iy), int(ix), float(masked.max()) if masked.size else -1.0


def self_similarity(g: np.ndarray, x: float, y: float, r: int, search: int) -> float:
    """Highest correlation of the patch at (x, y) with its own surroundings (away from itself):
    near 1 for repeating texture such as kerb stripes, where a match could land a block off."""
    xi, yi = int(round(x)), int(round(y))
    t = g[yi - r : yi + r + 1, xi - r : xi + r + 1]
    a = g[yi - r - search : yi + r + search + 1, xi - r - search : xi + r + search + 1]
    if t.shape != (2 * r + 1, 2 * r + 1) or a.shape != (2 * (r + search) + 1,) * 2:
        return 1.0
    if float(t.std()) < 1e-6:
        return 1.0
    res = cv2.matchTemplate(a, t, cv2.TM_CCOEFF_NORMED)
    return _peaks(res, exclude=max(3, r // 4))[3]


def painted_mark(img: np.ndarray, x: float, y: float, r: int) -> bool:
    """Does the (2r+1)^2 patch at (x, y) look like a painted line on pavement (hua3 rule,
    protocol section 14)? Grey ground with paint at the point, and in the patch no colour
    (grass, kerbs, coloured cars), nothing dark (tyres, windows, poles) and no large white
    surface (vans, trailers, walls). Thresholds read off hua3's reviewed drafts (2026-12-07):
    they pass nearly every kept point and about 1 in 15 deleted ones, so a review still decides."""
    h, w = img.shape[:2]
    x0, x1 = max(0, int(x) - r), min(w, int(x) + r + 1)
    y0, y1 = max(0, int(y) - r), min(h, int(y) + r + 1)
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32)
    ground = float(np.median(v))
    if ground > 205 or (s > 60).mean() > 0.12 or (v < ground - 50).mean() >= 0.05:
        return False
    c = r // 2
    cy, cx = int(y) - y0, int(x) - x0
    inner = (v > ground + 30) & (s < 40)
    return bool(inner[max(0, cy - c) : cy + c + 1, max(0, cx - c) : cx + c + 1].mean() >= 0.03)


def propose(
    img: np.ndarray,
    ground: np.ndarray | None = None,
    boxes=(),
    grid: tuple[int, int] = (4, 3),
    per_cell: int = 1,
    taken=(),
    max_self_similarity: float = 0.8,
    min_std: float = 8.0,
    paint: bool = False,
) -> list[tuple[float, float, float]]:
    """Corner candidates (x, y, score) spread over a ``grid`` of cells.

    ``ground``: bool mask of pixels allowed (e.g. ``track_band`` of a region mask);
    ``boxes``: (x, y, w, h) to keep away from (cars), dilated by half their size; ``taken``:
    existing points to keep away from; ``min_std``: least grey-level spread in the patch;
    ``paint``: only corners of painted marks on pavement (``painted_mark``).
    Candidates whose patch repeats nearby are dropped."""
    g = gray(img)
    h, w = g.shape
    r = patch_radius(w)
    allowed = np.full((h, w), 255, np.uint8)
    if ground is not None:
        allowed[~ground] = 0
    allowed[local_std(g, r) < min_std] = 0
    for bx, by, bw, bh in boxes:
        x0, y0 = int(bx - bw / 2), int(by - bh / 2)
        allowed[max(0, y0) : int(by + 1.5 * bh), max(0, x0) : int(bx + 1.5 * bw)] = 0
    for tx, ty in taken:
        cv2.circle(allowed, (int(tx), int(ty)), 4 * r, 0, -1)
    margin = 3 * r
    allowed[:margin], allowed[-margin:], allowed[:, :margin], allowed[:, -margin:] = 0, 0, 0, 0
    allowed = cv2.erode(allowed, np.ones((2 * r + 1,) * 2, np.uint8))  # whole patch inside
    eig = cv2.cornerMinEigenVal(g, 7)
    cols, rows = grid
    out = []
    for cy in range(rows):
        for cx in range(cols):
            x0, x1 = w * cx // cols, w * (cx + 1) // cols
            y0, y1 = h * cy // rows, h * (cy + 1) // rows
            pts = cv2.goodFeaturesToTrack(
                g[y0:y1, x0:x1], 30, 0.02, 2 * r, mask=allowed[y0:y1, x0:x1], blockSize=7
            )
            if pts is None:
                continue
            picked = 0
            for px, py in pts.reshape(-1, 2):
                x, y = float(px + x0), float(py + y0)
                if paint and not painted_mark(img, x, y, r):
                    continue
                sim = self_similarity(g, x, y, match_radius(w), search=r)
                if sim > max_self_similarity:
                    continue
                score = float(eig[int(y), int(x)])
                out.append((round(x, 1), round(y, 1), score))
                picked += 1
                if picked >= per_cell:
                    break
    return out


def feature_homography(
    a: np.ndarray, b: np.ndarray, scale: float = 0.5, ground_from: float = 0.0
) -> np.ndarray | None:
    """H_{b<-a} from ORB matches (cross-checked) and RANSAC, on frames downscaled by ``scale``;
    only a prior for where to search. ``ground_from``: ignore features above this fraction of
    the height (sky, stands and buildings, whose parallax pulls the fit off the ground).
    RANSAC is seeded, so the same frames give the same prior."""
    ga = cv2.resize(gray(a), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gb = cv2.resize(gray(b), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = None
    if ground_from > 0:
        mask = np.zeros(ga.shape, np.uint8)
        mask[int(ground_from * ga.shape[0]) :] = 255
    cv2.setRNGSeed(0)
    orb = cv2.ORB_create(4000)
    ka, da = orb.detectAndCompute(ga, mask)
    kb, db = orb.detectAndCompute(gb, mask)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(matches) < 8:
        return None
    pa = np.float32([ka[m.queryIdx].pt for m in matches]) / scale
    pb = np.float32([kb[m.trainIdx].pt for m in matches]) / scale
    H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 4.0)
    if H is None or inl is None or int(inl.sum()) < 12:
        return None
    return H / H[2, 2]


def chained_homography(images, ground_from: float = 0.0) -> np.ndarray | None:
    """H_{last<-first} through ``images`` in time order (e.g. every few video frames between two
    keyframes 2 s apart): each short step overlaps far more than the two ends do."""
    H = np.eye(3)
    for a, b in zip(images, images[1:], strict=False):
        step = feature_homography(a, b, ground_from=ground_from)
        if step is None:
            return None
        H = step @ H
    return H / H[2, 2]


def match_point(
    src: np.ndarray,
    src_xy: tuple[float, float],
    H_tgt_src: np.ndarray,
    tgt: np.ndarray,
    r: int | None = None,
    search: int = 24,
    min_ncc: float = 0.8,
    max_ratio: float = 0.9,
) -> Match:
    """Find ``src_xy`` of ``src`` in ``tgt``: the source patch is warped into the target's
    geometry by ``H_tgt_src`` (so zoom and rotation between the frames do not matter) and
    correlated over a +-``search`` px window around the predicted position."""
    gs, gt = gray(src), gray(tgt)
    h, w = gt.shape
    r = r or match_radius(w)
    p = H_tgt_src @ np.array([src_xy[0], src_xy[1], 1.0])
    px, py = p[0] / p[2], p[1] / p[2]
    ox, oy = int(round(px)) - r, int(round(py)) - r  # template origin in target px
    if not (search <= ox and ox + 2 * r + search < w and search <= oy and oy + 2 * r + search < h):
        return Match(px, py, 0.0, 0.0, False, "out of view")
    T = np.array([[1, 0, -ox], [0, 1, -oy], [0, 0, 1.0]]) @ H_tgt_src
    templ = cv2.warpPerspective(gs, T, (2 * r + 1, 2 * r + 1), flags=cv2.INTER_LINEAR)
    cover = cv2.warpPerspective(np.full(gs.shape, 255, np.uint8), T, (2 * r + 1, 2 * r + 1))
    if (cover < 255).any() or float(templ.std()) < 2.0:
        return Match(px, py, 0.0, 0.0, False, "patch leaves the source frame or is flat")
    area = gt[oy - search : oy + 2 * r + search + 1, ox - search : ox + 2 * r + search + 1]
    res = cv2.matchTemplate(area, templ, cv2.TM_CCOEFF_NORMED)
    best, iy, ix, second = _peaks(res, exclude=max(3, r // 4))  # beyond the peak's own lobe
    sx, sy = _subpixel(res, iy, ix)
    # template pixel (r, r) is src_xy; it lands at (ox - search + sx + r, ...) in the target
    x = ox - search + sx + r + (px - round(px))
    y = oy - search + sy + r + (py - round(py))
    if best < min_ncc:
        return Match(x, y, best, second, False, f"weak match (ncc {best:.2f})")
    if second > max_ratio * best:
        return Match(x, y, best, second, False, f"ambiguous (second peak {second:.2f})")
    if ix in (0, res.shape[1] - 1) or iy in (0, res.shape[0] - 1):
        return Match(x, y, best, second, False, "peak at the edge of the search window")
    return Match(round(float(x), 1), round(float(y), 1), best, second, True)
