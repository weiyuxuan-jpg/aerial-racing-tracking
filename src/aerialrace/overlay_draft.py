"""Draft overlay masks (task A-2): screen patches that stay put while the compensated scene moves.

A static overlay (broadcast logo, clock, watermark, player controls) sits at the same screen
pixels in every frame, whatever the camera does. Pairs of frames (a, b) of one segment are
registered by SIFT + RANSAC (H_{a<-b}, on small copies). Frame b is cut into cells of
``cell_px``; each textured cell that the scene moved by at least ``min_shift_px`` is compared
with frame a twice, by normalised cross-correlation: at the same pixels (raw) and where the
camera motion says it came from (compensated):

  overlay vote   raw >= ``min_ncc`` and raw >= compensated + ``min_gap``
  scene vote     compensated >= ``min_ncc`` and compensated >= raw + ``min_gap``

Parallax, moving cars and failed fits match neither way and vote for nothing; so does a pair
whose fit followed the overlays (H ~ I: nothing moved by ``min_shift_px``), so the estimate the
overlays bias is never the evidence against them. A semi-transparent logo still votes: its
pattern dominates the cell while the background behind it changes.

Votes are pooled per window of ``window_s`` (player controls show for under a second): a cell
is an overlay cell if, in some window, at least ``min_pairs`` pairs vote overlay there and they
are at least ``min_share`` of the pairs voting there. An overlay cell goes into the drafted mask
only if, over the whole shot, at least ``accept_share`` of its votes are overlay votes: a real
overlay never matches the moving scene (0.97-1.0 on the logos of overtaking and solberg_crash),
while a car the camera follows, the scene near the focus of expansion of a drone flying forward,
or a stretch the fit got wrong wins a window now and then but loses over the shot (0.2-0.7).
Accepted cells are closed into regions, padded and boxed; the other overlay cells are kept as
rejected candidate regions, for a person to look at.

Limits. An overlay that shows only briefly (player controls for half a second at the start of a
screen recording) gets too few pairs, or loses over the shot, and is missed: look at the first
and last frames. A camera that barely moves gives no evidence at all (``checked_fraction``);
its overlays also pull the fit little, since "no motion" is then nearly right. ``min_shift_px``
is 12 px, not 6: at 6 px, the end of woodland (a near-still camera over a non-planar scene,
where the homography is a few px off) drafted a patch of scenery.
The thresholds were set on overtaking (whose mask was checked by eye in task 0-2) and checked on
the other screen recordings and on shots without overlays (docs/a2_overlay_masks.md). The result
is a draft for a person to confirm, never a confirmed mask.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from aerialrace.video import read_frames


@dataclass
class DraftParams:
    work_width: int = 960  # px of the small copies everything is computed on
    anchors_per_s: float = 8.0  # first frames of the pairs, evenly spread over each segment
    gaps_s: tuple[float, ...] = (0.2, 1.0)  # pair spacing (a short and a long one)
    min_shift_px: float = 12.0  # small-copy px the scene must move at a cell for it to vote
    window_s: float = 4.0  # votes are pooled per window (overlays that show only briefly)
    cell_px: int = 12  # small-copy px: cells compared by NCC
    min_std: float = 6.0  # grey std a cell needs to count as textured
    min_ncc: float = 0.8  # the winning comparison must match at least this well
    min_gap: float = 0.3  # ... and beat the other one by this much
    min_pairs: int = 3  # pairs voting overlay that a cell needs in one window
    min_share: float = 0.8  # overlay votes / all votes of that cell in that window
    min_matches: int = 30  # RANSAC inliers a pair needs to vote at all
    close_cells: int = 2  # gaps of up to this many cells (between letters) closed before boxing
    min_area: float = 2e-4  # regions smaller than this share of the frame are dropped
    pad_px: int = 16  # full-resolution padding around each region's box
    persistent_share: float = 0.5  # flagged in at least this share of its checked windows
    accept_share: float = 0.9  # overlay share over the whole shot for a cell to be drafted
    min_cells: int = 3  # a drafted region has at least this many accepted cells

    @classmethod
    def from_config(cls, d: dict | None) -> DraftParams:
        d = dict(d or {})
        if "gaps_s" in d:
            d["gaps_s"] = tuple(d["gaps_s"])
        return cls(**d)


@dataclass
class Region:
    box: tuple[int, int, int, int]  # full-resolution x, y, w, h (padded)
    area_px: int  # flagged pixels (full-resolution px, before padding)
    windows: list[tuple[int, int]]  # frame ranges of the windows in which it was flagged
    windows_checked: int  # windows in which its pixels had enough votes either way
    persistent: bool  # flagged in >= persistent_share of the checked windows
    overlay_share: float  # overlay votes / all votes over its flagged cells, whole shot
    accepted: bool  # overlay_share >= accept_share: part of the drafted mask


@dataclass
class Draft:
    size: tuple[int, int]  # full-resolution (w, h)
    regions: list[Region]  # accepted ones first; the mask holds only those
    pairs: int  # pairs registered
    pairs_voting: int  # pairs that moved the scene by min_shift_px somewhere
    checked_fraction: float  # cells with min_pairs voting pairs in some window; rest unchecked
    score: np.ndarray  # per cell: max over windows of the overlay share (NaN = no evidence)
    flagged: np.ndarray  # per cell: bool, flagged in some window
    params: DraftParams = field(default_factory=DraftParams)

    def mask(self) -> np.ndarray:
        """Full-resolution uint8 mask: 255 = usable background, 0 = drafted overlay box."""
        w, h = self.size
        m = np.full((h, w), 255, np.uint8)
        for x, y, bw, bh in (r.box for r in self.regions if r.accepted):
            m[y : y + bh, x : x + bw] = 0
        return m

    def summary(self) -> dict:
        return {
            "size": list(self.size),
            "regions": [asdict(r) for r in self.regions],
            "pairs": self.pairs,
            "pairs_voting": self.pairs_voting,
            "checked_fraction": round(self.checked_fraction, 4),
            "excluded_fraction": round(float((self.mask() == 0).mean()), 4),
            "params": asdict(self.params),
        }


def small_gray(frame: np.ndarray, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    size = (width, max(1, round(h * width / w)))
    return cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def register_pair(
    a: np.ndarray, b: np.ndarray, sift, matcher, min_matches: int
) -> np.ndarray | None:
    """H_{a<-b} of two small grey frames by SIFT + ratio test + RANSAC; None if it fails."""
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < min_matches or len(kb) < min_matches:
        return None
    pairs = matcher.knnMatch(db, da, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < min_matches:
        return None
    src = np.float32([kb[m.queryIdx].pt for m in good])
    dst = np.float32([ka[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 2.0, confidence=0.999)
    if H is None or int(inl.sum()) < min_matches:
        return None
    return H


def _cells(x: np.ndarray, cell: int) -> np.ndarray:
    """(H, W, cell * cell) view of the whole cells of a (h, w) array (the far remainder dropped)."""
    H, W = x.shape[0] // cell, x.shape[1] // cell
    return x[: H * cell, : W * cell].reshape(H, cell, W, cell).swapaxes(1, 2).reshape(H, W, -1)


def _ncc(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell NCC of two (H, W, k) arrays, and the std of ``y``."""
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    sx, sy = np.sqrt((x * x).mean(axis=-1)), np.sqrt((y * y).mean(axis=-1))
    return (x * y).mean(axis=-1) / np.maximum(sx * sy, 1e-6), sy


def pair_votes(a: np.ndarray, b: np.ndarray, H_ab: np.ndarray, p: DraftParams):
    """Overlay and scene votes (bool per cell of frame b) of one registered pair (module doc)."""
    h, w = b.shape
    c = p.cell_px
    aw = cv2.warpPerspective(a, H_ab, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    inside = cv2.warpPerspective(
        np.ones_like(a), H_ab, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
    )
    A, B, AW = (_cells(x.astype(np.float32), c) for x in (a, b, aw))
    raw, std = _ncc(A, B)
    comp, _ = _ncc(AW, B)
    ys, xs = np.mgrid[0 : h // c, 0 : w // c].astype(np.float32) * c + c / 2
    pts = cv2.perspectiveTransform(np.stack([xs, ys], -1).reshape(-1, 1, 2), H_ab)
    shift = np.hypot(*(pts.reshape(*xs.shape, 2) - np.stack([xs, ys], -1)).transpose(2, 0, 1))
    ok = (std >= p.min_std) & (shift >= p.min_shift_px) & (_cells(inside, c).min(axis=-1) > 0)
    overlay = ok & (raw >= p.min_ncc) & (raw >= comp + p.min_gap)
    scene = ok & (comp >= p.min_ncc) & (comp >= raw + p.min_gap)
    return overlay, scene


def plan_pairs(
    segments: list[tuple[int, int]], fps: float, p: DraftParams
) -> list[tuple[int, int, int]]:
    """(window, a, b) frame pairs: anchors spread over each segment, each paired with the
    frames ``gaps_s`` later in the same segment; windows never span two segments."""
    out, window = [], 0
    for first, last in segments:
        n = last - first + 1
        n_windows = max(1, round(n / (p.window_s * fps)))
        bounds = np.linspace(first, last + 1, n_windows + 1).round().astype(int)
        n_anchors = max(2, round(n / fps * p.anchors_per_s))
        anchors = np.unique(np.linspace(first, last, n_anchors).round().astype(int))
        gaps = sorted({max(1, round(g * fps)) for g in p.gaps_s})
        for a in anchors:
            k = window + int(np.searchsorted(bounds, a, side="right")) - 1
            out += [(k, int(a), int(a + g)) for g in gaps if a + g <= last]
        window += n_windows
    return out


def window_frames(segments, fps, p: DraftParams) -> list[tuple[int, int]]:
    """Frame range of every window (the numbering ``plan_pairs`` uses)."""
    out = []
    for first, last in segments:
        n = last - first + 1
        n_windows = max(1, round(n / (p.window_s * fps)))
        bounds = np.linspace(first, last + 1, n_windows + 1).round().astype(int)
        out += [(int(bounds[i]), int(bounds[i + 1]) - 1) for i in range(n_windows)]
    return out


def draft_overlays(
    video, segments: list[tuple[int, int]], fps: float, p: DraftParams | None = None, progress=None
) -> Draft:
    """Draft the overlay regions of one shot from the frames of its ``segments``."""
    p = p or DraftParams()
    pairs = plan_pairs(segments, fps, p)
    wins = window_frames(segments, fps, p)
    need = sorted({f for _, a, b in pairs for f in (a, b)})
    if not need:
        raise ValueError(f"{video}: segments {segments} are too short for a pair")
    sift = cv2.SIFT.create(nfeatures=3000)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    by_b: dict[int, list[tuple[int, int]]] = {}
    last_use: dict[int, int] = {}  # frame -> the last frame that still pairs with it
    for k, a, b in pairs:
        by_b.setdefault(b, []).append((k, a))
        last_use[a] = max(last_use.get(a, a), b)
    cache: dict[int, np.ndarray] = {}
    votes: dict[int, list[np.ndarray]] = {}  # window -> overlay / scene votes and pairs per cell
    full = small = None
    n_pairs = n_voting = 0
    frames = read_frames(video, need)
    if progress is not None:
        frames = progress(frames, total=len(need))
    for idx, _, frame in frames:
        full = full or (frame.shape[1], frame.shape[0])
        g = cache[idx] = small_gray(frame, p.work_width)
        small = g.shape
        for k, a in by_b.get(idx, []):
            n_pairs += 1
            H = register_pair(cache[a], g, sift, matcher, p.min_matches)
            if H is None:
                continue
            ov, sc = pair_votes(cache[a], g, H, p)
            n_voting += bool(ov.any() or sc.any())
            if k not in votes:
                votes[k] = [np.zeros(ov.shape, np.int32) for _ in range(2)]
            votes[k][0] += ov
            votes[k][1] += sc
        for f in [f for f in cache if last_use.get(f, f) <= idx]:
            del cache[f]
    if full is None:
        raise ValueError(f"{video}: no frame decoded")
    cells = (small[0] // p.cell_px, small[1] // p.cell_px)
    zero = np.zeros(cells, np.int32)
    n_ov, n_sc = zero.copy(), zero.copy()
    best = np.full(cells, np.nan)
    hits, looked = [], []  # per window: overlay cells, cells with min_pairs voting pairs
    for k in range(len(wins)):
        o, s = votes.get(k, [zero] * 2)
        tot = o + s
        share = np.where(tot > 0, o / np.maximum(tot, 1), np.nan)
        looked.append(tot >= p.min_pairs)
        hits.append((o >= p.min_pairs) & (share >= p.min_share))
        best = np.fmax(best, np.where(looked[-1], share, np.nan))
        n_ov += o
        n_sc += s
    flagged = np.any(hits, axis=0)
    checked = float(np.any(looked, axis=0).mean())
    regions = _regions(flagged, hits, looked, wins, n_ov, n_sc, full, p)
    return Draft(full, regions, n_pairs, n_voting, checked, best, flagged, p)


def _regions(flagged, hits, looked, wins, n_ov, n_sc, full, p: DraftParams) -> list[Region]:
    """Boxes (full-resolution px) around connected groups of overlay cells: first the cells
    whose whole-shot overlay share passes ``accept_share`` (the drafted mask), then the rest."""
    share = n_ov / np.maximum(n_ov + n_sc, 1)
    accept = flagged & (share >= p.accept_share)
    k = 2 * max(0, p.close_cells) + 1
    kernel = np.ones((k, k), np.uint8)
    closed = cv2.morphologyEx(accept.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    n, lbl, _, _ = cv2.connectedComponentsWithStats(closed)
    for j in range(1, n):  # too few cells to draft: back to the candidates
        part = (lbl == j) & accept
        if part.sum() < p.min_cells:
            accept[part] = False
    f = full[0] / p.work_width * p.cell_px  # full-resolution px per cell
    out = []
    for cells, accepted in ((accept, True), (flagged & ~accept, False)):
        closed = cv2.morphologyEx(cells.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(closed)
        for j in range(1, n):
            x, y, bw, bh, _ = stats[j]
            part = (lbl == j) & cells
            if part.sum() * f * f < p.min_area * full[0] * full[1]:
                continue

            in_win = [bool((hit & part).any()) for hit in hits]
            seen = [bool((lk & part).any()) for lk in looked]
            x0, y0 = max(0, math.floor(x * f) - p.pad_px), max(0, math.floor(y * f) - p.pad_px)
            x1 = min(full[0], math.ceil((x + bw) * f) + p.pad_px)
            y1 = min(full[1], math.ceil((y + bh) * f) + p.pad_px)
            if x + bw == cells.shape[1]:  # the last whole cell: take the remainder to the edge
                x1 = full[0]
            if y + bh == cells.shape[0]:
                y1 = full[1]
            o, s = int(n_ov[part].sum()), int(n_sc[part].sum())
            out.append(
                Region(
                    box=(x0, y0, x1 - x0, y1 - y0),
                    area_px=int(round(part.sum() * f * f)),
                    windows=[wr for wr, hit in zip(wins, in_win, strict=True) if hit],
                    windows_checked=int(sum(seen)),
                    persistent=sum(in_win) >= p.persistent_share * max(1, sum(seen)),
                    overlay_share=round(o / max(1, o + s), 3),
                    accepted=accepted,
                )
            )
    return sorted(out, key=lambda r: (-r.accepted, -r.area_px))


def compare_masks(draft: np.ndarray, reference: np.ndarray) -> dict:
    """How a drafted mask (0 = overlay) agrees with an existing one: IoU of the excluded
    pixels, and the share of each one's excluded pixels the other also excludes."""
    a, b = draft == 0, reference == 0
    inter, union = int((a & b).sum()), int((a | b).sum())
    return {
        "iou": round(inter / union, 3) if union else None,
        "reference_covered": round(inter / int(b.sum()), 3) if b.any() else None,
        "draft_inside_reference": round(inter / int(a.sum()), 3) if a.any() else None,
    }
