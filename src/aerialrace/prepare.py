"""Prepare a new video for the real-footage pipeline (``scripts/prepare_video.py``).

What it does:

* **Video check.** Reads the video once: metadata, how many frames decode, timestamps, abrupt
  picture changes (possible cuts) and repeated frames (screen recordings repeat frames).
* **Registration check.** At representative frames, registers short windows with the project's
  own frame-to-frame registration (the ``registration`` config) and reports how well those
  parameters fit this video. This checks the parameters; it does not tune them. The pipeline still
  computes its registration at run time with the same parameters.
* **Moving-object candidates.** Motion-compensated frame differencing, the idea behind
  ``tracking.reacquire``'s motion source: blobs that move against the camera-compensated
  background. **This is not a car detector.** The project has no trained detection model: none
  is installed and none is downloaded here. A candidate may be a car, a person, dust, shaken
  vegetation or a registration error; a car that stands still or is hidden yields none. The
  ``motion`` score is motion evidence, not a probability that the blob is a car.
* **Overlay candidates.** Broadcast graphics (logos, clocks): edges that stay at the same screen
  pixels while the picture behind them changes.

``scripts/prepare_video.py`` turns these into a config draft (``real_shots`` entries in the
existing format, one target each), previews and a report.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from aerialrace.registration.frame2frame import FrameToFrameRegistrar
from aerialrace.registration.homography import describe
from aerialrace.video import iter_frames, probe

Box = tuple[float, float, float, float]


# ---------------------------------------------------------------- video check and scan


@dataclass
class VideoCheck:
    path: str
    readable: bool
    width: int
    height: int
    fps_header: float
    frames_header: int
    frames_decoded: int
    duration_s: float
    fps_timestamps: float | None
    timestamp_jitter_ms: float | None
    issues: list[str] = field(default_factory=list)


@dataclass
class Scan:
    check: VideoCheck
    diff: np.ndarray  # mean absolute grey difference to the previous frame (thumbnail); NaN at 0
    hist_corr: np.ndarray  # grey-histogram correlation with the previous frame; NaN at 0
    stack_idx: list[int]  # frames kept for the overlay search, evenly spaced
    stack: list[np.ndarray]  # those frames at ``stack_width`` (BGR)


def scan_video(
    path: str | Path, n_stack: int = 24, thumb_width: int = 160, stack_width: int = 960
) -> Scan:
    """One pass over every frame: decodability, timestamps, per-frame picture change, and an
    evenly spaced stack of small frames for the overlay search."""
    info = probe(path)
    issues = []
    if info.width <= 0 or info.height <= 0:
        issues.append("the container reports no frame size")
    hint = max(info.frame_count, 1)
    want = set(np.linspace(0, hint - 1, min(n_stack, hint)).round().astype(int).tolist())
    tw = thumb_width
    th = max(1, round(tw * info.height / max(info.width, 1)))
    sw = stack_width
    sh = max(1, round(sw * info.height / max(info.width, 1)))
    diff, corr, ts, stack_idx, stack = [], [], [], [], []
    prev = prev_hist = None
    n = 0
    for idx, t, frame in iter_frames(path):
        n += 1
        ts.append(t)
        thumb = cv2.cvtColor(
            cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
        )
        hist = cv2.calcHist([thumb], [0], None, [32], [0, 256])
        cv2.normalize(hist, hist)
        if prev is None:
            diff.append(np.nan)
            corr.append(np.nan)
        else:
            diff.append(float(np.mean(cv2.absdiff(thumb, prev))))
            corr.append(float(cv2.compareHist(hist, prev_hist, cv2.HISTCMP_CORREL)))
        prev, prev_hist = thumb, hist
        if idx in want:
            stack_idx.append(idx)
            stack.append(cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA))
    fps_ts = jitter = None
    if n >= 3:
        dt = np.diff(np.asarray(ts))
        dt = dt[dt > 0]
        if len(dt):
            fps_ts = float(1.0 / np.median(dt))
            jitter = float(np.std(dt) * 1000)
    if n == 0:
        issues.append("no frame could be decoded")
    elif info.frame_count and abs(n - info.frame_count) > max(2, 0.01 * info.frame_count):
        issues.append(f"the header says {info.frame_count} frames, {n} decoded")
    if fps_ts and info.fps and abs(fps_ts - info.fps) > 0.02 * info.fps:
        issues.append(f"timestamps give {fps_ts:.2f} fps, the header {info.fps:.2f} fps")
    if jitter is not None and info.fps and jitter > 0.25 * 1000 / info.fps:
        issues.append(f"irregular frame timing (std {jitter:.1f} ms)")
    fps = fps_ts or info.fps
    check = VideoCheck(
        path=str(path),
        readable=n > 0,
        width=info.width,
        height=info.height,
        fps_header=float(info.fps),
        frames_header=int(info.frame_count),
        frames_decoded=n,
        duration_s=float(n / fps) if fps else 0.0,
        fps_timestamps=fps_ts,
        timestamp_jitter_ms=jitter,
        issues=issues,
    )
    return Scan(check, np.asarray(diff, float), np.asarray(corr, float), stack_idx, stack)


def picture_changes(
    scan: Scan, dup_max: float = 0.15, cut_factor: float = 6.0, cut_min: float = 12.0
) -> dict:
    """Repeated frames and possible cuts.

    A frame counts as repeated when its thumbnail differs from the previous one by less than
    ``dup_max`` grey levels: a screen recording's repeated captures differ by 0-0.1, while a slow
    drone pan (shot01) still changes by >= 0.3. A frozen picture counts too. Possible cut: a change
    ``cut_factor`` x the median frame-to-frame change (at least ``cut_min``) together with a drop
    of the grey-histogram correlation. Candidates only: a fast pan or a flash can look the same."""
    d, c = scan.diff, scan.hist_corr
    ok = np.isfinite(d)
    if not ok.any():
        return {"median_change": None, "repeated_fraction": None, "cuts": []}
    med = float(np.median(d[ok]))
    thr = max(cut_factor * med, cut_min)
    cuts = []
    for i in np.flatnonzero(ok & (d > thr)):
        hc = float(c[i])
        if hc >= 0.7:
            continue
        conf = "high" if hc < 0.5 and d[i] > 2 * thr else "medium"
        cuts.append(
            {
                "frame": int(i),
                "change": round(float(d[i]), 1),
                "change_vs_median": round(float(d[i] / max(med, 1e-6)), 1),
                "hist_corr": round(hc, 2),
                "confidence": conf,
            }
        )
    return {
        "median_change": round(med, 2),
        "repeated_fraction": round(float(np.mean(d[ok] < dup_max)), 3),
        "cuts": cuts,
    }


def segments(n: int, cut_frames: list[int]) -> list[tuple[int, int]]:
    """[(first, last)] frame ranges between cuts (a cut frame starts a new segment)."""
    bounds = [0, *sorted(f for f in cut_frames if 0 < f < n), n]
    return [(a, b - 1) for a, b in zip(bounds[:-1], bounds[1:], strict=True) if b > a]


def sample_frames(segs: list[tuple[int, int]], n_samples: int, need_before: int) -> list[int]:
    """Up to ``n_samples`` frames spread over the segments in proportion to their length, each
    with ``need_before`` frames of the same segment before it (for differencing)."""
    usable = [(a + need_before, b) for a, b in segs if b - a >= need_before]
    total = sum(b - a + 1 for a, b in usable)
    if not total:
        return []
    out = []
    for a, b in usable:
        k = max(1, round(n_samples * (b - a + 1) / total))
        out += np.linspace(a, b, k + 2)[1:-1].round().astype(int).tolist() if k else []
    return sorted(set(out))[: max(n_samples, 1)]


# ---------------------------------------------------------------- overlays


@dataclass
class OverlayCandidate:
    box: Box  # full-resolution px
    confidence: float  # edge_persistence x picture_change (0-1)
    edge_persistence: float  # share of the stack in which the box's edges sit at the same pixels
    picture_change: float  # how much the rest of the picture changes over the stack (0-1)


def overlay_candidates(
    stack: list[np.ndarray],
    full_size: tuple[int, int],
    min_persistence: float = 0.8,
    min_area: float = 3e-4,
    max_area: float = 0.08,
) -> tuple[list[OverlayCandidate], float]:
    """Broadcast graphics: edges that sit at the same screen pixels in most frames of ``stack``
    while the picture changes. Edge persistence also finds semi-transparent logos, whose pixels
    change with the background (solberg_crash's RTBF and WRC logos: temporal grey std 17-28, as
    high as the scene) but whose letter outlines stay put. Returns the candidates (strongest
    first) and the median temporal grey std of the picture. With a still camera the scene's edges
    stay put too, so every confidence is scaled down by ``picture_change``.

    Checked on two clips only: the two solberg_crash logos score 0.96-0.99, while on the pilot
    clip (no overlays; a slowly drifting drone) three scene regions reach 0.85-0.88. So a
    candidate is a suggestion for a person, never a confirmed overlay."""
    if len(stack) < 4:
        return [], 0.0
    g = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in stack])
    med_std = float(np.median(g.astype(np.float32).std(axis=0)))
    change = min(1.0, med_std / 12.0)
    one = np.ones((3, 3), np.uint8)
    persist = np.mean([cv2.dilate(cv2.Canny(f, 50, 150), one) > 0 for f in g], axis=0)
    h, w = persist.shape
    keep = (persist >= min_persistence).astype(np.uint8)
    k = max(3, int(round(w / 60)) | 1)
    mask = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask)
    fx, fy = full_size[0] / w, full_size[1] / h
    out = []
    for j in range(1, n):
        x, y, bw, bh, area = stats[j]
        if area < min_area * w * h or bw * bh > max_area * w * h:
            continue
        if bw > 0.6 * w or bh > 0.6 * h or min(bw, bh) < 4:
            continue
        inside = (lbl[y : y + bh, x : x + bw] == j) & (keep[y : y + bh, x : x + bw] > 0)
        strength = float(persist[y : y + bh, x : x + bw][inside].mean()) if inside.any() else 0.0
        pad = 0.08 * max(bw, bh)
        x0, y0 = max(0.0, (x - pad) * fx), max(0.0, (y - pad) * fy)
        x1, y1 = min(full_size[0], (x + bw + pad) * fx), min(full_size[1], (y + bh + pad) * fy)
        out.append(
            OverlayCandidate(
                _round_box((x0, y0, x1 - x0, y1 - y0)),
                round(strength * change, 2),
                round(strength, 2),
                round(change, 2),
            )
        )
    return sorted(out, key=lambda o: -o.confidence), med_std


def overlay_mask(shape: tuple[int, int], boxes: list[Box]) -> np.ndarray | None:
    """uint8 mask, 255 = usable background, 0 = inside an overlay box (None without boxes)."""
    if not boxes:
        return None
    m = np.full(shape, 255, np.uint8)
    for x, y, w, h in boxes:  # clamp first: a negative slice start would count from the far edge
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(shape[1], int(math.ceil(x + w))), min(shape[0], int(math.ceil(y + h)))
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] = 0
    return m


# ---------------------------------------------------------------- moving-object candidates


@dataclass
class MotionCandidate:
    frame: int
    box: Box  # full-resolution px
    motion: float  # mean difference / threshold inside the blob (> 1); motion evidence only
    persistent: bool  # also found one frame earlier, where the background motion puts it
    speed_px_per_frame: float | None  # own motion against the background, full-resolution px
    size_px: float  # sqrt(w h)


@dataclass
class SampleResult:
    frame: int
    candidates: list[MotionCandidate]
    pairs: list[dict]  # frame-to-frame registration of the window: quality and camera motion
    note: str = ""


def _lab(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 1.0)


def _chain(steps: list[np.ndarray | None], a: int, b: int) -> np.ndarray | None:
    """H_{b<-a} for a < b from steps[i] = H_{i-1<-i} (None if a step failed)."""
    H = np.eye(3)
    for i in range(a + 1, b + 1):
        if steps[i] is None:
            return None
        H = H @ steps[i]  # H_{a<-i}
    Hi = np.linalg.inv(H)
    return Hi / Hi[2, 2]


def motion_map(small: list[np.ndarray], steps, j: int, gap: int, scale: float):
    """Per-pixel minimum Lab difference of frame j against j-gap and j-2gap, each warped into j
    by the background's homographies (``steps`` in full-resolution px, frames at ``scale``);
    the blob threshold; and the mask of pixels all three frames cover."""
    S = np.diag([scale, scale, 1.0])
    Si = np.linalg.inv(S)
    h, w = small[j].shape[:2]
    cur = _lab(small[j])
    valid = np.ones((h, w), bool)
    out = None
    for g in (gap, 2 * gap):
        H = _chain(steps, j - g, j)
        if H is None:
            return None, math.nan, None
        Hs = S @ H @ Si
        prev = cv2.warpPerspective(small[j - g], Hs, (w, h), flags=cv2.INTER_LINEAR)
        inside = cv2.warpPerspective(np.ones((h, w), np.uint8), Hs, (w, h), flags=cv2.INTER_NEAREST)
        valid &= inside > 0
        d = np.linalg.norm(cur - _lab(prev), axis=2)
        out = d if out is None else np.minimum(out, d)
    if not valid.any():
        return None, math.nan, None
    out[~valid] = 0.0
    thr = max(12.0, 4.0 * float(np.median(out[valid])))
    return out, thr, valid


def blobs(
    m,
    thr,
    valid,
    scale: float,
    blocked: np.ndarray | None,
    min_area_px: float,
    max_area_frac: float,
) -> list[tuple[Box, float]]:
    """Blobs above ``thr`` (closed with a kernel ~1/240 of the width), away from the edge of the
    covered region and from blocked pixels (overlays); box from the moments of the strong part
    (above 2 x thr) as in ``tracking.reacquire``. Returns (full-resolution box, motion score)."""
    h, w = m.shape
    b = (m > thr) & valid
    if blocked is not None:
        b &= blocked > 0
    ks = max(3, int(round(w / 240)) | 1)
    b = cv2.morphologyEx(b.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((ks, ks), np.uint8))
    inner = cv2.erode(valid.astype(np.uint8), np.ones((2 * ks + 1, 2 * ks + 1), np.uint8)) > 0
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(b)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < min_area_px or bw * bh > max_area_frac * w * h:
            continue
        comp = lbl[y : y + bh, x : x + bw] == i
        if not inner[y : y + bh, x : x + bw][comp].all():
            continue  # touches the edge of the covered region: warping, not motion
        sub = m[y : y + bh, x : x + bw]
        wgt = np.where(comp, np.maximum(sub - 2 * thr, 0.0), 0.0)
        e = float(wgt.sum())
        if e > 0:
            ys, xs = np.mgrid[0:bh, 0:bw]
            cx, cy = float((wgt * xs).sum() / e), float((wgt * ys).sum() / e)
            sx = math.sqrt(float((wgt * (xs - cx) ** 2).sum() / e))
            sy = math.sqrt(float((wgt * (ys - cy) ** 2).sum() / e))
            ww, hh = max(2 * math.sqrt(3) * sx, 2.0), max(2 * math.sqrt(3) * sy, 2.0)
            box = (x + cx - ww / 2, y + cy - hh / 2, ww, hh)
        else:
            box = (float(x), float(y), float(bw), float(bh))
        score = float(sub[comp].mean() / thr)
        out.append((tuple(v / scale for v in box), score))
    return out


def _centre(b: Box) -> np.ndarray:
    return np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])


def analyse_sample(
    path: str | Path,
    t: int,
    reg_cfg: dict,
    overlays: list[Box],
    gap: int = 3,
    work_width: int = 1280,
    max_candidates: int = 8,
    min_area_px: float = 12.0,
    max_area_frac: float = 0.05,
    min_size_frac: float = 0.004,
) -> SampleResult:
    """Moving-object candidates at frame ``t`` (and their persistence from ``t-1``), and the
    configured frame-to-frame registration's quality and camera motion over the window.

    Blobs smaller than ``min_size_frac`` of the frame width (sqrt of the box area) are dropped.
    Known blind spots: a car that stands still; and a large car with uniform paint that moves
    little relative to its own size, which differs from its earlier position only along its
    edges (on solberg_crash at frame 222 no blob covers the car)."""
    first = t - 2 * gap - 1
    frames = [f for _, _, f in iter_frames(path, start=max(first, 0), stop=t + 1)]
    if first < 0 or len(frames) < 2 * gap + 2:
        return SampleResult(t, [], [], "not enough frames before this one")
    full = (frames[0].shape[1], frames[0].shape[0])
    mask = overlay_mask(frames[0].shape[:2], overlays)
    # the motion search also skips a margin around each overlay: logo halos and anti-aliasing
    padded = [(x - 0.25 * w, y - 0.25 * h, 1.5 * w, 1.5 * h) for x, y, w, h in overlays]
    motion_mask = overlay_mask(frames[0].shape[:2], padded)
    reg = FrameToFrameRegistrar(reg_cfg)
    reg.start(frames[0], mask)
    steps: list[np.ndarray | None] = [None]
    pairs = []
    for k, f in enumerate(frames[1:], start=1):
        pr = reg.step(f, mask)
        steps.append(pr.H if pr.fit_ok else None)
        d = describe(pr.H, full) if pr.fit_ok else {}
        pairs.append(
            {
                "frame": first + k,
                "fit_ok": bool(pr.fit_ok),
                "inlier_ratio": round(float(pr.inlier_ratio), 3),
                "rms_px": round(float(pr.rms_px), 2) if math.isfinite(pr.rms_px) else None,
                "flags": list(pr.flags),
                "zoom_per_frame": round(abs(1.0 / d["scale"] - 1.0), 4) if d else None,
                "rotation_deg_per_frame": round(abs(d["rotation_deg"]), 3) if d else None,
                "shift_px_per_frame": round(d["shift_px"], 1) if d else None,
            }
        )
    scale = min(1.0, work_width / full[0])
    small = [cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for f in frames]
    blocked = None
    if motion_mask is not None:
        blocked = cv2.resize(motion_mask, small[0].shape[1::-1], interpolation=cv2.INTER_NEAREST)
    found = {}
    for j in (len(frames) - 1, len(frames) - 2):
        m, thr, valid = motion_map(small, steps, j, gap, scale)
        found[j] = (
            [] if m is None else blobs(m, thr, valid, scale, blocked, min_area_px, max_area_frac)
        )
    last, before = len(frames) - 1, len(frames) - 2
    step = steps[last]  # H_{t-1<-t}
    carry = None if step is None else np.linalg.inv(step)
    cands = []
    min_size = max(8.0, min_size_frac * full[0])
    for box, score in found[last]:
        c = _centre(box)
        size = math.sqrt(box[2] * box[3])
        if size < min_size:
            continue  # specks: compression noise, leaves, people far away
        best, speed = None, None
        if carry is not None:
            for pbox, _ in found[before]:
                p = carry @ np.array([*_centre(pbox), 1.0])
                p = p[:2] / p[2]
                dist = float(np.linalg.norm(c - p))
                ratio = math.sqrt(pbox[2] * pbox[3]) / max(size, 1e-6)
                if (
                    dist < 0.75 * max(box[2], box[3])
                    and 0.5 <= ratio <= 2.0
                    and (best is None or dist < best)
                ):
                    best, speed = dist, dist
        cands.append(
            MotionCandidate(
                t,
                _round_box(box),
                round(score, 2),
                best is not None,
                None if speed is None else round(speed, 1),
                round(size, 1),
            )
        )
    cands.sort(key=lambda c: (not c.persistent, -c.motion))
    return SampleResult(t, cands[:max_candidates], pairs)


# ---------------------------------------------------------------- summaries and suggestions


def registration_summary(samples: list[SampleResult], quality: dict) -> dict:
    """How the configured frame-to-frame registration did on the sampled windows."""
    pairs = [p for s in samples for p in s.pairs]
    if not pairs:
        return {"pairs": 0}
    ok = [p for p in pairs if p["fit_ok"]]

    def med(key):
        v = [p[key] for p in ok if p[key] is not None]
        return round(float(np.median(v)), 4) if v else None

    flags: dict[str, int] = {}
    for p in pairs:
        for f in p["flags"]:
            flags[f] = flags.get(f, 0) + 1
    return {
        "pairs": len(pairs),
        "fit_failed": len(pairs) - len(ok),
        "inlier_ratio_median": med("inlier_ratio"),
        "inlier_ratio_min": round(min(p["inlier_ratio"] for p in pairs), 3),
        "rms_px_median": med("rms_px"),
        "rms_px_max": max((p["rms_px"] for p in ok if p["rms_px"] is not None), default=None),
        "zoom_per_frame_median": med("zoom_per_frame"),
        "rotation_deg_per_frame_median": med("rotation_deg_per_frame"),
        "shift_px_per_frame_median": med("shift_px_per_frame"),
        "flag_counts": flags,
        "quality_thresholds": quality,
        "valid_fraction": round(sum(not p["flags"] for p in pairs) / len(pairs), 3),
    }


def suggest_reference(reg: dict, zoom_max: float = 0.005, rot_max: float = 0.2) -> tuple[str, str]:
    """``local`` when the camera zooms or rolls fast (the chain into frame 0 degenerates, as on
    solberg_crash); ``frame0`` otherwise. A suggestion from sampled windows only."""
    z, r = reg.get("zoom_per_frame_median"), reg.get("rotation_deg_per_frame_median")
    if z is None or r is None:
        return "frame0", "no registration measurement: default kept"
    if z > zoom_max or r > rot_max:
        return "local", (
            f"median zoom {z * 100:.2f} %/frame or roll {r:.2f} deg/frame on the sampled "
            f"windows exceeds {zoom_max * 100:.1f} % / {rot_max} deg"
        )
    return "frame0", f"median zoom {z * 100:.2f} %/frame and roll {r:.2f} deg/frame are small"


def suggest_targets(
    samples: list[SampleResult], max_targets: int = 4
) -> tuple[int | None, list[MotionCandidate]]:
    """The earliest sampled frame with a persistent candidate (else with any candidate), and up to
    ``max_targets`` non-overlapping candidates there, strongest first. Suggestions only."""
    for want_persistent in (True, False):
        for s in sorted(samples, key=lambda s: s.frame):
            c = [x for x in s.candidates if x.persistent or not want_persistent]
            if c:
                keep: list[MotionCandidate] = []
                for x in c:
                    if all(_iou(x.box, k.box) < 0.1 for k in keep):
                        keep.append(x)
                return s.frame, keep[:max_targets]
    return None, []


def _iou(a: Box, b: Box) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _round_box(b) -> Box:
    return tuple(round(float(v), 1) for v in b)


def as_dict(x) -> dict:
    return asdict(x)
