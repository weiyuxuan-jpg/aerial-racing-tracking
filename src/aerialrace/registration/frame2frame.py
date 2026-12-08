"""Frame-to-frame camera-motion estimation H_{t-1<-t} from the static background (proposal 5.3).

Corners are detected and tracked on a downscaled copy (``work_scale``); every returned
homography, point and residual is in full-resolution pixels of the input video.

The chain (C1, and the prediction C2 starts from) always uses the fit, whatever its quality.
``registration.quality`` gives the quality flags that are reported (``PairResult.valid``, the
proposal's per-frame checks, feasibility). ``registration.quality_valid`` (optional, merged over
``quality``) decides whether the frame counts as registered, i.e. whether it gives C1 a
measurement (``PairResult.frame_valid``, tracking.kalman.split_on_invalid): a split cannot take
the step's error out of the chain, it only costs the measurement and a restart, so only clearly
broken steps should split (docs/a5_c1_quality.md). Without ``quality_valid`` the two are the
same, as before 2026-10-19.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .features import detect_corners, prepare_gray, track_klt
from .homography import describe, fit_homography, rescale


@dataclass
class PairResult:
    H: np.ndarray  # H_{t-1<-t}; identity when the fit failed
    fit_ok: bool
    n_tracked: int
    n_inliers: int
    inlier_ratio: float
    rms_px: float
    p_prev: np.ndarray  # matched points in frame t-1
    p_cur: np.ndarray  # matched points in frame t
    inliers: np.ndarray  # bool mask over the matches
    redetected: bool
    motion: dict[str, float]
    flags: list[str] = field(default_factory=list)  # failed registration.quality; empty = valid
    invalid_flags: list[str] = field(default_factory=list)  # failed registration.quality_valid

    @property
    def valid(self) -> bool:
        """The fit passed ``registration.quality`` (the reported per-frame checks)."""
        return not self.flags

    @property
    def frame_valid(self) -> bool:
        """The frame counts as registered (``registration.quality_valid``; A-1)."""
        return not self.invalid_flags


def quality_flags(res: PairResult, q: dict) -> list[str]:
    """Per-frame quality checks (proposal 5.3 step 5); failing any marks the frame invalid."""
    if not res.fit_ok:
        return ["fit_failed"]
    checks = {
        "few_inliers": res.n_inliers < q["min_inliers"],
        "low_inlier_ratio": res.inlier_ratio < q["min_inlier_ratio"],
        "high_residual": res.rms_px > q["max_rms_px"],
        "scale_jump": abs(res.motion["scale"] - 1) > q["max_scale_change"],
        "rotation_jump": abs(res.motion["rotation_deg"]) > q["max_rotation_deg"],
    }
    return [name for name, failed in checks.items() if failed]


class FrameToFrameRegistrar:
    """Stateful KLT + RANSAC estimator: call :meth:`start` on the first frame, then :meth:`step`.

    ``mask`` (full-resolution uint8, nonzero = usable background) excludes overlays and the
    dilated car box from detection and from the fit.
    """

    def __init__(self, reg_cfg: dict):
        self.cfg = reg_cfg
        self.s = reg_cfg["work_scale"]
        cols, rows = reg_cfg["grid"]
        self.per_cell = max(1, reg_cfg["max_corners"] // (cols * rows))
        self.prev: np.ndarray | None = None
        self.pts = np.empty((0, 2), np.float32)
        self.size = (0, 0)

    def _mask(self, mask: np.ndarray | None, gray: np.ndarray) -> np.ndarray | None:
        if mask is None:
            return None
        return cv2.resize(mask, gray.shape[::-1], interpolation=cv2.INTER_NEAREST)

    def _detect(self, gray, mask, existing=None) -> np.ndarray:
        c = self.cfg
        return detect_corners(
            gray,
            tuple(c["grid"]),
            self.per_cell,
            c["quality_level"],
            c["min_distance"],
            mask,
            existing,
        )

    def start(self, frame: np.ndarray, mask: np.ndarray | None = None) -> None:
        gray = prepare_gray(frame, self.s)
        self.size = (frame.shape[1], frame.shape[0])
        self.prev, self.pts = gray, self._detect(gray, self._mask(mask, gray))

    def step(self, frame: np.ndarray, mask: np.ndarray | None = None) -> PairResult:
        if self.prev is None:
            raise RuntimeError("call start() on the first frame before step()")
        c = self.cfg
        gray = prepare_gray(frame, self.s)
        m = self._mask(mask, gray)
        p_prev, p_cur = track_klt(
            self.prev,
            gray,
            self.pts,
            c["klt_win_size"],
            c["klt_max_level"],
            c.get("klt_fb_max_err_px"),
        )
        if m is not None and len(p_cur):
            keep = m[p_cur[:, 1].astype(int), p_cur[:, 0].astype(int)] > 0
            p_prev, p_cur = p_prev[keep], p_cur[keep]

        fit = fit_homography(p_cur, p_prev, c["ransac_reproj_threshold_px"], c["ransac_confidence"])
        H = np.eye(3) if fit.H is None else rescale(fit.H, self.s)

        # "every_frame": fresh corners for each pair, so the inlier ratio is not inflated by
        # pruning. "when_low": carry inliers forward and top up when too few survive.
        if c.get("redetect", "every_frame") == "every_frame":
            redetected, self.pts = True, self._detect(gray, m)
        else:
            survivors = p_cur[fit.inliers] if fit.H is not None else p_cur
            redetected = len(survivors) < c["min_corners_per_frame"]
            self.pts = self._detect(gray, m, survivors) if redetected else survivors
        self.prev = gray

        res = PairResult(
            H=H,
            fit_ok=fit.H is not None,
            n_tracked=len(p_cur),
            n_inliers=fit.n_inliers,
            inlier_ratio=fit.inlier_ratio,
            rms_px=fit.rms / self.s,
            p_prev=p_prev / self.s,
            p_cur=p_cur / self.s,
            inliers=fit.inliers,
            redetected=redetected,
            motion=describe(H, self.size),
        )
        res.flags = quality_flags(res, c["quality"])
        q_valid = c.get("quality_valid")
        res.invalid_flags = (
            quality_flags(res, c["quality"] | q_valid) if q_valid else list(res.flags)
        )
        return res
