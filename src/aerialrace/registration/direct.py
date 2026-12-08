"""Direct registration of a frame to a non-adjacent frame (keyframe or reference).

Warp-then-refine: the frame is first warped into the target with a predicted homography, then
corners of the target are tracked into the warped frame with KLT and a residual homography is
fitted by RANSAC (parametric alignment, Szeliski 9.2). The prediction only seeds the search: the
result depends on the two images, so its error does not accumulate along a chain. This is the
registration used by C2 (frame -> keyframe) and C3 (keyframe -> fixed reference).

Two sets of bounds judge a result. ``registration.direct`` decides whether the fit is used: a
chain keeps its prediction instead (``DirectResult.valid``). ``registration.direct_valid``
(optional, merged over ``direct``) decides whether the frame still counts as registered, i.e.
whether it gives a measurement (``DirectResult.frame_valid``, tracking.kalman.split_on_invalid).
Under motion blur a fit with few inliers can be biased, and chaining through it lets the bias
pile up from keyframe to keyframe, while under noise such a fit is only noisy: rejecting the fit
but keeping the frame serves both (docs/a4_direct_calibration.md). Without ``direct_valid`` the
two are the same, as before 2026-10-19.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .features import detect_corners, track_klt
from .homography import corner_error, fit_homography, rescale


@dataclass
class DirectResult:
    H: np.ndarray  # H_{target<-frame}, full-resolution px; the prediction if the fit failed
    fit_ok: bool
    n_tracked: int
    n_inliers: int
    inlier_ratio: float
    rms_px: float  # full-resolution px
    overlap: float  # fraction of the target covered by the warped frame
    correction_px: float  # how far the refinement moved the prediction (corner error)
    flags: list[str] = field(default_factory=list)  # failed registration.direct
    invalid_flags: list[str] = field(default_factory=list)  # failed registration.direct_valid

    @property
    def valid(self) -> bool:
        """The fit passed ``registration.direct`` and is used (else the prediction is kept)."""
        return not self.flags

    @property
    def frame_valid(self) -> bool:
        """The frame counts as registered (``registration.direct_valid``; A-1)."""
        return not self.invalid_flags


class DirectRegistrar:
    def __init__(self, reg_cfg: dict):
        self.cfg = reg_cfg
        self.s = reg_cfg["work_scale"]
        cols, rows = reg_cfg["grid"]
        self.per_cell = max(1, reg_cfg["max_corners"] // (cols * rows))
        S = np.diag([self.s, self.s, 1.0])
        self.S, self.S_inv = S, np.linalg.inv(S)

    def register(
        self,
        target_gray: np.ndarray,
        frame_gray: np.ndarray,
        H_pred: np.ndarray,
        target_mask: np.ndarray | None = None,
    ) -> DirectResult:
        """Estimate H_{target<-frame}. Both images at ``work_scale``; ``H_pred`` in full-res px.

        ``target_mask`` (any resolution, nonzero = usable) keeps corners off the target's
        overlays and moving car.
        """
        c, q = self.cfg, self.cfg["direct"]
        h, w = target_gray.shape
        Hw = self.S @ H_pred @ self.S_inv  # frame -> target, work coordinates
        warped = cv2.warpPerspective(frame_gray, Hw, (w, h), flags=cv2.INTER_LINEAR)
        cover = cv2.warpPerspective(np.full(frame_gray.shape, 255, np.uint8), Hw, (w, h))
        cover = cv2.erode(cover, np.ones((2 * c["klt_win_size"] + 1,) * 2, np.uint8))
        overlap = float(np.count_nonzero(cover)) / cover.size
        if target_mask is not None:
            cover &= cv2.resize(target_mask, (w, h), interpolation=cv2.INTER_NEAREST)

        pts = detect_corners(
            target_gray,
            tuple(c["grid"]),
            self.per_cell,
            c["quality_level"],
            c["min_distance"],
            cover,
        )
        p_t, p_w = track_klt(
            target_gray,
            warped,
            pts,
            c["klt_win_size"],
            c["klt_max_level"],
            c.get("klt_fb_max_err_px"),
        )
        fit = fit_homography(p_w, p_t, c["ransac_reproj_threshold_px"], c["ransac_confidence"])

        size = (int(round(w / self.s)), int(round(h / self.s)))
        if fit.H is None:
            H = H_pred
        else:
            H = rescale(fit.H @ Hw, self.s)
        res = DirectResult(
            H=H,
            fit_ok=fit.H is not None,
            n_tracked=len(p_t),
            n_inliers=fit.n_inliers,
            inlier_ratio=fit.inlier_ratio,
            rms_px=fit.rms / self.s,
            overlap=overlap,
            correction_px=corner_error(H, H_pred, size),
        )
        res.flags = direct_flags(res, q)
        q_valid = c.get("direct_valid")
        res.invalid_flags = direct_flags(res, q | q_valid) if q_valid else list(res.flags)
        return res


def direct_flags(res: DirectResult, q: dict) -> list[str]:
    if not res.fit_ok:
        return ["fit_failed"]
    checks = {
        "low_overlap": res.overlap < q["min_overlap"],
        "few_inliers": res.n_inliers < q["min_inliers"],
        "low_inlier_ratio": res.inlier_ratio < q["min_inlier_ratio"],
        "high_residual": res.rms_px > q["max_rms_px"],
        "large_correction": res.correction_px > q["max_correction_px"],
    }
    return [name for name, failed in checks.items() if failed]
