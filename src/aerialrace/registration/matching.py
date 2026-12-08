"""Wide-baseline registration to a fixed reference by SIFT matching + RANSAC.

An extension in the proposal (5.7, ORB/SIFT re-matching). Here it supplies correspondences that
are independent of the KLT pipeline, used to score C0-C3 on real footage without ground truth.
"""

from __future__ import annotations

import cv2
import numpy as np

from .features import prepare_gray
from .homography import HomographyFit, fit_homography


class SiftReferenceRegistrar:
    def __init__(
        self,
        ref_frame: np.ndarray,
        work_scale: float,
        ratio: float = 0.75,
        threshold: float = 2.0,
        n_features: int = 4000,
        mask: np.ndarray | None = None,
    ):
        """``mask`` (full resolution, nonzero = usable background) keeps features off static
        overlays in the reference and in every frame; None = the whole frame."""
        self.s = work_scale
        self.ratio = ratio
        self.threshold = threshold
        self.sift = cv2.SIFT.create(nfeatures=n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        gray = prepare_gray(ref_frame, self.s)
        self.mask = (
            None
            if mask is None
            else cv2.resize(mask, gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
        )
        self.kp_ref, self.des_ref = self.sift.detectAndCompute(gray, self.mask)

    def matches(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Ratio-test SIFT matches ``(pts_frame, pts_ref)`` in full-resolution px (unfiltered)."""
        kp, des = self.sift.detectAndCompute(prepare_gray(frame, self.s), self.mask)
        if des is None or len(kp) < 2:
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        pairs = self.matcher.knnMatch(des, self.des_ref, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < self.ratio * p[1].distance]
        src = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 2) / self.s
        dst = np.float32([self.kp_ref[m.trainIdx].pt for m in good]).reshape(-1, 2) / self.s
        return src, dst

    def register(
        self, frame: np.ndarray, threshold: float | None = None
    ) -> tuple[HomographyFit, np.ndarray, np.ndarray]:
        """Estimate H_{r<-t} by RANSAC on SIFT matches; also return the matches it was fitted to.

        ``threshold`` is in work-scale px (default: the constructor's); everything returned,
        including ``fit.H`` and ``fit.rms``, is in full-resolution px.
        """
        src, dst = self.matches(frame)
        thr = (self.threshold if threshold is None else threshold) / self.s
        return fit_homography(src, dst, thr), src, dst
