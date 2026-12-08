"""The fixed track reference R of a real shot, and H_{R<-r} (task B-3; proposal 6.3, 7.1).

Every condition maps image measurements into the registration reference keyframe r (Stage A:
the first frame of the shot's segment); one fixed transform H_{R<-r} then carries r into R,
where ground truth lives (Eq. 7: p^R_t = H_{R<-r} H^_{r<-t} g_t). By default R is the shot's
first keyframe, i.e. r itself, and H_{R<-r} = I. When R is another image (a licensed orthophoto
or track map, or another keyframe), H_{R<-r} is fitted to estimation landmarks seen in both, so
real-data scores are always reported in R's coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from aerialrace.evaluation.landmarks import MIN_EST, fit_G, point_errors


@dataclass
class ReferenceFrame:
    name: str  # e.g. "shot01 keyframe 0"
    H_R_r: np.ndarray = field(default_factory=lambda: np.eye(3))
    units: str = "px_R"  # full-resolution pixels of R (metres only with a metric calibration)
    source: str = "identity: R is the registration reference keyframe"
    fit_points: int = 0
    fit_rms_px: float = float("nan")

    @classmethod
    def for_shot(
        cls,
        shot: str,
        reference_frame: int,
        registration_first: int,
        on_r: dict[int, tuple[float, float]] | None = None,
        on_R: dict[int, tuple[float, float]] | None = None,
    ) -> ReferenceFrame:
        """R = the annotations' reference keyframe. When the registration starts on that frame,
        H_{R<-r} = I; otherwise it is fitted to the landmarks both frames show (``on_r``: on the
        registration reference frame r, ``on_R``: on R), and an error if they are too few."""
        if reference_frame == registration_first:
            return cls(f"{shot} keyframe {reference_frame}")
        shared = sorted(set(on_r or {}) & set(on_R or {}))
        if len(shared) < MIN_EST:
            raise ValueError(
                f"{shot}: R is keyframe {reference_frame} but the registration starts at frame "
                f"{registration_first}; H_R<-r needs >= {MIN_EST} landmarks on both "
                f"(have {len(shared)})"
            )
        src = np.array([on_r[i] for i in shared])
        dst = np.array([on_R[i] for i in shared])
        H = fit_G(src, dst)
        e = point_errors(H, src, dst)
        return cls(
            f"{shot} keyframe {reference_frame}",
            H,
            source=f"fitted on {len(shared)} landmarks of frame {registration_first} and R",
            fit_points=len(shared),
            fit_rms_px=float(np.sqrt(np.mean(e**2))),
        )

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "units": self.units,
            "source": self.source,
            "H_R_r": np.round(self.H_R_r, 8).tolist(),
            "fit_points": self.fit_points,
            "fit_rms_px": None if not np.isfinite(self.fit_rms_px) else round(self.fit_rms_px, 3),
        }
