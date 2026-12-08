"""Aerial racing-car trajectory tracking and stop-candidate detection (EECE 5639).

Pipeline stages follow the project proposal (Section 5):

- ``registration`` Stage A: camera-motion estimation (masks, Shi-Tomasi + KLT, RANSAC homography,
  C1/C2/C3 composition, quality flags).
- ``reference``    Stage B: reference frame, ground-point proxy, units.
- ``tracking``     Stage C: CSRT car tracker, constant-velocity Kalman filter + RTS smoother.
- ``events``       Stage D: stop-candidate rule, exclusions, merging.
- ``synthetic``    Synthetic sequences with exact ground truth (Section 6.2).
- ``evaluation``   Metrics and one-to-one event matching (Section 7).
"""

__version__ = "0.1.0"
