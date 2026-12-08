"""Stratified reporting (task E-1; proposal 6.2, 7.2 RQ4): by vehicle stratum first, then by the
shot's condition tags.

Tags live in configs/splits.yaml, per shot: ``conditions: [pan, zoom, ...]`` from the vocabulary
below, with ``conditions_status: draft | confirmed``. Only confirmed tags stratify a result
table; a shot without them is "untagged". ``measured_conditions`` suggests tags from a shot's
registration (scripts/draft_condition_tags.py), for a person to confirm: occlusion needs the
target car and is never suggested.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CONDITION_TAGS = (
    "steady_follow",
    "pan",
    "zoom",
    "occlusion",
    "low_texture",
    "overlays",
    "parallax",
)
UNTAGGED = "untagged"
# thresholds for suggested tags (scripts/draft_condition_tags.py)
PAN_WIDTHS_PER_S = 0.05  # median frame-centre motion over the ground, in frame widths per s
ZOOM_LOG_PER_S = 0.01  # median |d ln(scale) / dt|
LOW_TEXTURE_INLIERS = 150  # median frame -> keyframe inliers
PARALLAX_RMS_PX = 1.0  # median frame-to-frame residual


def shot_conditions(shot) -> list[str]:
    """The shot's confirmed condition tags (empty when none, or when still a draft)."""
    info = getattr(shot, "info", {}) or {}
    if info.get("conditions_status") != "confirmed":
        return []
    tags = list(info.get("conditions") or [])
    bad = sorted(set(tags) - set(CONDITION_TAGS))
    if bad:
        raise ValueError(f"{shot.name}: unknown condition tag(s) {bad}; one of {CONDITION_TAGS}")
    return tags


def by_condition(df: pd.DataFrame, registry, shot_col: str = "shot") -> pd.DataFrame:
    """``df`` with a ``condition_tag`` column, one row per confirmed tag of the row's shot (a
    shot with several tags appears under each; "untagged" when none). Shots are looked up by
    name, or by the name before a ``_seg<k>`` / ``_masked`` suffix."""
    rows = []
    for _, r in df.iterrows():
        name = str(r[shot_col]).split("_seg")[0].replace("_masked", "")
        shot = registry.shots.get(name)
        tags = shot_conditions(shot) if shot is not None else []
        for tag in tags or [UNTAGGED]:
            rows.append(r.to_dict() | {"condition_tag": tag})
    return pd.DataFrame(rows)


def measured_conditions(
    per_frame: pd.DataFrame, H: np.ndarray, size: tuple[int, int], fps: float, has_overlay: bool
) -> dict:
    """Measures of one registered shot (compare_registration.py's per_frame.csv and C1 chain
    H_{r<-t}) and the tags they suggest."""
    w, h = size
    centre = np.array([w / 2, h / 2, 1.0])
    ok = np.isfinite(H[:, 0, 0])
    c = np.full((len(H), 2), np.nan)
    s = np.full(len(H), np.nan)
    for i in np.flatnonzero(ok):
        q = H[i] @ centre
        c[i] = q[:2] / q[2]
        s[i] = np.sqrt(abs(np.linalg.det(H[i][:2, :2] / H[i][2, 2])))
    pan = np.nanmedian(np.linalg.norm(np.diff(c, axis=0), axis=1)) * fps / w
    zoom = np.nanmedian(np.abs(np.diff(np.log(s)))) * fps
    inl = per_frame["key_inliers"].median() if "key_inliers" in per_frame else np.nan
    rms = per_frame["f2f_rms_px"].median() if "f2f_rms_px" in per_frame else np.nan
    tags = []
    if pan >= PAN_WIDTHS_PER_S:
        tags.append("pan")
    if zoom >= ZOOM_LOG_PER_S:
        tags.append("zoom")
    if np.isfinite(inl) and inl < LOW_TEXTURE_INLIERS:
        tags.append("low_texture")
    if has_overlay:
        tags.append("overlays")
    if np.isfinite(rms) and rms >= PARALLAX_RMS_PX:
        tags.append("parallax")
    if not {"pan", "zoom"} & set(tags):
        tags.append("steady_follow")
    return {
        "pan_widths_per_s": round(float(pan), 4),
        "zoom_log_per_s": round(float(zoom), 4),
        "key_inliers_median": None if not np.isfinite(inl) else float(inl),
        "f2f_rms_px_median": None if not np.isfinite(rms) else round(float(rms), 3),
        "overlay": has_overlay,
        "suggested": tags,
    }
