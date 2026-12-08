"""The tracker's box against the annotated target boxes (protocol section 7; tasks C-4, E-2).

On every annotated frame where the car is visible: IoU of the tracked box with the annotated one
(0 when the tracker has no box there), whether IoU >= ``IOU_TRACKED`` (the "tracked" criterion
also used by the failure taxonomy and by rq4_real's tracking-failure label), and the distance of
the two box centres in car sizes (only where the tracker has a box). Frames annotated as not
visible only count how often the tracker still reports a box there.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aerialrace.target_boxes import NOT_VISIBLE, BoxRow

IOU_TRACKED = 0.3


def _finite(b) -> bool:
    return b is not None and len(b) == 4 and bool(np.all(np.isfinite(np.asarray(b, float))))


def iou(a, b) -> float:
    """Intersection over union of two (x, y, w, h) boxes; 0 when either is missing or empty."""
    if not (_finite(a) and _finite(b)):
        return 0.0
    w = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    union = a[2] * a[3] + b[2] * b[3] - w * h
    return float(w * h / union) if union > 0 else 0.0


def centre_error(a, b) -> float:
    """Distance of the two box centres (px); NaN when either box is missing."""
    if not (_finite(a) and _finite(b)):
        return float("nan")
    return float(np.hypot(a[0] + a[2] / 2 - b[0] - b[2] / 2, a[1] + a[3] / 2 - b[1] - b[3] / 2))


def tracker_vs_boxes(
    tracked: np.ndarray,
    truth: dict[int, BoxRow],
    car_size_px: float,
    accepted: set[int] | None = None,
    iou_thr: float = IOU_TRACKED,
) -> tuple[pd.DataFrame, dict]:
    """Per annotated frame and in summary. ``tracked``: (n, 4) boxes per frame, NaN where the
    tracker reports none; ``truth``: frame -> annotated row (``TargetBoxes.truth``);
    ``accepted``: frames whose annotated box is the CSRT draft accepted unchanged (an IoU of 1
    by construction, so their share says how far the score leans on the pre-track)."""
    accepted = accepted or set()
    rows = []
    for f, r in sorted(truth.items()):
        if f >= len(tracked):
            continue
        b = tracked[f]
        has = _finite(b)
        if r.visibility == NOT_VISIBLE or r.box is None:
            rows.append({"frame": f, "t_s": r.t_s, "visibility": NOT_VISIBLE, "tracker_box": has})
            continue
        ce = centre_error(b, r.box)
        ce = None if not np.isfinite(ce) else ce
        rows.append(
            {
                "frame": f,
                "t_s": r.t_s,
                "visibility": r.visibility,
                "tracker_box": has,
                "iou": round(iou(b, r.box), 4),
                "centre_error_px": None if ce is None else round(ce, 2),
                "centre_error_car_sizes": None if ce is None else round(ce / car_size_px, 4),
                "accepted_draft": f in accepted,
            }
        )
    df = pd.DataFrame(rows)
    vis = df[df["visibility"] != NOT_VISIBLE] if len(df) else df
    hidden = df[df["visibility"] == NOT_VISIBLE] if len(df) else df
    n = int(len(vis))
    ious = vis["iou"].to_numpy(float) if n else np.zeros(0)
    ce = (
        pd.to_numeric(vis["centre_error_car_sizes"], errors="coerce").dropna().to_numpy(float)
        if n
        else np.zeros(0)
    )

    def rnd(v, k=4):
        return None if v is None or not np.isfinite(v) else round(float(v), k)

    summary = {
        "frames_visible": n,
        "frames_partial": int((vis["visibility"] == "partial").sum()) if n else 0,
        "frames_not_visible": int(len(hidden)),
        "tracker_box_share": rnd(vis["tracker_box"].mean()) if n else None,
        "iou_median": rnd(np.median(ious)) if n else None,
        "iou_mean": rnd(np.mean(ious)) if n else None,
        "iou_threshold": iou_thr,
        "share_iou_ge_threshold": rnd(np.mean(ious >= iou_thr)) if n else None,
        "centre_error_median_car_sizes": rnd(np.median(ce)) if len(ce) else None,
        "centre_error_p90_car_sizes": rnd(np.percentile(ce, 90)) if len(ce) else None,
        "tracker_box_when_not_visible": int(hidden["tracker_box"].sum()) if len(hidden) else 0,
        "accepted_draft_share": rnd(vis["accepted_draft"].mean()) if n else None,
        "car_size_px": rnd(car_size_px, 2),
    }
    return df, summary
