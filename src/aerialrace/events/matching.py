"""One-to-one event matching by temporal IoU (proposal 7.2).

Pairs with IoU >= threshold are matched greedily in decreasing IoU; each candidate and each stop
is used at most once. Unmatched candidates (including extra candidates overlapping an already
matched stop) are false positives; unmatched stops are misses. Onset error is reported only for
matched pairs.
"""

from __future__ import annotations

import math

Interval = tuple[float, float]


def temporal_iou(a: Interval, b: Interval) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def match_events(
    cands: list[Interval], stops: list[Interval], iou_threshold: float = 0.3
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Return (matches [(cand, stop, iou)], unmatched candidates, unmatched stops)."""
    pairs = [(temporal_iou(c, s), i, j) for i, c in enumerate(cands) for j, s in enumerate(stops)]
    pairs = sorted((p for p in pairs if p[0] >= iou_threshold), reverse=True)
    used_c, used_s, matches = set(), set(), []
    for iou, i, j in pairs:
        if i not in used_c and j not in used_s:
            used_c.add(i)
            used_s.add(j)
            matches.append((i, j, iou))
    unmatched_c = [i for i in range(len(cands)) if i not in used_c]
    unmatched_s = [j for j in range(len(stops)) if j not in used_s]
    return sorted(matches), unmatched_c, unmatched_s


def event_metrics(
    cands: list[Interval], stops: list[Interval], iou_threshold: float, minutes: float
) -> dict:
    matches, fp, fn = match_events(cands, stops, iou_threshold)
    tp = len(matches)
    precision = tp / len(cands) if cands else math.nan
    recall = tp / len(stops) if stops else math.nan
    f1 = (
        2 * precision * recall / (precision + recall)
        if tp and math.isfinite(precision) and math.isfinite(recall)
        else (0.0 if (cands or stops) else math.nan)
    )
    onset = [cands[i][0] - stops[j][0] for i, j, _ in matches]
    end = [cands[i][1] - stops[j][1] for i, j, _ in matches]
    return {
        "stops": len(stops),
        "candidates": len(cands),
        "tp": tp,
        "fp": len(fp),
        "fn": len(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_alarms_per_min": len(fp) / minutes if minutes > 0 else math.nan,
        "onset_error_s": onset,
        "end_error_s": end,
        "mean_iou": sum(m[2] for m in matches) / tp if tp else math.nan,
        "matches": matches,
    }
