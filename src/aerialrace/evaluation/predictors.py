"""Do quality signals predict failures? (RQ4; tasks E-3 and the synthetic sweep.)"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import rankdata


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """ROC AUC = P(score of a failure frame > score of a good frame), ties count half."""
    score, label = np.asarray(score, float), np.asarray(label, float)
    ok = np.isfinite(score) & np.isfinite(label)
    s, y = score[ok], label[ok].astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return math.nan
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
