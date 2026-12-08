"""Tasks A-4 / A-5 (real part): registration fits scored against landmarks and the bound grid
(scripts/calibrate_real_registration.py)."""

import importlib.util
import sys

import numpy as np
import pandas as pd

from aerialrace.config import PROJECT_ROOT
from aerialrace.registration.homography import apply


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _shift(dx, dy):
    return np.array([[1.0, 0, dx], [0, 1.0, dy], [0, 0, 1.0]])


class FakeLandmarks:
    """Reference frame 0; keyframe f sees every landmark shifted by H_{f<-r} = shift(-f/48 * 10)."""

    reference = 0

    def __init__(self):
        g = [(x, y) for x in (100.0, 400, 700, 1000) for y in (100.0, 350, 600)]
        self.on_R = dict(enumerate(g))

    def H_r_f(self, f):  # true H_{r<-f}
        return _shift(10.0 * f / 48, 0)

    def landmarks_on(self, f):
        if f == 0:
            return dict(self.on_R)
        H = np.linalg.inv(self.H_r_f(f))
        return {i: tuple(apply(H, np.array([p]))[0]) for i, p in self.on_R.items()}

    def split_on(self, f):
        if f == 0:
            return dict.fromkeys(self.on_R, "reference")
        return {i: ("est" if i % 2 == 0 else "eval") for i in self.on_R}

    def t(self, f):
        return f / 24.0


def _rec(ls, anchor_off=0.0):
    """Registration records with exact fits, the anchor at 96 off by ``anchor_off`` px."""
    n = 97
    H1 = np.array([ls.H_r_f(i) for i in range(n)])
    sig = np.tile([500, 0.9, 1.0, 0.001, 0.05], (n, 1)).astype(float)
    sig[0] = np.nan
    sig[60, 2] = 3.0  # one high-residual C1 step inside the second link

    def fit(H, rms, flags=()):
        sig = {"n_inliers": 400, "inlier_ratio": 0.9, "overlap": 0.95, "correction_px": 1.0}
        return {"H": H.tolist(), "fit_ok": True, "rms_px": rms, "flags": list(flags), **sig}

    keys = []
    for f in (48, 96):
        link = np.linalg.inv(ls.H_r_f(f - 48)) @ ls.H_r_f(f)
        off = anchor_off if f == 96 else 0.0
        anchor = _shift(off, 0) @ ls.H_r_f(f)
        keys.append({"frame": f, "key": fit(link, 1.2),
                     "anchor": fit(anchor, 2.15 if f == 96 else 1.1,
                                   ["high_residual"] if f == 96 else [])})  # fmt: skip
    return {"H1": H1, "H2": H1.copy(), "step_sig": sig, "keys": keys}


def test_exact_fits_score_at_the_floor_and_rejected_anchor_is_kept_for_scoring():
    tool = _script("calibrate_real_registration")
    ls = FakeLandmarks()
    rows = tool.score_shot("fake", ls, [0, 48, 96], 0, 96, _rec(ls))
    kinds = [r["kind"] for r in rows]
    assert kinds == ["anchor", "key", "c1", "anchor", "key", "c1"]
    assert all(r["error_px"] < 1e-6 for r in rows)
    a96 = [r for r in rows if r["kind"] == "anchor" and r["frame"] == 96][0]
    assert a96["flags"] == "high_residual" and a96["rms_px"] == 2.15
    c1 = [r for r in rows if r["kind"] == "c1"]
    assert c1[0]["rms_px"] == 1.0 and c1[1]["rms_px"] == 3.0  # worst step of each link
    assert c1[0]["prev_floor_px"] == 0.0  # the first link starts at the reference
    # an anchor 4 px off scores 4 px
    rows = tool.score_shot("fake", ls, [0, 48, 96], 0, 96, _rec(ls, anchor_off=4.0))
    a96 = [r for r in rows if r["kind"] == "anchor" and r["frame"] == 96][0]
    assert abs(a96["error_px"] - 4.0) < 1e-6


def test_grid_relaxes_a_bound_that_only_flags_good_fits_and_keeps_one_that_catches_bad_ones():
    tool = _script("calibrate_real_registration")
    reg = {"direct": {"max_rms_px": 2.0}, "quality": {"max_rms_px": 2.0, "max_scale_change": 0.05,
           "max_rotation_deg": 2.0}}  # fmt: skip
    fits = pd.DataFrame({
        "kind": ["anchor", "anchor", "key", "c1", "c1", "c1"],
        "rms_px": [1.1, 2.15, 1.3, 1.0, 1.2, 3.6],
        "scale_change": [np.nan] * 3 + [0.001, 0.002, 0.003],
        "rotation_deg": [np.nan] * 3 + [0.1, 0.1, 0.1],
        "error_px": [0.3, 0.4, 0.5, 0.6, 0.7, 5.0],
    })  # fmt: skip
    fits["bad"] = fits["error_px"] > 2.0
    grid, chosen = tool.score_grid(fits, reg, 0.01)
    d = chosen["direct.max_rms_px"]  # no bad direct fit: the nearest value that flags no good one
    assert d["suggested"] == 2.5 and d["bad_fits"] == 0 and d["good_flagged"] == 0
    c = chosen["quality.max_rms_px"]  # the bad C1 link has the high residual: caught
    assert c["bad_caught"] == 1 and c["good_flagged"] == 0 and c["suggested"] == 2.0
    s = chosen["quality.max_scale_change"]  # nothing to catch, nothing flagged: stays
    assert s["suggested"] == 0.05
    cur = grid[(grid["block"] == "direct") & grid["current"]]
    assert int(cur["good_flagged"].iloc[0]) == 1  # 2.0 px rejects the good 2.15 px anchor
