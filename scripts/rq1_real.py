"""RQ1 on real footage against annotated landmarks (task A-3, with B-3's reference frame R).

    python scripts/rq1_real.py [--shot NAME ... | --split dev|test|all [--stratum S]] [--test-shot]
                               [--include-unreviewed]

For each shot: the reviewed keyframes of data/annotations/<shot>/ (task 0-6) and the registration
of scripts/compare_registration.py (outputs/rq1/<shot>[_seg<k>][_masked]/homographies.npz: H_{r<-t}
for C1, C2, C3 per frame; run it first, with the same registration settings). On each keyframe
(``aerialrace.evaluation.landmarks``):

- G_{R<-t} is fitted on the estimation landmarks only, and its own error on the evaluation
  landmarks is the error floor;
- each condition's transfer error ||H_{R<-r} H^_{r<-t} x_t - x_R|| is scored on the evaluation
  landmarks only (median and max; C0: H^ = I; C3 only on anchored frames, with its coverage);
- the registration quality of that frame (frame -> keyframe inlier ratio, validity) and the
  SIFT proxy error of compare_registration.py at the nearest evaluation (to check the proxy).

Drift rate = least-squares slope of the median error vs time. R is the annotations' reference
keyframe (B-3: H_{R<-r} = I when the registration starts there, else fitted on landmarks).
Results are per shot and per stratum, never pooled across strata.

``--include-unreviewed`` scores keyframes that are not reviewed yet (a dry run of the pipeline,
written to outputs/rq1_real_draft/ and marked DRAFT everywhere): never a result.

Outputs (outputs/rq1_real/<shot>/): per_keyframe.csv, drift_curves.png, summary.json; and
outputs/rq1_real/{shots.csv, strata.csv, by_condition.csv}, aggregated per stratum and split role
(dev and test shots are never pooled).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.evaluation.landmarks import drift_rate, reference_positions, score_keyframe
from aerialrace.evaluation.strata import by_condition
from aerialrace.landmarks import LandmarkSet
from aerialrace.reference.frame import ReferenceFrame
from aerialrace.registration.chains import CONDITIONS
from aerialrace.shots import (
    ShotRegistryError,
    config_digest,
    load_shots,
    shot_mask,
    shot_segments,
    split_info,
    use_shot,
)
from aerialrace.video import probe
from aerialrace.viz import CONDITION_COLOURS, INK, MUTED, SURFACE, style_axes

ALL = ("C0", *CONDITIONS)
NAMES = {"C0": "C0 no compensation", "C1": "C1 frame-to-frame chain", "C2": "C2 keyframe chain",
         "C3": "C3 anchored to R"}  # fmt: skip
ANNOTATIONS = "data/annotations"


def registration_tag(name: str, k: int, n_segments: int, masked: bool) -> str:
    """The folder compare_registration.py writes for segment k of a shot."""
    return name + (f"_seg{k}" if n_segments > 1 else "") + ("_masked" if masked else "")


def load_registration(folder: Path, reg_cfg: dict, allow_stale: bool) -> dict:
    """H_{r<-t} per condition, per-frame quality, SIFT proxy errors and the run's summary."""
    if not (folder / "homographies.npz").exists():
        raise SystemExit(f"no {folder}/homographies.npz: run scripts/compare_registration.py first")
    summary = json.loads((folder / "summary.json").read_text())
    digest = summary.get("registration_digest")
    if digest != config_digest(reg_cfg) and not allow_stale:
        raise SystemExit(
            f"{folder}: registered with other settings ({digest or 'no digest: before 2026-12'}); "
            "rerun scripts/compare_registration.py (or --allow-stale for a dry run)"
        )
    for f in ("homographies.npz", "per_frame.csv", "drift_eval.csv", "summary.json"):
        runinfo.note_input(folder / f)
    with np.load(folder / "homographies.npz") as d:
        H = {c: d[f"H_ref_from_t_{c}"] for c in CONDITIONS}
    return {
        "H": H,
        "per_frame": pd.read_csv(folder / "per_frame.csv"),
        "proxy": pd.read_csv(folder / "drift_eval.csv"),
        "summary": summary,
        "stale": digest != config_digest(reg_cfg),
    }


def score_segment(shot, ls: LandmarkSet, frames: list[int], first: int, last: int, rg: dict):
    """Rows of per_keyframe.csv for the keyframes inside one registered segment."""
    inside = [f for f in frames if first <= f <= last]
    ref_frame = ReferenceFrame.for_shot(
        shot, ls.reference, first, ls.landmarks_on(first), ls.landmarks_on(ls.reference)
    )
    keyframes = {f: ls.landmarks_on(f) for f in inside if f != ls.reference}
    ref = reference_positions(
        ls.landmarks_on(ls.reference), keyframes, {f: ls.split_on(f) for f in keyframes}
    )
    pf = rg["per_frame"].set_index("frame")
    proxy = rg["proxy"]
    rows = []
    for f in sorted(keyframes):
        i = f - first
        H = {"C0": np.eye(3), **{c: rg["H"][c][i] for c in CONDITIONS}}
        sc = score_keyframe(f, ls.t(f), keyframes[f], ls.split_on(f), ref, H, ref_frame.H_R_r)
        if sc is None:
            rows.append({"frame": f, "t_s": ls.t(f), "scored": False,
                         "why": "fewer than 5 estimation or 3 evaluation landmarks with an R "
                                "position"})  # fmt: skip
            continue
        q = pf.loc[f] if f in pf.index else None
        row = {
            "frame": f, "t_s": round(sc.t_s, 3), "scored": True, "why": "",
            "n_est": sc.n_est, "n_eval": sc.n_eval, "linked_eval_points": sc.linked,
            "link_floor_px": sc.link_floor_px, "floor_px": sc.floor_px,
            **{f"e_{c}": sc.errors_px[c] for c in ALL},
            **{f"max_{c}": sc.max_errors_px[c] for c in ALL},
            "C3_anchored": bool(np.isfinite(H["C3"]).all()),
            "key_inlier_ratio": None if q is None else q.get("key_inlier_ratio"),
            "registration_flags": None if q is None else (q.get("key_flags") or ""),
        }  # fmt: skip
        if len(proxy):
            near = proxy.iloc[(proxy["frame"] - f).abs().argmin()]
            row["proxy_frame"] = int(near["frame"])
            row |= {f"proxy_{c}": near.get(f"e_{c}") for c in ALL}
        rows.append(row)
    return rows, ref_frame


def condition_summary(df: pd.DataFrame) -> dict:
    s = df[df["scored"]]
    out = {}
    for c in ALL:
        e = s[f"e_{c}"].astype(float)
        ok = e.notna()
        out[c] = {
            "keyframes": int(ok.sum()),
            "median_px": _r(e[ok].median()),
            "max_px": _r(s.loc[ok, f"max_{c}"].astype(float).max()),
            "final_px": _r(e[ok].iloc[-1]) if ok.any() else None,
            "drift_rate_px_per_s": _r(drift_rate(s.loc[ok, "t_s"], e[ok])),
        }
        if f"proxy_{c}" in s:
            p = s.loc[ok, f"proxy_{c}"].astype(float)
            both = p.notna()
            out[c]["proxy_median_px"] = _r(p[both].median())
            out[c]["proxy_spearman"] = (
                _r(e[ok][both].corr(p[both], method="spearman")) if both.sum() >= 3 else None
            )
    return out


def _r(x, d=3):
    return None if x is None or not np.isfinite(x) else round(float(x), d)


def plot(df: pd.DataFrame, title: str, path: Path) -> None:
    s = df[df["scored"]]
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=SURFACE)
    ax.plot(s["t_s"], s["floor_px"], color=MUTED, lw=1, ls="--", label="floor: G on its own")
    for c in ALL:
        ax.plot(s["t_s"], s[f"e_{c}"], color=CONDITION_COLOURS[c], lw=2, marker="o", ms=4,
                label=NAMES[c])  # fmt: skip
    ax.set_yscale("symlog", linthresh=2.0)
    ax.set_xlabel("time since R (s)", fontsize=9)
    style_axes(ax, "landmark transfer error in R (px, median of the evaluation set)")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--shot", nargs="+", default=None)
    which.add_argument("--split", choices=("dev", "test", "all"), default=None)
    ap.add_argument("--stratum", default=None)
    ap.add_argument("--test-shot", action="store_true", help="allow test shots (frozen, logged)")
    ap.add_argument("--include-unreviewed", action="store_true", help="dry run: never a result")
    ap.add_argument("--allow-stale", action="store_true", help="dry run on an old registration")
    ap.add_argument("--no-mask", action="store_true", help="the registration ran with --no-mask")
    args = ap.parse_args()
    cfg = load_config(args.config)
    draft = args.include_unreviewed or args.allow_stale
    root = resolve(cfg["paths"]["outputs"]) / ("rq1_real_draft" if draft else "rq1_real")
    runinfo.configure(cfg, roots=[root], config_path=args.config, args=args)
    reg = load_shots()
    shots = (
        [reg.shots[n] for n in args.shot] if args.shot
        else reg.select(args.split or "dev", args.stratum)
    )  # fmt: skip
    rows_all, table = [], []
    for s in shots:
        try:  # task 0-7: a test shot only with --test-shot (frozen parameters), logged
            use_shot(reg, s.video, "evaluate", "rq1_real", cfg, args.test_shot)
        except ShotRegistryError as e:
            raise SystemExit(str(e)) from None
        ls = LandmarkSet.load(resolve(ANNOTATIONS) / s.name)
        frames = ls.keyframes if args.include_unreviewed else ls.usable_frames()
        if not frames:
            print(f"{s.name}: no reviewed keyframe yet (task 0-6); skipped")
            continue
        info = probe(resolve(s.video))
        segments = shot_segments(s, info.frame_count)
        masked = not args.no_mask and shot_mask(s, (info.width, info.height)) is not None
        for k, (first, last) in enumerate(segments):
            tag = registration_tag(s.name, k, len(segments), masked)
            rg = load_registration(resolve(cfg["paths"]["outputs"]) / "rq1" / tag,
                                   cfg["registration"], args.allow_stale)  # fmt: skip
            rows, ref_frame = score_segment(s.name, ls, frames, first, last, rg)
            if not rows:
                continue
            out = root / tag
            out.mkdir(parents=True, exist_ok=True)
            df = pd.DataFrame(rows)
            df.round(4).to_csv(out / "per_keyframe.csv", index=False)
            label = "DRAFT (unreviewed or stale): not a result. " if draft else ""
            plot(df, f"{label}{tag}: landmark transfer error vs time", out / "drift_curves.png")
            reviewed = set(ls.usable_frames())
            summary = {
                "shot": s.name, "segment": {"index": k, "first": first, "last": last},
                "split": split_info(s), "stratum": s.stratum, "draft": draft,
                "keyframes_scored": int(df["scored"].sum()),
                "keyframes_unreviewed_used": sorted(f for f in df["frame"] if f not in reviewed),
                "reference": ref_frame.as_dict(),
                "floor_px_median": _r(df.loc[df["scored"], "floor_px"].median()),
                "C3_coverage": rg["summary"].get("C3_coverage"),
                "registration": {
                    "folder": f"outputs/rq1/{tag}", "stale": rg["stale"],
                    "frame_to_keyframe": rg["summary"].get("frame_to_keyframe"),
                },
                "transfer_error": condition_summary(df),
                "notes": "Errors in px of R (full resolution), on evaluation landmarks only; "
                "G is fitted on estimation landmarks only. C3 only on anchored frames.",
            }  # fmt: skip
            (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
            rows_all.append(summary)
            for c, v in summary["transfer_error"].items():
                table.append({"shot": tag, "stratum": s.stratum, "role": s.role, "condition": c,
                              **v, "floor_px_median": summary["floor_px_median"],
                              "C3_coverage": summary["C3_coverage"]})  # fmt: skip
            print(f"{tag}: {summary['keyframes_scored']} keyframes scored; median error (px) "
                  + ", ".join(f"{c} {summary['transfer_error'][c]['median_px']}" for c in ALL)
                  + f"; floor {summary['floor_px_median']}")  # fmt: skip
    if not table:
        print("nothing scored: no shot has reviewed keyframes yet (task 0-6)")
        return 0
    root.mkdir(parents=True, exist_ok=True)
    shots_df = pd.DataFrame(table)
    shots_df.to_csv(root / "shots.csv", index=False)
    # per stratum and split role: dev and test shots are never pooled into one number
    strata = (
        shots_df.groupby(["stratum", "role", "condition"], dropna=False)
        .agg(shots=("shot", "nunique"), median_px=("median_px", "median"),
             max_px=("max_px", "max"), drift_rate_px_per_s=("drift_rate_px_per_s", "median"))
        .reset_index()
    )  # fmt: skip
    strata.to_csv(root / "strata.csv", index=False)
    tagged = by_condition(shots_df, reg, "shot")  # task E-1: stratum, then condition tag
    tagged.groupby(["stratum", "role", "condition_tag", "condition"], dropna=False).agg(
        shots=("shot", "nunique"), median_px=("median_px", "median")
    ).reset_index().to_csv(root / "by_condition.csv", index=False)
    print(f"\nPer stratum and role (median over shots, never pooled):\n{strata.to_string()}")
    print(f"Outputs in {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
