"""RQ1 on real footage: registration drift of C0 / C1 / C2 / C3 over one shot.

Every condition maps frame t into the reference keyframe r = frame 0 (proposal 5.3 step 4):
  C0 no compensation (H = I), C1 frame-to-frame chaining, C2 keyframe chaining,
  C3 keyframes anchored directly to frame 0.

There is no ground truth for the pilot clip, so each condition is scored by the median transfer
error of SIFT correspondences between frame t and frame 0. They are matched independently of the
KLT pipeline, and a loose RANSAC gate drops cars and mismatches. The "floor" is the lowest median
error any single homography reaches on those matches (LMEDS fit): what a planar model can do there.

Caveat: C3 aligns frame t to frame 0 by image content, so this score favours it by construction.
It shows whether anchoring removes the drift that chaining accumulates; absolute accuracy still
needs annotated landmarks (proposal 6.3) or synthetic sequences with exact homographies.

Outputs (outputs/rq1/<shot_id>/):
  per_frame.csv      registration quality per frame (frame->keyframe, keyframe->reference)
  drift_eval.csv     transfer error of C0-C3 every eval_interval_s, plus the floor
  homographies.npz   H_{r<-t} per frame for C1, C2, C3 (NaN where C3 is unanchored)
  drift_curves.png   drift curves and registration quality
  drift_compare.mp4  frame t with each condition's reference grid, and |stabilised - frame 0|
                     for C1, C2, C3 side by side
  summary.json

Usage:  python scripts/compare_registration.py [--config ...] [--max-frames N] [--no-video]
            [--video V | --shot NAME ... | --split dev|test|all [--stratum S]] [--test-shot]
            [--no-mask]
Shots come from configs/splits.yaml (task 0-7); a test shot runs only with --test-shot (frozen
parameters) and every such run is logged in data/test_runs.csv. summary.json records the role.

Overlay mask and segments (task A-2): a registered shot's ``overlay_mask`` keeps its static
overlays out of Stage A and of the SIFT check (``--no-mask``: not), and each of its ``segments``
is a run of its own, starting from its own first frame as the reference: nothing is chained or
matched across segments, frames outside every segment are skipped. Outputs go to
outputs/rq1/<shot>[_seg<k>][_masked]/ (``_seg<k>`` only with more than one segment); frame
numbers and times stay those of the whole video. summary.json records segment and mask.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.evaluation.registration import drift_rate, median_transfer_error, planar_floor
from aerialrace.registration.chains import CONDITIONS, ChainedRegistrar, ChainStep
from aerialrace.registration.homography import corner_error
from aerialrace.registration.matching import SiftReferenceRegistrar
from aerialrace.shots import (
    ShotRegistryError,
    config_digest,
    load_shots,
    shot_mask,
    shot_segments,
    shot_setup,
    split_info,
    use_shot,
)
from aerialrace.video import H264Writer, iter_frames, probe
from aerialrace.viz import (
    CONDITION_COLOURS,
    GRID,
    INK,
    INK_2,
    MUTED,
    SURFACE,
    Panels,
    draw_label,
    hex_to_bgr,
    style_axes,
)

NAMES = {
    "C0": "C0 no compensation",
    "C1": "C1 frame-to-frame chain",
    "C2": "C2 keyframe chain",
    "C3": "C3 anchored to frame 0",
}
ALL = ("C0", *CONDITIONS)


# ---------------------------------------------------------------- review video


class CompareRenderer:
    """2x2 review frame: frame t with reference crosses, then |stabilised - frame 0| for C1-C3."""

    def __init__(self, ref_frame: np.ndarray, video_width: int, spacing_px: float = 240):
        self.P = Panels(ref_frame, video_width // 2)
        h, w = ref_frame.shape[:2]
        xs, ys = np.arange(spacing_px, w, spacing_px), np.arange(spacing_px, h, spacing_px)
        self.crosses = np.array([(x, y) for y in ys for x in xs], np.float64)  # full-res, frame 0

    def render(self, frame: np.ndarray, step: ChainStep, ev: dict | None, t: float) -> np.ndarray:
        P = self.P
        small = P.small(frame)
        a = small.copy()
        for c in CONDITIONS:
            H = step.H[c]
            if H is None:
                continue
            # where the reference grid points land in frame t under this condition
            pts = cv2.perspectiveTransform(self.crosses.reshape(-1, 1, 2), np.linalg.inv(H))
            for x, y in pts.reshape(-1, 2) * P.p:
                cv2.drawMarker(
                    a,
                    (int(round(x)), int(round(y))),
                    hex_to_bgr(CONDITION_COLOURS[c]),
                    cv2.MARKER_CROSS,
                    9,
                    1,
                    cv2.LINE_AA,
                )

        panels = [a]
        for i, c in enumerate(CONDITIONS, start=2):
            H = step.H[c]
            if H is None:
                d = np.zeros_like(small)
                draw_label(d, "unanchored: no direct registration to frame 0", (10, P.ph // 2))
            else:
                d = P.diff_map(*P.warp_to_ref(small, H))
            draw_label(d, f"{i}  |stabilised - frame 0| x3   {NAMES[c]}", (10, 22))
            if ev is not None:
                draw_label(
                    d,
                    f"transfer error {ev[f'e_{c}']:.1f} px  (t={ev['t_s']:.1f}s)",
                    (10, P.ph - 12),
                )
            panels.append(d)

        key = "keyframe" if step.is_keyframe else f"keyframe {step.keyframe}"
        anchored = "C3 anchored" if step.anchored else "C3 UNANCHORED"
        draw_label(a, "1  frame t; reference grid via C1 (blue) C2 (orange) C3 (aqua)", (10, 22))
        draw_label(a, f"frame {step.idx}  t={t:5.2f}s  {key}  {anchored}", (10, P.ph - 12))
        return np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])


# ---------------------------------------------------------------- plot


def _end_labels(ax, items: list[tuple[float, float, str]], min_gap_frac: float = 0.07) -> None:
    """Direct labels at line ends, nudged apart vertically so they never overlap."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    items = sorted(items, key=lambda it: it[1])
    placed: list[float] = []
    for x, y, text in items:
        y_lab = max(y, placed[-1] + gap) if placed else y
        placed.append(y_lab)
        ax.annotate(
            text,
            (x, y),
            xytext=(x + 0.4, y_lab),
            color=INK_2,
            fontsize=8,
            va="center",
            arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.6),
        )


def plot(ev: pd.DataFrame, df: pd.DataFrame, title: str, path: Path) -> None:
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(10, 9),
        sharex=True,
        facecolor=SURFACE,
        gridspec_kw={"hspace": 0.35, "height_ratios": [2.2, 1, 1]},
    )
    t_end = float(df["t_s"].max())

    ax = axes[0]
    ax.plot(
        ev["t_s"], ev["floor_px"], color=MUTED, linewidth=1, label="floor: best single homography"
    )
    for c in CONDITIONS:
        ax.plot(
            ev["t_s"],
            ev[f"e_{c}"],
            color=CONDITION_COLOURS[c],
            linewidth=2,
            marker="o",
            markersize=3.5,
            label=NAMES[c],
        )
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, t_end * 1.12)
    last = ev.iloc[-1]
    _end_labels(
        ax,
        [
            (last["t_s"], last[f"e_{c}"], f"{c} {last[f'e_{c}']:.1f} px")
            for c in CONDITIONS
            if np.isfinite(last[f"e_{c}"])
        ],
    )
    # mark stretches where C3 has no anchored keyframe (not reported there, proposal 5.3)
    gaps = df["anchored"].to_numpy()
    t = df["t_s"].to_numpy()
    starts = np.flatnonzero(~gaps & np.r_[True, gaps[:-1]])
    ends = np.flatnonzero(~gaps & np.r_[gaps[1:], True])
    for i0, i1 in zip(starts, ends, strict=True):
        ax.axvspan(t[i0], t[i1], color=GRID, alpha=0.6, linewidth=0)
        ax.text((t[i0] + t[i1]) / 2, 0.15, "C3\nunanchored", color=INK_2, fontsize=7, ha="center")
    ax.set_title(
        "Registration drift: median transfer error of independent SIFT matches to frame 0",
        loc="left",
        color=INK,
        fontsize=10,
    )
    ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK_2)
    style_axes(ax, "px (full res)")

    ax = axes[1]
    ax.plot(ev["t_s"], ev["e_C0"], color=CONDITION_COLOURS["C0"], linewidth=2)
    ax.set_ylim(bottom=0)
    ax.set_title(
        "C0 no compensation (for scale): how far the scene moves from frame 0",
        loc="left",
        color=INK,
        fontsize=10,
    )
    style_axes(ax, "px (full res)")

    ax = axes[2]
    f = df[df["frame"] > 0]
    ax.plot(
        f["t_s"],
        f["key_inlier_ratio"],
        color=INK_2,
        linewidth=2,
        label="frame -> keyframe (C2, C3)",
    )
    a = df[df["anchor_inlier_ratio"].notna()]
    ax.plot(
        a["t_s"],
        a["anchor_inlier_ratio"],
        color=CONDITION_COLOURS["C3"],
        linewidth=0,
        marker="o",
        markersize=5,
        label="keyframe -> frame 0 anchor (C3)",
    )
    ax.set_ylim(0, 1.02)
    ax.set_title("Direct registration inlier ratio", loc="left", color=INK, fontsize=10)
    ax.legend(loc="lower left", frameon=False, fontsize=8, labelcolor=INK_2)
    style_axes(ax, "inliers / tracked")
    ax.set_xlabel("time (s)", color=INK_2, fontsize=9)

    fig.suptitle(title, x=0.125, ha="left", color=INK, fontsize=12)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- main


def frame_record(step: ChainStep, t: float, size: tuple[int, int], first: int = 0) -> dict:
    """``first``: the segment's first frame (the chain counts from it)."""
    rec = {
        "frame": first + step.idx,
        "t_s": round(t, 4),
        "keyframe": first + step.keyframe,
        "is_keyframe": step.is_keyframe,
        "anchored": step.anchored,
    }
    if step.pair is not None:
        rec |= {
            "f2f_inlier_ratio": round(step.pair.inlier_ratio, 4),
            "f2f_rms_px": round(step.pair.rms_px, 4),
        }
    if step.to_key is not None:
        k = step.to_key
        rec |= {
            "key_inliers": k.n_inliers,
            "key_inlier_ratio": round(k.inlier_ratio, 4),
            "key_rms_px": round(k.rms_px, 4),
            "key_correction_px": round(k.correction_px, 3),
            "key_flags": "|".join(k.flags),
        }
    if step.anchor is not None:
        a = step.anchor
        rec |= {
            "anchor_inliers": a.n_inliers,
            "anchor_inlier_ratio": round(a.inlier_ratio, 4),
            "anchor_rms_px": round(a.rms_px, 4),
            "anchor_overlap": round(a.overlap, 4),
            "anchor_correction_px": round(a.correction_px, 3),
            "anchor_flags": "|".join(a.flags),
        }
    for c in ("C1", "C2"):
        if step.H["C3"] is not None:
            rec[f"{c}_vs_C3_corner_px"] = round(corner_error(step.H[c], step.H["C3"], size), 3)
    return rec


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--video", default=None, help="override video.path from the config")
    which.add_argument("--shot", nargs="+", default=None, help="shots of configs/splits.yaml")
    which.add_argument(
        "--split", choices=("dev", "test", "all"), default=None, help="every core shot of a split"
    )
    ap.add_argument("--stratum", default=None, help="with --split: one stratum only")
    ap.add_argument(
        "--test-shot",
        action="store_true",
        help="allow test shots (frozen parameters); each run is logged in data/test_runs.csv",
    )
    ap.add_argument("--max-frames", type=int, default=None, help="stop early (quick test)")
    ap.add_argument("--no-video", action="store_true", help="skip rendering drift_compare.mp4")
    ap.add_argument("--no-mask", action="store_true", help="ignore the shots' overlay masks")
    args = ap.parse_args()

    cfg = load_config(args.config)
    runinfo.configure(cfg, config_path=args.config, args=args)
    shots = load_shots()
    if args.split:
        todo = [(s.video, s.name) for s in shots.select(args.split, args.stratum)]
    elif args.shot:
        todo = []
        for name in args.shot:
            if name not in shots.shots:
                ap.error(f"{name} is not in configs/splits.yaml")
            todo.append((shots.shots[name].video, name))
    elif args.video:
        todo = [(args.video, Path(args.video).stem)]
    else:
        todo = [(cfg["video"]["path"], cfg["video"]["shot_id"])]
    for video, _ in todo:  # task 0-7: refuse a test shot unless --test-shot, log it if given
        try:
            use_shot(shots, video, "evaluate", "compare_registration", cfg, args.test_shot)
        except ShotRegistryError as e:
            ap.error(str(e))
    for video, name in todo:
        clip, registered = resolve(video), shots.find(video)
        info = probe(clip)
        size = (info.width, info.height)
        segments = shot_segments(registered, min(info.frame_count, args.max_frames or 10**9))
        mask = None if args.no_mask else shot_mask(registered, size)
        if mask is not None and registered.overlay.status == "draft":
            print(f"note: the overlay mask of {registered.name} is a draft (not confirmed)")
        setup = shot_setup(registered, segments, size, mask is not None)
        for k, (first, last) in enumerate(segments):
            tag = (
                name
                + (f"_seg{k}" if len(segments) > 1 else "")
                + ("_masked" if mask is not None else "")
            )
            seg = {"index": k, "first": first, "last": last}
            run_shot(clip, tag, split_info(registered), cfg, args, seg, mask, setup)
    return 0


def run_shot(
    clip: Path,
    shot: str,
    split: dict | None,
    cfg: dict,
    args,
    segment: dict | None = None,
    mask: np.ndarray | None = None,
    setup: dict | None = None,
) -> dict:
    """RQ1 (SIFT proxy) for one segment of a shot (None: the whole clip, cut at
    ``--max-frames``), registered without the pixels ``mask`` zeroes; writes outputs/rq1/<shot>/.
    """
    reg, rq1 = cfg["registration"], cfg["rq1"]
    out = resolve(cfg["paths"]["outputs"]) / "rq1" / shot
    out.mkdir(parents=True, exist_ok=True)
    info = probe(clip)
    if segment is None:
        segment = {
            "index": 0,
            "first": 0,
            "last": min(info.frame_count, args.max_frames or info.frame_count) - 1,
        }
    first, last = segment["first"], segment["last"]
    n_frames = last - first + 1
    size = (info.width, info.height)
    print(
        f"{clip}\n  {info.width}x{info.height} {info.fps:.2f} fps, {n_frames} frames"
        f" ({first}-{last}); keyframe every {reg['keyframe_interval_s']} s;  outputs -> {out}"
    )

    chain = ChainedRegistrar(reg, info.fps)
    eval_every = max(1, round(rq1["eval_interval_s"] * info.fps))
    writer = None if args.no_video else H264Writer(out / "drift_compare.mp4", info.fps)
    sift = renderer = None
    rows, evals = [], []
    Hs = {c: [] for c in CONDITIONS}
    last_eval = None

    t0 = time.perf_counter()
    # decoded from frame 0, not seeked: seeking can be inexact in screen recordings
    frames = iter_frames(clip, stop=last + 1)
    for idx, t, frame in tqdm(frames, total=last + 1, initial=0, unit="frame"):
        if idx < first:
            continue
        if idx == first:  # the segment's first frame is its reference
            step = chain.start(frame, mask)
            sift = SiftReferenceRegistrar(frame, reg["work_scale"], mask=mask)
            renderer = None if writer is None else CompareRenderer(frame, rq1["video_width"])
        else:
            step = chain.step(frame, mask)
        rows.append(frame_record(step, t, size, first))
        for c in CONDITIONS:
            Hs[c].append(step.H[c] if step.H[c] is not None else np.full((3, 3), np.nan))

        if idx > first and (idx - first) % eval_every == 0:
            fit, src, dst = sift.register(frame, threshold=rq1["sift_match_threshold_px"])
            if fit.H is not None:
                s_i, d_i = src[fit.inliers], dst[fit.inliers]
                H_all = {"C0": np.eye(3), **step.H}
                last_eval = {
                    "frame": idx,
                    "t_s": round(t, 4),
                    "sift_matches": len(src),
                    "sift_eval_points": len(s_i),
                    "floor_px": round(planar_floor(s_i, d_i, fit.H), 3),
                    **{f"e_{c}": round(median_transfer_error(H_all[c], s_i, d_i), 3) for c in ALL},
                }
                evals.append(last_eval)

        if writer is not None:
            writer.write(renderer.render(frame, step, last_eval, t))
    if writer is not None:
        writer.close()
    elapsed = time.perf_counter() - t0

    df, ev = pd.DataFrame(rows), pd.DataFrame(evals)
    for col in ("anchor_inlier_ratio", "anchor_overlap", "anchor_rms_px", "anchor_flags"):
        if col not in df:
            df[col] = np.nan  # no keyframe reached (very short run)
    df.to_csv(out / "per_frame.csv", index=False)
    ev.to_csv(out / "drift_eval.csv", index=False)
    np.savez_compressed(
        out / "homographies.npz", **{f"H_ref_from_t_{c}": np.array(Hs[c]) for c in CONDITIONS}
    )
    plot(ev, df, f"{shot}: C1 vs C2 vs C3 registration to frame 0", out / "drift_curves.png")

    t_ev = ev["t_s"].to_numpy()
    per_condition = {
        c: {
            "final_px": round(float(ev[f"e_{c}"].iloc[-1]), 3),
            "max_px": round(float(ev[f"e_{c}"].max()), 3),
            "mean_px": round(float(ev[f"e_{c}"].mean()), 3),
            "drift_rate_px_per_s": round(drift_rate(t_ev, ev[f"e_{c}"].to_numpy()), 3),
        }
        for c in ALL
    }
    keys = df[df["anchor_inlier_ratio"].notna()]
    f = df[df["frame"] > 0]
    summary = {
        "shot_id": shot,
        "split": split,
        "segment": segment,
        "shot_setup": setup,
        "frames": n_frames,
        "keyframe_interval_s": reg["keyframe_interval_s"],
        "registration_digest": config_digest(reg),  # rq1_real.py refuses a stale cache
        "keyframes": int(df["is_keyframe"].sum()),
        "anchored_keyframes": int((keys["anchor_flags"].fillna("") == "").sum()) + 1,
        "C3_coverage": round(float(df["anchored"].mean()), 4),
        "evaluations": len(ev),
        "floor_px_median": round(float(ev["floor_px"].median()), 3),
        "transfer_error": per_condition,
        "frame_to_keyframe": {
            "inlier_ratio_median": round(float(f["key_inlier_ratio"].median()), 4),
            "inlier_ratio_min": round(float(f["key_inlier_ratio"].min()), 4),
            "rms_px_median": round(float(f["key_rms_px"].median()), 4),
            "invalid": int((f["key_flags"].fillna("") != "").sum()),
        },
        "anchors": {
            "inlier_ratio_min": round(float(keys["anchor_inlier_ratio"].min()), 4),
            "overlap_min": round(float(keys["anchor_overlap"].min()), 4),
            "rms_px_max": round(float(keys["anchor_rms_px"].max()), 4),
        },
        "runtime_s": round(elapsed, 1),
        "notes": "Transfer error of SIFT matches is not ground truth and favours C3 by "
        "construction; it shows relative drift. Units: full-resolution px.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print(
        f"\nTransfer error to frame 0 (median over SIFT matches, full-res px); "
        f"floor {summary['floor_px_median']:.2f} px"
    )
    print(f"  {'condition':28s} {'final':>8s} {'max':>8s} {'rate px/s':>10s}")
    for c in ALL:
        p = per_condition[c]
        print(
            f"  {NAMES[c]:28s} {p['final_px']:8.2f} {p['max_px']:8.2f}"
            f" {p['drift_rate_px_per_s']:10.3f}"
        )
    print(
        f"Keyframes {summary['keyframes']}, anchored {summary['anchored_keyframes']},"
        f" C3 coverage {summary['C3_coverage']:.0%};  frame->keyframe invalid"
        f" {summary['frame_to_keyframe']['invalid']}"
    )
    print(f"Runtime {elapsed:.0f} s.  Outputs in {out}")
    return summary


if __name__ == "__main__":
    sys.exit(main())
