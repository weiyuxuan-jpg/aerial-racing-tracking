"""Feasibility checkpoint (proposal 6.1 b): Shi-Tomasi + KLT + RANSAC on every frame of a shot.

Outputs (in outputs/feasibility/<shot_id>/):
  registration.csv    per-frame inlier count/ratio, RMS residual, implied motion, quality flags
  drift_proxy.csv     C1 chain vs. direct SIFT registration to frame 0, every N seconds
  homographies.npz    H_{t-1<-t} and C1-chained H_{r<-t} per frame (full-resolution px)
  registration.png    inlier ratio, residual, camera motion and drift proxy over time
  overlay.mp4         2x2 review video: reference grid on the frame / stabilised frame /
                      |stabilised - reference| / RANSAC inliers vs. outliers
  summary.json        headline numbers and the go/no-go criterion

No car mask is applied yet (no tracker); moving cars are left to RANSAC as outliers.
The drift proxy measures disagreement between two estimates, not error against ground truth.

Overlay mask and segments (task A-2): a shot in configs/splits.yaml (``--shot``, or a ``--video``
that is a registered shot's file) brings its ``overlay_mask`` and ``segments``. The mask keeps
static overlays such as logos, clocks and watermarks out of both the KLT + RANSAC fit and the
SIFT check; ``--mask PNG`` (same size as the video, nonzero = usable background) replaces it and
``--no-mask`` drops it. A masked run goes to outputs/feasibility/<shot>_masked/ (or ``--name``),
so an unmasked run is never replaced. With ``--no-mask`` on a shot that has a mask,
registration.csv also counts the tracked points and inliers on the overlays (``overlay_*``): how
much they pull the fit towards "no camera motion". Each segment starts again from its own first
frame (new reference, new corners); no pair spans two segments and frames outside every segment
are skipped. With more than one segment, registration.csv has a ``segment`` column.

Usage:  python scripts/feasibility_check.py [--config configs/default.yaml] [--video V | --shot S]
                                            [--mask M.png | --no-mask] [--name NAME] [--no-video]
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
from aerialrace.registration.frame2frame import FrameToFrameRegistrar, PairResult
from aerialrace.registration.homography import corner_error
from aerialrace.registration.matching import SiftReferenceRegistrar
from aerialrace.shots import (
    load_shots,
    segment_index,
    shot_mask,
    shot_segments,
    shot_setup,
    split_info,
    use_shot,
)
from aerialrace.video import H264Writer, iter_frames, probe
from aerialrace.viz import (
    CRITICAL,
    INK,
    INK_2,
    INLIER_BGR,
    MUTED,
    OUTLIER_BGR,
    SERIES,
    SURFACE,
    Panels,
    draw_label,
    draw_lines,
    grid_lines,
    style_axes,
)

# ---------------------------------------------------------------- overlay video


class OverlayRenderer:
    """Builds the 2x2 review frame for one registration condition (here C1)."""

    def __init__(self, ref_frame: np.ndarray, video_width: int, grid_spacing_px: float):
        self.panels = Panels(ref_frame, video_width // 2)
        P = self.panels
        self.lines = grid_lines(P.pw, P.ph, grid_spacing_px * P.p)

    def render(
        self, frame: np.ndarray, H_r_t: np.ndarray, res: PairResult | None, idx: int, t: float
    ) -> np.ndarray:
        P = self.panels
        small = P.small(frame)

        # 1. original frame with the reference grid projected into it (should stick to the track)
        a = small.copy()
        draw_lines(a, self.lines, np.linalg.inv(P.to_panel(H_r_t)))

        # 2. frame warped into the reference (should look still), with the fixed grid
        warped, cover = P.warp_to_ref(small, H_r_t)
        b = warped.copy()
        draw_lines(b, self.lines)

        # 3. |stabilised - reference|
        c = P.diff_map(warped, cover)

        # 4. RANSAC inliers (green) and outliers (red)
        d = small.copy()
        if res is not None:
            for (x, y), ok in zip(res.p_cur * P.p, res.inliers, strict=True):
                colour, r = (INLIER_BGR, 2) if ok else (OUTLIER_BGR, 3)
                cv2.circle(d, (int(x), int(y)), r, colour, -1, cv2.LINE_AA)

        draw_label(a, "1  frame t + reference grid (C1)", (10, 22))
        draw_label(b, "2  stabilised to frame 0 (C1)", (10, 22))
        draw_label(c, "3  |stabilised - frame 0| x3", (10, 22))
        draw_label(d, "4  RANSAC inliers (green) / outliers (red)", (10, 22))
        if res is None:
            hud = f"frame {idx}  t={t:5.2f}s  reference frame"
        else:
            state = "valid" if res.valid else "INVALID: " + ",".join(res.flags)
            hud = (
                f"frame {idx}  t={t:5.2f}s  inliers {res.n_inliers}/{res.n_tracked} "
                f"({res.inlier_ratio:.2f})  rms {res.rms_px:.2f}px  {state}"
            )
        draw_label(a, hud, (10, P.ph - 12))
        return np.vstack([np.hstack([a, b]), np.hstack([c, d])])


# ---------------------------------------------------------------- plots


def plot_registration(
    df: pd.DataFrame, drift: pd.DataFrame, min_ratio: float, title: str, path: Path
) -> None:
    fig, axes = plt.subplots(
        4, 1, figsize=(10, 9), sharex=True, facecolor=SURFACE, gridspec_kw={"hspace": 0.35}
    )
    t = df["t_s"]
    invalid = df.loc[~df["valid"], "t_s"]

    ax = axes[0]
    ax.plot(t, df["inlier_ratio"], color=SERIES, linewidth=2)
    ax.axhline(min_ratio, color=MUTED, linewidth=1)
    ax.text(t.iloc[-1], min_ratio, f" threshold {min_ratio}", color=INK_2, fontsize=8, va="center")
    if len(invalid):
        ax.plot(invalid, np.full(len(invalid), 0.02), "|", color=CRITICAL, markersize=8)
        ax.text(invalid.iloc[0], 0.06, "invalid frames", color=INK_2, fontsize=8)
    ax.set_ylim(0, 1.02)
    ax.set_title("RANSAC inlier ratio per frame", loc="left", color=INK, fontsize=10)
    style_axes(ax, "inliers / tracked")

    ax = axes[1]
    ax.plot(t, df["rms_px"], color=SERIES, linewidth=2)
    ax.set_ylim(bottom=0)
    ax.set_title("RMS transfer residual over inliers", loc="left", color=INK, fontsize=10)
    style_axes(ax, "px (full res)")

    ax = axes[2]
    ax.plot(t, df["shift_px"], color=SERIES, linewidth=2)
    ax.set_ylim(bottom=0)
    ax.set_title(
        "Camera motion: image-centre shift between frames", loc="left", color=INK, fontsize=10
    )
    style_axes(ax, "px / frame")

    ax = axes[3]
    ax.plot(
        drift["t_s"],
        drift["chain_vs_direct_px"],
        color=SERIES,
        linewidth=2,
        marker="o",
        markersize=5,
    )
    ax.set_ylim(bottom=0)
    ax.set_title(
        "Drift proxy: C1 chain vs. direct SIFT registration to frame 0 (corner error)",
        loc="left",
        color=INK,
        fontsize=10,
    )
    style_axes(ax, "px (full res)")
    ax.set_xlabel("time (s)", color=INK_2, fontsize=9)

    fig.suptitle(title, x=0.125, ha="left", color=INK, fontsize=12)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- overlays


def overlay_points(mask: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Which of ``pts`` (full-res px) sit on an overlay (``mask`` == 0)."""
    if not len(pts):
        return np.zeros(0, bool)
    h, w = mask.shape
    x = np.clip(pts[:, 0].astype(int), 0, w - 1)
    y = np.clip(pts[:, 1].astype(int), 0, h - 1)
    return mask[y, x] == 0


def overlay_pull(df: pd.DataFrame) -> dict:
    """How much the (unmasked) overlays weigh in the fit: their share of the inliers, and the
    frames in which they are most of the inliers, i.e. the fit follows the static screen."""
    share = df["overlay_inliers"] / df["n_inliers"].where(df["n_inliers"] > 0)
    return {
        "frames_with_overlay_inliers": int((df["overlay_inliers"] > 0).sum()),
        "overlay_inlier_share_median": round(float(share.median()), 4),
        "overlay_inlier_share_p95": round(float(share.quantile(0.95)), 4),
        "frames_overlay_majority": int((share > 0.5).sum()),
    }


# ---------------------------------------------------------------- main


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--video", default=None, help="override video.path from the config")
    which.add_argument("--shot", default=None, help="a shot of configs/splits.yaml")
    ap.add_argument("--no-video", action="store_true", help="skip rendering overlay.mp4")
    ap.add_argument("--max-frames", type=int, default=None, help="stop early (quick test)")
    masks = ap.add_mutually_exclusive_group()
    masks.add_argument("--mask", default=None, help="overlay mask PNG: nonzero = usable background")
    masks.add_argument("--no-mask", action="store_true", help="ignore the shot's overlay mask")
    ap.add_argument("--name", default=None, help="output folder (default: shot, +_masked)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    runinfo.configure(cfg, config_path=args.config, args=args)
    reg, feas = cfg["registration"], cfg["feasibility"]
    shots = load_shots()
    if args.shot is not None and args.shot not in shots.shots:
        ap.error(f"{args.shot} is not in configs/splits.yaml")
    video = shots.shots[args.shot].video if args.shot else args.video
    clip = resolve(video or cfg["video"]["path"])
    shot = args.shot or (cfg["video"]["shot_id"] if args.video is None else Path(args.video).stem)
    # task 0-7: a screening check (it decides whether a shot is core); logged on test shots
    registry_shot = use_shot(shots, clip, "screen", "feasibility_check", cfg)
    info = probe(clip)
    size = (info.width, info.height)
    mask, mask_source = None, None
    if args.mask:
        mask, mask_source = cv2.imread(str(resolve(args.mask)), cv2.IMREAD_GRAYSCALE), args.mask
        if mask is None or mask.shape != (info.height, info.width):
            got = None if mask is None else mask.shape[::-1]
            sys.exit(f"mask {args.mask}: needs {info.width}x{info.height}, got {got}")
    elif not args.no_mask and (mask := shot_mask(registry_shot, size)) is not None:
        o = registry_shot.overlay
        mask_source = o.png or "configs/splits.yaml"
        if o.status == "draft":
            print(f"  note: the overlay mask of {registry_shot.name} is a draft (not confirmed)")
    if mask is not None:
        excluded = float((mask == 0).mean())
        print(f"  overlay mask {mask_source}: {excluded:.1%} of the frame excluded")
    # the shot's mask when it is not applied: count the points that sit on its overlays
    known = shot_mask(registry_shot, size) if mask is None and args.no_mask else None
    name = args.name or (f"{shot}_masked" if mask is not None else shot)
    out = resolve(cfg["paths"]["outputs"]) / "feasibility" / name
    out.mkdir(parents=True, exist_ok=True)
    n_frames = min(info.frame_count, args.max_frames or info.frame_count)
    segments = shot_segments(registry_shot, n_frames)
    seg_of = segment_index(segments, n_frames)
    print(f"{clip}\n  {info.width}x{info.height} {info.fps:.2f} fps {info.frame_count} frames")
    if segments != [(0, n_frames - 1)]:
        print(f"  segments {segments}: registered one by one, frames outside are skipped")
    print(
        f"  work scale {reg['work_scale']} -> {int(info.width * reg['work_scale'])}x"
        f"{int(info.height * reg['work_scale'])};  outputs -> {out}"
    )

    registrar = FrameToFrameRegistrar(reg)
    renderer = sift = None
    writer = None if args.no_video else H264Writer(out / "overlay.mp4", info.fps)
    check_every = max(1, round(feas["drift_check_interval_s"] * info.fps))

    rows, drift_rows, H_pair, H_chain = [], [], [], []
    H_r_t = np.eye(3)
    t_start = time.perf_counter()
    frames = iter_frames(clip, stop=n_frames)
    for idx, t, frame in tqdm(frames, total=n_frames, unit="frame"):
        seg = seg_of[idx]
        if seg < 0:
            continue  # not part of any single-shot segment
        first = segments[seg][0]
        if idx == first:  # a segment's first frame: its own reference, nothing carried over
            registrar.start(frame, mask)
            sift = SiftReferenceRegistrar(frame, reg["work_scale"], mask=mask)
            renderer = OverlayRenderer(frame, feas["video_width"], feas["grid_spacing_px"])
            res = None
            H_r_t = np.eye(3)
            H_pair.append(np.eye(3))
        else:
            res = registrar.step(frame, mask)
            H_r_t = H_r_t @ res.H  # C1: H_{r<-t} = H_{r<-t-1} . H_{t-1<-t}
            H_r_t /= H_r_t[2, 2]
            H_pair.append(res.H)
            row = {
                "frame": idx,
                "t_s": round(t, 4),
                "n_tracked": res.n_tracked,
                "n_inliers": res.n_inliers,
                "inlier_ratio": round(res.inlier_ratio, 4),
                "rms_px": round(res.rms_px, 4),
                **{k: round(v, 5) for k, v in res.motion.items()},
                "redetected": res.redetected,
                "valid": res.valid,
                "flags": "|".join(res.flags),
            }
            if len(segments) > 1:
                row["segment"] = int(seg)
            if known is not None:
                on = overlay_points(known, res.p_cur)
                row["overlay_tracked"] = int(on.sum())
                row["overlay_inliers"] = int((on & res.inliers).sum()) if res.fit_ok else 0
            rows.append(row)
        H_chain.append(H_r_t.copy())

        if idx > first and (idx - first) % check_every == 0:
            direct, _, _ = sift.register(frame)
            drift_rows.append(
                {
                    "frame": idx,
                    "t_s": round(t, 4),
                    "chain_vs_direct_px": (
                        round(corner_error(H_r_t, direct.H, registrar.size), 3)
                        if direct.H is not None
                        else np.nan
                    ),
                    "sift_inliers": direct.n_inliers,
                    "sift_inlier_ratio": round(direct.inlier_ratio, 4),
                    "sift_rms_px": round(direct.rms, 4),
                }
            )

        if writer is not None:
            writer.write(renderer.render(frame, H_r_t, res, idx, t))
    if writer is not None:
        writer.close()
    elapsed = time.perf_counter() - t_start

    df = pd.DataFrame(rows)
    drift = pd.DataFrame(drift_rows)
    if df.empty:
        sys.exit("no frame pair inside a segment: nothing to check")
    df.to_csv(out / "registration.csv", index=False)
    drift.to_csv(out / "drift_proxy.csv", index=False)
    np.savez_compressed(
        out / "homographies.npz", H_prev_from_t=np.array(H_pair), H_ref_from_t_C1=np.array(H_chain)
    )
    min_ratio = reg["quality"]["min_inlier_ratio"]
    plot_registration(
        df,
        drift,
        min_ratio,
        f"{shot}: frame-to-frame registration (KLT + RANSAC)",
        out / "registration.png",
    )

    median_ratio = float(df["inlier_ratio"].median())
    flag_counts = df["flags"].str.split("|").explode().replace("", np.nan).dropna().value_counts()
    summary = {
        "shot_id": shot,
        "split": split_info(registry_shot),
        "video": str(clip),
        "overlay_mask": mask_source,
        "masked_fraction": None if mask is None else round(float((mask == 0).mean()), 4),
        "shot_setup": shot_setup(registry_shot, segments, size, mask is not None),
        "frames": sum(b - a + 1 for a, b in segments),  # the frames inside the segments
        "frame_pairs": len(df),
        "duration_s": round(info.duration_s, 2),
        "work_scale": reg["work_scale"],
        "inlier_ratio": {
            "median": round(median_ratio, 4),
            "min": round(float(df["inlier_ratio"].min()), 4),
            "p05": round(float(df["inlier_ratio"].quantile(0.05)), 4),
            "frames_below_threshold": int((df["inlier_ratio"] < min_ratio).sum()),
        },
        "n_tracked_median": int(df["n_tracked"].median()),
        "n_inliers_median": int(df["n_inliers"].median()),
        "rms_px_median": round(float(df["rms_px"].median()), 4),
        "redetections": int(df["redetected"].sum()),
        "invalid_frames": int((~df["valid"]).sum()),
        "invalid_by_flag": {k: int(v) for k, v in flag_counts.items()},
        "camera_shift_px_per_frame_median": round(float(df["shift_px"].median()), 3),
        "drift_proxy_px": {
            "final": None if drift.empty else round(float(drift["chain_vs_direct_px"].iloc[-1]), 3),
            "max": None if drift.empty else round(float(drift["chain_vs_direct_px"].max()), 3),
        },
        **({} if known is None else {"overlay_pull": overlay_pull(df)}),
        "criterion": f"median inlier ratio >= {min_ratio} (proposal 6.1)",
        "criterion_met": median_ratio >= min_ratio,
        "runtime_s": round(elapsed, 1),
        "notes": "No car mask applied. Drift proxy compares C1 against direct SIFT registration; "
        "it is not ground truth. Overlay stability must also be judged visually in overlay.mp4.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    ir = summary["inlier_ratio"]
    print(
        f"\nInlier ratio  median {ir['median']:.3f}  p05 {ir['p05']:.3f}  min {ir['min']:.3f}"
        f"  ({ir['frames_below_threshold']} frames < {min_ratio})"
    )
    print(
        f"Tracked / inliers (median)  {summary['n_tracked_median']} / "
        f"{summary['n_inliers_median']}   RMS {summary['rms_px_median']:.3f} px"
    )
    print(f"Invalid frames  {summary['invalid_frames']}  {summary['invalid_by_flag']}")
    print(
        f"Drift proxy (C1 vs direct)  final {summary['drift_proxy_px']['final']} px,"
        f"  max {summary['drift_proxy_px']['max']} px"
    )
    print(
        f"Criterion: {summary['criterion']} -> {'MET' if summary['criterion_met'] else 'NOT MET'}"
    )
    print(f"Runtime {elapsed:.0f} s.  Outputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
