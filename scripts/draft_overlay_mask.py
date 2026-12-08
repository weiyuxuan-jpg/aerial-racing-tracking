"""Draft overlay masks for shots of configs/splits.yaml (task A-2), with previews for review.

Static screen overlays (broadcast logos, clocks, watermarks, player controls) vote for "no camera
motion" in Stage A. This drafts them from the footage: screen patches that stay put while the
camera-compensated scene moves (``aerialrace.overlay_draft``, which explains the votes and its
limits). Every segment of the shot is used; no pair spans two segments.

Outputs (paths.outputs/overlay_masks/<shot>/):
  draft_mask.png   full resolution, 255 = usable background, 0 = drafted overlay
  draft.json       regions (accepted into the mask, and rejected candidates), the evidence,
                   the parameters and how the draft compares with the shot's current mask
  preview.jpg      first, last and evenly spread frames with the drafted boxes (red), rejected
                   candidates with an overlay share >= 0.5 (grey) and the shot's current mask
                   (blue), and the evidence map

``--install`` also writes data/reference/<shot>_overlay_mask.png and .json (status: draft) for a
shot with accepted regions, unless a mask file is already there (``--force`` replaces it). The
registry entry (configs/splits.yaml ``overlay_mask``) is then edited by hand, and the user
confirms the mask by looking at the preview (status: confirmed).

Usage:  python scripts/draft_overlay_mask.py --shot NAME ... [--config FILE] [--install [--force]]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
from dataclasses import asdict

import cv2
import numpy as np
from tqdm import tqdm

from aerialrace import runinfo
from aerialrace.config import PROJECT_ROOT, load_config, resolve
from aerialrace.overlay_draft import Draft, DraftParams, compare_masks, draft_overlays
from aerialrace.shots import Shot, load_shots, shot_mask, shot_segments, use_shot
from aerialrace.video import probe, read_frames
from aerialrace.viz import draw_label

RED, GREY, BLUE = (40, 40, 230), (150, 150, 150), (230, 120, 40)


def preview(video, draft: Draft, segments, current: np.ndarray | None, width: int = 960):
    """Contact sheet: sampled frames with the boxes, and the evidence map (one panel each)."""
    picks = []
    for first, last in segments:
        picks += [first, last, *np.linspace(first, last, 6)[1:-1].round().astype(int).tolist()]
    picks = sorted(set(picks))[:12]
    w, h = draft.size
    s = width / w
    size = (width, round(h * s))
    panels = []
    shown = [r for r in draft.regions if r.accepted or r.overlay_share >= 0.5]
    cur = None
    if current is not None:
        cur = cv2.resize((current == 0).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    for idx, _, frame in read_frames(video, picks):
        img = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        if cur is not None:
            contours, _ = cv2.findContours(cur, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, contours, -1, BLUE, 2, cv2.LINE_AA)
        for r in shown:
            x, y, bw, bh = (round(v * s) for v in r.box)
            cv2.rectangle(img, (x, y), (x + bw, y + bh), RED if r.accepted else GREY, 2)
        draw_label(img, f"frame {idx}", (10, 22))
        panels.append(img)
    score = np.nan_to_num(draft.score, nan=0.0)
    heat = cv2.applyColorMap((score * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat[np.isnan(draft.score)] = (60, 60, 60)
    heat = cv2.resize(heat, size, interpolation=cv2.INTER_NEAREST)
    for r in shown:
        x, y, bw, bh = (round(v * s) for v in r.box)
        cv2.rectangle(heat, (x, y), (x + bw, y + bh), RED if r.accepted else GREY, 2)
    draw_label(heat, "overlay share per cell (grey: no evidence)", (10, 22))
    panels.append(heat)
    if len(panels) % 2:
        panels.append(np.zeros_like(panels[0]))
    rows = [np.hstack(panels[i : i + 2]) for i in range(0, len(panels), 2)]
    sheet = np.vstack(rows)
    legend = np.full((40, sheet.shape[1], 3), 255, np.uint8)
    draw_label(legend, "red: drafted overlay   grey: rejected candidate   blue: current mask",
               (10, 26), 0.6)  # fmt: skip
    return np.vstack([legend, sheet])


def install(shot: Shot, draft: Draft, out_dir, preview_path, force: bool) -> str:
    """Write data/reference/<shot>_overlay_mask.png / .json (status draft); returns the PNG path."""
    png = f"data/reference/{shot.name}_overlay_mask.png"
    if preview_path.is_relative_to(PROJECT_ROOT):  # project-relative, like the other paths
        preview_path = preview_path.relative_to(PROJECT_ROOT)
    target = resolve(png)
    if target.exists() and not force:
        return f"skipped: {png} exists (--force replaces it)"
    mask = draft.mask()
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), mask)
    regions = [
        {"name": f"drafted_{k}", "box": list(r.box), "pad_px": draft.params.pad_px,
         "frames": "all" if r.persistent else f"flagged in windows {r.windows}",
         "overlay_share": r.overlay_share,
         "source": "scripts/draft_overlay_mask.py (aerialrace.overlay_draft)"}
        for k, r in enumerate(x for x in draft.regions if x.accepted)
    ]  # fmt: skip
    meta = {
        "mask": png,
        "video": shot.video,
        "size": list(draft.size),
        "convention": "255 = usable background, 0 = overlay (excluded from registration); one "
        "static mask for every frame",
        "regions": regions,
        "excluded_fraction": round(float((mask == 0).mean()), 4),
        "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
        "created": dt.date.today().isoformat(),
        "created_by": "scripts/draft_overlay_mask.py (automatic draft)",
        "review": f"not reviewed by a person: check {preview_path}",
        "preview": str(preview_path),
    }
    target.with_suffix(".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    shutil.copyfile(out_dir / "draft.json", target.with_name(f"{shot.name}_overlay_draft.json"))
    return png


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    ap.add_argument("--shot", nargs="+", required=True, help="shots of configs/splits.yaml")
    ap.add_argument("--install", action="store_true", help="write data/reference/<shot>_*")
    ap.add_argument("--force", action="store_true", help="with --install: replace a mask file")
    args = ap.parse_args()

    cfg = load_config(args.config)
    runinfo.configure(cfg, config_path=args.config, args=args)
    shots = load_shots()
    for name in args.shot:
        if name not in shots.shots:
            ap.error(f"{name} is not in configs/splits.yaml")
    params = DraftParams()
    for name in args.shot:
        shot = use_shot(shots, name, "screen", "draft_overlay_mask", cfg)  # logged on test shots
        video = resolve(shot.video)
        info = probe(video)
        segments = shot_segments(shot, info.frame_count)
        out = resolve(cfg["paths"]["outputs"]) / "overlay_masks" / name
        out.mkdir(parents=True, exist_ok=True)
        print(f"{name}: {video}, segments {segments}")
        draft = draft_overlays(video, segments, info.fps, params, progress=tqdm)
        cv2.imwrite(str(out / "draft_mask.png"), draft.mask())
        current = shot_mask(shot, draft.size)
        summary = {
            "shot": name,
            "video": shot.video,
            "segments": [list(s) for s in segments],
            **draft.summary(),
            "current_mask": None if shot.overlay is None else shot.overlay.info(draft.size),
            "vs_current": None if current is None else compare_masks(draft.mask(), current),
            "status": "draft: confirm by looking at preview.jpg",
        }
        (out / "draft.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
        cv2.imwrite(str(out / "preview.jpg"), preview(video, draft, segments, current),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])  # fmt: skip
        acc = [r for r in draft.regions if r.accepted]
        print(f"  {len(acc)} drafted region(s), {len(draft.regions) - len(acc)} rejected; "
              f"evidence on {draft.checked_fraction:.0%} of the frame; "
              f"{summary['excluded_fraction']:.1%} excluded")  # fmt: skip
        for r in draft.regions:
            kind = "drafted " if r.accepted else "rejected"
            print(f"    {kind} {r.box} share {r.overlay_share:.2f}, "
                  f"windows {len(r.windows)}/{r.windows_checked}")  # fmt: skip
        if summary["vs_current"]:
            print(f"  vs current mask: {summary['vs_current']}")
        if args.install and acc:
            print(f"  install: {install(shot, draft, out, out / 'preview.jpg', args.force)}")
        print(f"  preview {out / 'preview.jpg'}")
    print("params:", json.dumps(asdict(params)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
