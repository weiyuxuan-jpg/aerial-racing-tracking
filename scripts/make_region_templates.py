"""Set up the scene-region annotation work directory: representative frames per video, empty
label templates, optional drafts, previews and manifests. Never overwrites an existing record.

    python scripts/make_region_templates.py [--out 人工标注/区域标注] [--per-video 6]
        [--videos shot01,hua2,...] [--force hua3=504,552] [--no-drafts] [--refresh-only]

Frames come from the user-reviewed annotation folders (the same JPGs the car boxes were drawn
on). Per video, --per-video frames are chosen by farthest-point sampling on small colour
thumbnails, starting from the first frame, so different camera positions and views are covered;
--force adds frames known to show a particular area. F1 Start (boxes not reviewed) and Solberg
(no licence) are not set up.

Drafts (on by default): where the video has a race-area config, each excluded zone that can be
placed on the frame becomes a draft polygon (pit -> pit; paddock, car park, service road,
plaza, yard, parked vehicles -> parking_paddock; anything else -> uncertain). Every other pixel
stays UNLABELLED. A frame with draft polygons has status "draft_pending_review": it is not
ground truth and cannot be used for training or metrics until a person edits and approves it
(scripts/annotate_regions.py).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from aerialrace import regions as R
from aerialrace.race_area import RaceAreaError, load_race_area
from aerialrace.region_store import VideoDir

A = "人工标注"
VIDEOS = {  # key -> (source video, annotation frames dir, race-area config or None)
    "shot01": ("data/raw/shot01_aerial.mp4", f"{A}/赛车标注/shot01/frames",
               "configs/race_areas/shot01.yaml"),
    "single_lap": ("素材/航拍单车跑圈素材.mov",
                   f"{A}/赛车标注/single_lap/frames", None),
    "overtaking": ("素材/航拍超车素材.mov", f"{A}/赛车标注/overtaking/frames",
                   None),
    "hua2": ("素材/航拍赛车画面2.mp4", f"{A}/赛车标注/hua2/frames",
             "configs/race_areas/candidates/hua2_candidate.yaml"),
    "hua3": ("素材/航拍赛车画面3.mp4", f"{A}/赛车标注/hua3/frames",
             "configs/race_areas/candidates/hua3_candidate.yaml"),
    "truck": ("素材/航拍卡车比赛.mp4", f"{A}/赛车标注/truck/frames", None),
}  # fmt: skip
FORCED = {"hua3": [504, 552]}  # car parks and the infield plaza in view (user review 2026-10-17)


def thumbs(paths: list[Path]) -> np.ndarray:
    out = []
    for p in paths:
        img = cv2.imread(str(p))
        lab = cv2.cvtColor(
            cv2.resize(img, (48, 27), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB
        )
        out.append(lab.astype(np.float32).ravel())
    return np.array(out)


def choose(frames: list[int], paths: list[Path], k: int, forced: list[int]) -> dict[int, str]:
    """frame -> why it was chosen (farthest-point sampling on thumbnails + forced frames)."""
    feats = thumbs(paths)
    picked = {frames[0]: "first frame"}
    idx = [0]
    for f in forced:
        if f in frames and f not in picked:
            picked[f] = "forced: shows an area of interest (car parks / plaza / pit)"
            idx.append(frames.index(f))
    target = min(len(frames), k + len(idx) - 1)  # k sampled (incl. the first) + forced extras
    d = np.min([np.linalg.norm(feats - feats[i], axis=1) for i in idx], axis=0)
    while len(picked) < target:
        i = int(np.argmax(d))
        if d[i] <= 0:
            break
        picked[frames[i]] = f"most different view so far (thumbnail distance {d[i]:.0f})"
        d = np.minimum(d, np.linalg.norm(feats - feats[i], axis=1))
    return dict(sorted(picked.items()))


def draft_shapes(area, frame: int, size: tuple[int, int], config: str) -> list[dict]:
    if area is None:
        return []
    try:
        _, exc = area.polygons(frame)
    except RaceAreaError:
        return []
    w, h = size
    shapes = []
    for z, poly in exc:
        clipped = np.clip(poly, [0, 0], [w - 1, h - 1])
        if cv2.contourArea(clipped.astype(np.float32)) < 100:  # not in view on this frame
            continue
        shapes.append({
            "label": R.zone_class(z.name),
            "points": [[round(float(x), 1), round(float(y), 1)] for x, y in clipped],
            "source": f"race_area:{config}#{z.name}",
            "note": f"draft from race-area zone {z.name} ({z.status}); outline drawn to cover "
            "parked cars' centres, not the region's true edge: CHECK and redraw",
        })  # fmt: skip
    return shapes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=f"{A}/区域标注")
    ap.add_argument("--per-video", type=int, default=6)
    ap.add_argument("--videos", default=",".join(VIDEOS))
    ap.add_argument("--force", action="append", default=[], help="KEY=frame,frame")
    ap.add_argument("--no-drafts", action="store_true")
    ap.add_argument("--refresh-only", action="store_true", help="only rebuild manifests/previews")
    args = ap.parse_args()

    forced = {k: list(v) for k, v in FORCED.items()}
    for spec in args.force:
        k, _, fs = spec.partition("=")
        forced[k] = [int(x) for x in fs.split(",") if x]
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    (root / "classes.yaml").write_text(yaml.safe_dump({
        "unlabelled": R.UNLABELLED,
        "classes": [{"id": c.id, "name": c.name, "zh": c.zh, "bgr": list(c.colour)}
                    for c in R.CLASSES],
    }, allow_unicode=True, sort_keys=False), encoding="utf-8")  # fmt: skip
    for key in [k for k in args.videos.split(",") if k]:
        if key not in VIDEOS:
            raise SystemExit(f"unknown video key {key!r}; known: {sorted(VIDEOS)}")
        video, fdir, cfg = VIDEOS[key]
        vd = VideoDir(root, key)
        if args.refresh_only:
            for f in vd.frames():
                rec = vd.record(f)
                vd.write_preview(rec, R.rasterise(rec))
            vd.refresh_manifest()
            print(f"{key}: refreshed {len(vd.frames())} frames")
            continue
        paths = sorted(Path(fdir).glob("*.jpg"))
        frames = [int(p.stem) for p in paths]
        if not frames:
            print(f"{key}: no frames in {fdir}; skipped")
            continue
        area = None if args.no_drafts or not cfg else load_race_area(cfg)
        picked = choose(frames, paths, args.per_video, forced.get(key, []))
        made = kept = 0
        for f, why in picked.items():
            if vd.json_path(f).exists():
                kept += 1  # never overwrite an existing record (it may hold human work)
                continue
            src = Path(fdir) / f"{f:06d}.jpg"
            vd.frame_path(f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, vd.frame_path(f))
            img = cv2.imread(str(src))
            size = (img.shape[1], img.shape[0])
            rec = R.new_record(video, f, str(src), size)
            rec["selection_reason"] = why
            shapes = draft_shapes(area, f, size, cfg or "")
            if shapes:
                rec["shapes"] = shapes
                rec["status"] = R.DRAFT
                rec["draft_source"] = f"race-area config {cfg} (automatic draft)"
                rec["history"].append({"time": R.now(), "who": "make_region_templates.py",
                                       "what": f"{len(shapes)} draft polygons from "
                                               f"{cfg}"})  # fmt: skip
            vd.save(rec, "make_region_templates.py",
                    f"created ({rec['status']}; {len(shapes)} draft polygons)")  # fmt: skip
            made += 1
        vd.refresh_manifest()
        print(f"{key}: {made} new templates, {kept} existing kept, frames {sorted(picked)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
