"""Scene regions per pixel for chosen frames, and region tags for car boxes (optional tool).

    python scripts/segment_regions.py --backend onnx --model M.onnx [--model-meta M.json]
        (--frames-dir DIR [--frames F,F] | --video V --frames F,F) --out-dir OUT
        [--dets detections.csv] [--truth truth.csv] [--tracks tracks.csv] [--video-name NAME]
        [--min-conf 0.5]

Backends:
  onnx       a local semantic-segmentation ONNX (logits N x C x H x W; class order and input
             size from --model-meta, written by scripts/train_region_seg.py). NO such model
             exists in this project yet: without one the run stops with exit code 2.
  masks      the label maps of the annotation work directory (--masks-root, --masks-video):
             reviewed frames only, unless --allow-drafts (then confidence 0.5 and every output
             says the masks are not reviewed).
  race-area  a coarse prior from a race-area config (--race-area): excluded zones become pit /
             parking_paddock (confidence 0.9 confirmed, 0.6 candidate); every other pixel is
             UNLABELLED, i.e. unknown. Not segmentation, a starting point for comparison.

Writes OUT/labels/<frame>.png (class ids, 255 = no decision), OUT/confidence/<frame>.png
(0-255), OUT/overlays/<frame>.jpg, OUT/region_fractions.csv and OUT/run.json. With --dets /
--truth / --tracks, writes <name>_regions.csv: EVERY input row, unchanged, plus region_point
(bottom_centre), region_x, region_y, region_class, region_raw_class, region_conf and
region_backend. Low confidence -> "uncertain"; frames without a segmentation ->
"not_segmented". Nothing is filtered, so full-frame results stay the main results.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from aerialrace import regions as R
from aerialrace import runinfo
from aerialrace.race_area import RaceAreaError, load_race_area
from aerialrace.region_store import VideoDir


class NoModel(RuntimeError):
    pass


def onnx_backend(model: str, meta_path: str | None):
    if not model or not Path(model).is_file():
        raise NoModel(
            f"NO SEGMENTATION MODEL: {model or '(none given)'} not found. This project has no "
            "scene-segmentation weights; train one on REVIEWED masks with "
            "scripts/train_region_seg.py, or use --backend masks / race-area."
        )
    meta = json.loads(
        Path(meta_path or Path(model).with_suffix(".json")).read_text(encoding="utf-8")
    )
    net = cv2.dnn.readNetFromONNX(model)
    ids = [R.class_id(n) for n in meta["classes"]]
    w, h = meta["input_size"]
    mean = np.array(meta.get("mean", [0.485, 0.456, 0.406]), np.float32)
    std = np.array(meta.get("std", [0.229, 0.224, 0.225]), np.float32)

    def run(img):
        x = (
            cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32)
            / 255.0
        )
        x = ((x - mean) / std).transpose(2, 0, 1)[None]
        net.setInput(np.ascontiguousarray(x))
        logits = net.forward()[0]  # C x h x w
        e = np.exp(logits - logits.max(0, keepdims=True))
        prob = e / e.sum(0, keepdims=True)
        prob = np.stack([cv2.resize(p, (img.shape[1], img.shape[0])) for p in prob])
        k = prob.argmax(0)
        return np.array(ids, np.uint8)[k], prob.max(0)

    sha = hashlib.sha256(Path(model).read_bytes()).hexdigest()
    return run, {"model": model, "model_sha256": sha,
                 "meta": meta}  # fmt: skip


def masks_backend(root: str, key: str, allow_drafts: bool):
    vd = VideoDir(root, key)

    def run(img, frame):
        if not vd.json_path(frame).exists():
            return None
        rec = vd.record(frame)
        labels = R.rasterise(rec)
        reviewed = R.usable_for_training(rec, labels)
        if not reviewed and not allow_drafts:
            return None
        conf = np.where(labels == R.UNLABELLED, 0.0, 1.0 if reviewed else 0.5).astype(np.float32)
        return labels, conf

    return run, {"masks_root": root, "masks_video": key, "allow_drafts": allow_drafts}


def race_area_backend(config: str):
    area = load_race_area(config)
    if area is None:
        raise SystemExit("--race-area is required for --backend race-area")
    c = 0.9 if area.status == "confirmed" else 0.6

    def run(img, frame):
        labels = np.full(img.shape[:2], R.UNLABELLED, np.uint8)
        try:
            _, exc = area.polygons(frame)
        except RaceAreaError:
            return None
        for z, poly in exc:
            cv2.fillPoly(labels, [np.round(poly).astype(np.int32).reshape(-1, 1, 2)],
                         R.class_id(R.zone_class(z.name)))  # fmt: skip
        return labels, np.where(labels == R.UNLABELLED, 0.0, c).astype(np.float32)

    return run, {"race_area": config, "race_area_status": area.status}


def frames_to_run(args) -> list[tuple[int, np.ndarray]]:
    wanted = [int(x) for x in args.frames.split(",") if x] if args.frames else None
    if args.frames_dir:
        paths = sorted(Path(args.frames_dir).glob("*.jpg"))
        for p in paths:
            f = int(p.stem)
            if wanted is None or f in wanted:
                yield f, cv2.imread(str(p))
        return
    if not (args.video and wanted):
        raise SystemExit("give --frames-dir, or --video with --frames")
    from aerialrace.video import iter_frames

    for i, _, img in iter_frames(args.video, start=min(wanted), stop=max(wanted) + 1):
        if i in wanted:
            yield i, img


def tag_table(path: str, segs: dict, args, backend: str, out: Path) -> dict:
    df = pd.read_csv(path, encoding="utf-8-sig")
    rows = df.to_dict("records")
    if args.video_name and "video" in df:
        other = [r["video"] != args.video_name for r in rows]
    else:
        other = [False] * len(rows)
    has_box = [all(pd.notna(r.get(k)) for k in ("x", "y", "w", "h")) for r in rows]
    todo = [r for r, o, b in zip(rows, other, has_box, strict=True) if b and not o]
    tagged = R.tag_boxes(todo, segs, args.min_conf, backend)
    it = iter(tagged)
    full = []
    for r, o, b in zip(rows, other, has_box, strict=True):
        if b and not o:
            full.append(next(it))
        else:
            full.append(dict(r, region_point="", region_x="", region_y="", region_backend=backend,
                             region_class="no_box" if not b else "other_video",
                             region_raw_class="", region_conf=0.0))  # fmt: skip
    res = pd.DataFrame(full)
    assert len(res) == len(df), "a row was lost"
    name = Path(path).stem
    res.to_csv(out / f"{name}_regions.csv", index=False)
    return {"input": path, "rows": len(df), "written": len(res),
            "by_region": res.region_class.value_counts().to_dict()}  # fmt: skip


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", choices=("onnx", "masks", "race-area"), required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--model-meta", default=None)
    ap.add_argument("--masks-root", default="人工标注/区域标注")
    ap.add_argument("--masks-video", default=None)
    ap.add_argument("--allow-drafts", action="store_true")
    ap.add_argument("--race-area", default=None)
    ap.add_argument("--frames-dir", default=None)
    ap.add_argument("--video", default=None, help="decode frames from this video (with --frames)")
    ap.add_argument("--frames", default=None, help="F,F,... (default: every JPG in --frames-dir)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dets", default=None)
    ap.add_argument("--truth", default=None)
    ap.add_argument("--tracks", default=None)
    ap.add_argument("--video-name", default=None, help="tag only rows whose 'video' equals this")
    ap.add_argument("--min-conf", type=float, default=0.5)
    args = ap.parse_args()
    runinfo.configure(roots=[Path(args.out_dir).absolute()], args=args)

    try:
        if args.backend == "onnx":
            net, info = onnx_backend(args.model, args.model_meta)
            run = lambda img, f: net(img)  # noqa: E731
        elif args.backend == "masks":
            if not args.masks_video:
                ap.error("--backend masks needs --masks-video")
            run, info = masks_backend(args.masks_root, args.masks_video, args.allow_drafts)
        else:
            run, info = race_area_backend(args.race_area)
    except NoModel as e:
        print(e)
        return 2
    out = Path(args.out_dir)
    for d in ("labels", "confidence", "overlays"):
        (out / d).mkdir(parents=True, exist_ok=True)
    segs, fractions = {}, []
    for f, img in frames_to_run(args):
        res = run(img, f)
        if res is None:
            continue
        labels, conf = res
        segs[f] = (labels, conf)
        cv2.imwrite(str(out / "labels" / f"{f:06d}.png"), labels)
        cv2.imwrite(str(out / "confidence" / f"{f:06d}.png"), np.round(conf * 255).astype(np.uint8))
        vis = R.overlay(img, labels)
        s = 1920 / vis.shape[1]
        vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        note = f"{args.backend}: {'NOT REVIEWED masks' if args.allow_drafts else ''}"
        cv2.putText(
            vis, f"frame {f} {note}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2
        )
        vis = np.vstack([vis, R.legend(vis.shape[1])])
        cv2.imwrite(str(out / "overlays" / f"{f:06d}.jpg"), vis,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])  # fmt: skip
        for k in list(R.NAMES):
            m = labels == k
            if m.any():
                fractions.append({"frame": f, "class": R.NAMES[k],
                                  "fraction": round(float(m.mean()), 4),
                                  "mean_conf": round(float(conf[m].mean()), 3)})  # fmt: skip
    with (out / "region_fractions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["frame", "class", "fraction", "mean_conf"])
        w.writeheader()
        w.writerows(fractions)
    masks_only = (not args.allow_drafts) if args.backend == "masks" else None
    summary = {"backend": args.backend, **info, "frames_segmented": sorted(segs),
               "min_conf": args.min_conf, "box_point": "bottom_centre (x + w/2, y + h), 5x5 window",
               "reviewed_masks_only": masks_only, "tables": {}}  # fmt: skip
    for kind in ("dets", "truth", "tracks"):
        if getattr(args, kind):
            summary["tables"][kind] = tag_table(getattr(args, kind), segs, args, args.backend, out)
    (out / "run.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str),
                                  encoding="utf-8")  # fmt: skip
    shown = {k: v for k, v in summary.items() if k != "meta"}
    print(json.dumps(shown, indent=1, ensure_ascii=False,
                     default=str))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
