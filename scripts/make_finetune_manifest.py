"""Data manifest and video-level folds for a detector fine-tuning run (no PyTorch needed).

    python scripts/make_finetune_manifest.py
        --out 人工标注/赛车标注/training_runs/<run>/data_manifest.json
        --video single_lap=人工标注/赛车标注/single_lap
        --video overtaking=人工标注/赛车标注/overtaking

        [--table NAME=FILE] [--group NAME=VENUE]
        [--split "NAME:train=a,b:val=c"] ...

Each --video NAME=DIR needs DIR/frames/<frame>.jpg and the reviewed table, DIR/annotations/
boxes_ai_draft.csv by default (DIR/boxes_ai_draft.csv in the layout before 2026-10-18) or the file
given with --table NAME=FILE. DIR/metadata/sampling.json (or DIR/sampling.json) gives the frame
size; when it is missing, the size of the labelled JPGs is used (they must all agree). The
manifest records, per video: the table and its SHA-256, the frame size (checked against every JPG
used), the labelled frames and boxes, the classes, where the boxes came from, and the sampled
frames left out because they have no box. A frame without a box is NOT taken as "no car in view"
(the car may be hidden, out of frame or unconfirmed), so it is used neither for training nor for
scoring.
Every row must be checked (``checked_by`` filled); otherwise the run stops. F1 Start (not
reviewed) and Solberg (no licence for internal training) are refused.

Folds are by video, never by frame. Without --split: fold k trains on the k-th --video and
validates on the other(s), and "final" trains on all of them with no held-out video (as before).
With --split, only the named splits are written: each lists its training and held-out ("val")
videos, which must not overlap. --group NAME=VENUE records videos that share a venue or event;
a split that has one group on both sides is flagged ``same_group_in_train_and_val``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import cv2
import pandas as pd

from aerialrace import runinfo

BLOCKED = {
    "f1_start": "F1 Start annotations are not reviewed and must not be used",
    "solberg": "Solberg footage has no licence for internal training",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first(*paths: Path) -> Path:
    """The first existing path (the 人工标注/赛车标注 layout first, then the older flat one)."""
    return next((p for p in paths if p.exists()), paths[0])


def video_entry(name: str, d: Path, table: Path | None = None) -> dict:
    for key, why in BLOCKED.items():
        if key in name.lower() or key in d.name.lower():
            raise SystemExit(f"{name}: {why}")
    table = table or first(d / "annotations" / "boxes_ai_draft.csv", d / "boxes_ai_draft.csv")
    t = pd.read_csv(table, encoding="utf-8-sig")
    unchecked = t[t.checked_by.fillna("").astype(str).str.strip() == ""]
    if len(unchecked):
        raise SystemExit(f"{name}: {len(unchecked)} rows without checked_by: not a reviewed table")
    if t[["x", "y", "w", "h"]].isna().any().any():
        raise SystemExit(f"{name}: rows without a box in {table}")
    jpgs = {int(p.stem): p for p in (d / "frames").glob("*.jpg") if p.stem.isdigit()}
    labelled = sorted(int(f) for f in t.frame.unique())
    missing = [f for f in labelled if f not in jpgs]
    if missing:
        raise SystemExit(f"{name}: labelled frames without a JPG: {missing}")
    sp = first(d / "metadata" / "sampling.json", d / "sampling.json")
    samp = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    if samp:
        W, H, size_from = int(samp["width"]), int(samp["height"]), "sampling.json"
    else:
        H, W = cv2.imread(str(jpgs[labelled[0]])).shape[:2]
        size_from = "labelled JPGs (no sampling.json)"
    for f in labelled:
        h, w = cv2.imread(str(jpgs[f])).shape[:2]
        if (w, h) != (W, H):
            raise SystemExit(f"{name}: frame {f} is {w}x{h}, {size_from} says {W}x{H}")
    out = t[(t.x < 0) | (t.y < 0) | (t.x + t.w > W) | (t.y + t.h > H) | (t.w <= 0) | (t.h <= 0)]
    if len(out):
        raise SystemExit(f"{name}: {len(out)} boxes outside the {W}x{H} frame")
    status = next((c for c in ("review_status", "annotation_status") if c in t), None)
    origin = next((c for c in ("annotator", "box_source") if c in t), None)
    return {
        "name": name,
        "dir": d.as_posix(),
        "video": str(t.video.iloc[0]),
        "table": table.as_posix(),
        "table_sha256": sha256(table),
        "frame_size": [W, H],
        "frame_size_from": size_from,
        "fps": samp.get("fps"),
        "sampling_interval_s": samp.get("sampling_interval_s"),
        "sampled_frames": len(jpgs),
        "labelled_frames": labelled,
        "boxes": len(t),
        "boxes_per_frame": {
            str(k): int(v) for k, v in t.groupby("frame").size().value_counts().items()
        },
        "class": "car (COCO id 2; every reviewed box is a race car)",
        "table_classes": sorted(t["class"].astype(str).unique()) if "class" in t else ["(none)"],
        "excluded_frames": sorted(set(jpgs) - set(labelled)),
        "excluded_reason": "sampled frame without a reviewed box: car hidden, out of frame or "
        "unconfirmed; not used as a negative for training or scoring",
        "review": sorted(t[status].astype(str).unique()) if status else [],
        "checked_by": sorted(t.checked_by.astype(str).unique()),
        "box_origin": t[origin].astype(str).value_counts().to_dict() if origin else {},
    }


def parse_split(spec: str, names: list[str]) -> dict:
    """``NAME:train=a,b:val=c`` -> {"fold": NAME, "train": [a, b], "val": [c]}."""
    name, *parts = spec.split(":")
    fold = {"fold": name, "train": [], "val": []}
    for part in parts:
        key, _, vals = part.partition("=")
        if key not in ("train", "val"):
            raise SystemExit(f"split {name}: unknown part {key!r} (train=... / val=...)")
        fold[key] = [v for v in vals.split(",") if v]
    unknown = [v for v in fold["train"] + fold["val"] if v not in names]
    if unknown:
        raise SystemExit(f"split {name}: videos not given with --video: {unknown}")
    both = set(fold["train"]) & set(fold["val"])
    if both or not fold["train"]:
        raise SystemExit(f"split {name}: needs training videos and no video on both sides {both}")
    return fold


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--video", action="append", required=True, help="NAME=DIR")
    ap.add_argument("--table", action="append", default=[], help="NAME=FILE (reviewed table)")
    ap.add_argument("--group", action="append", default=[], help="NAME=VENUE (shared venue)")
    ap.add_argument("--split", action="append", default=[], help="NAME:train=a,b:val=c")
    args = ap.parse_args()
    runinfo.configure(roots=[Path(args.out).absolute().parent], args=args)
    tables = dict(spec.split("=", 1) for spec in args.table)
    groups = dict(spec.split("=", 1) for spec in args.group)
    vids = []
    for spec in args.video:
        name, _, d = spec.partition("=")
        vids.append(video_entry(name, Path(d), Path(tables[name]) if name in tables else None))
        vids[-1]["group"] = groups.get(name)
    names = [v["name"] for v in vids]
    folds = []
    if args.split:
        for spec in args.split:
            fold = parse_split(spec, names)
            same = sorted(
                {groups[n] for n in fold["train"] if n in groups}
                & {groups[n] for n in fold["val"] if n in groups}
            )
            fold["same_group_in_train_and_val"] = same
            folds.append(fold)
    else:
        if len(names) >= 2:
            for i, train in enumerate(names, 1):  # fold i trains on the i-th video
                val = [n for n in names if n != train]
                folds.append({"fold": f"fold{i}", "train": [train], "val": val})
        note = "uses every reviewed frame of both videos: no held-out video"
        folds.append({"fold": "final", "train": names, "val": [], "note": note})
    for f in folds:
        for part in ("train", "val"):
            f[f"{part}_frames"] = sum(
                len(v["labelled_frames"]) for v in vids if v["name"] in f[part]
            )
            f[f"{part}_boxes"] = sum(v["boxes"] for v in vids if v["name"] in f[part])
    man = {
        "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "videos": vids,
        "folds": folds,
        "not_used": "F1 Start (f1_start_crash): annotation not reviewed; Solberg: no licence for "
        "internal training. Both are refused by this tool.",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    for f in folds:
        tr = f"{f['train']} ({f['train_frames']} frames, {f['train_boxes']} boxes)"
        va = f"{f['val']} ({f['val_frames']} frames, {f['val_boxes']} boxes)"
        print(f"{f['fold']}: train {tr} | val {va}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
