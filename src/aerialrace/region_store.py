"""Layout of the region-annotation work directory (one folder per video).

<root>/<video_key>/frames/<frame:06d>.jpg     copy of the annotation frame (footage: not in git)
<root>/<video_key>/labels/<frame:06d>.json    record: polygons, status, annotator, reviewer, history
<root>/<video_key>/masks/<frame:06d>.png      label map rasterised from the record
                                              (255 = unlabelled)
<root>/<video_key>/previews/<frame:06d>.jpg   overlay for review
<root>/<video_key>/manifest.csv               one row per frame, rebuilt from the records
<root>/<video_key>/changes.csv                append-only log: time, frame, who, what
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from aerialrace import regions as R

MANIFEST_COLUMNS = ["video_key", "frame", "video", "image", "status", "status_zh", "shapes",
                    "labelled_fraction", "uncertain_fraction", "annotator", "reviewer",
                    "reviewed_at", "selection_reason", "draft_source"]  # fmt: skip


class VideoDir:
    def __init__(self, root: str | Path, key: str):
        self.root = Path(root)
        self.key = key
        self.dir = self.root / key

    def frame_path(self, f: int) -> Path:
        return self.dir / "frames" / f"{int(f):06d}.jpg"

    def json_path(self, f: int) -> Path:
        return self.dir / "labels" / f"{int(f):06d}.json"

    def mask_path(self, f: int) -> Path:
        return self.dir / "masks" / f"{int(f):06d}.png"

    def preview_path(self, f: int) -> Path:
        return self.dir / "previews" / f"{int(f):06d}.jpg"

    def frames(self) -> list[int]:
        return sorted(int(p.stem) for p in (self.dir / "labels").glob("*.json"))

    def record(self, f: int) -> dict:
        return R.load_record(self.json_path(f))

    def log(self, f: int, who: str, what: str) -> None:
        p = self.dir / "changes.csv"
        new = not p.exists()
        with p.open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["time", "frame", "who", "what"])
            w.writerow([R.now(), int(f), who, what])

    def save(self, rec: dict, who: str, what: str) -> np.ndarray:
        mask = R.save_record(rec, self.json_path(rec["frame"]), self.mask_path(rec["frame"]))
        self.write_preview(rec, mask)
        self.log(rec["frame"], who, what)
        self.refresh_manifest()
        return mask

    def write_preview(self, rec: dict, mask: np.ndarray, width: int = 1920) -> None:
        img = cv2.imread(str(self.frame_path(rec["frame"])))
        if img is None:
            raise R.RegionError(f"frame image missing: {self.frame_path(rec['frame'])}")
        vis = R.overlay(img, mask)
        for s in rec["shapes"]:
            pts = np.round(np.asarray(s["points"], float)).astype(np.int32).reshape(-1, 1, 2)
            k = R.class_id(s["label"])
            col = (255, 255, 255) if k == R.UNLABELLED else R.CLASSES[k].colour  # erased: white
            cv2.polylines(vis, [pts], True, col, max(2, img.shape[1] // 960))
        s = width / img.shape[1]
        vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        head = np.zeros((44, vis.shape[1], 3), np.uint8)
        who = f"annotator {rec['annotator'] or '-'}, reviewer {rec['reviewer'] or '-'}"
        text = f"{self.key} frame {rec['frame']}  status: {rec['status']}  ({who})"
        if rec["status"] != R.REVIEWED:
            text += "  NOT REVIEWED: not ground truth"
        cv2.putText(head, text, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        out = np.vstack([head, vis, R.legend(vis.shape[1])])
        self.preview_path(rec["frame"]).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.preview_path(rec["frame"])), out, [cv2.IMWRITE_JPEG_QUALITY, 88])

    def refresh_manifest(self) -> list[dict]:
        rows = []
        for f in self.frames():
            rec = self.record(f)
            mask = R.rasterise(rec)
            n = mask.size
            rows.append({
                "video_key": self.key, "frame": f, "video": rec["video"], "image": rec["image"],
                "status": rec["status"], "status_zh": R.STATUS_ZH[rec["status"]],
                "shapes": len(rec["shapes"]),
                "labelled_fraction": round(float((mask != R.UNLABELLED).sum() / n), 4),
                "uncertain_fraction": round(float((mask == R.UNCERTAIN).sum() / n), 4),
                "annotator": rec.get("annotator", ""), "reviewer": rec.get("reviewer", ""),
                "reviewed_at": rec.get("reviewed_at", ""),
                "selection_reason": rec.get("selection_reason", ""),
                "draft_source": rec.get("draft_source", ""),
            })  # fmt: skip
        with (self.dir / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, MANIFEST_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        return rows


def video_keys(root: str | Path) -> list[str]:
    return sorted(p.parent.name for p in Path(root).glob("*/manifest.csv"))


def load_split(path: str | Path) -> dict[str, list[str]]:
    """Video-level split file: {train: [keys], val: [keys], test: [keys], ...}. A video key may
    appear in one set only; frames of one video are never spread over several sets."""
    import yaml

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    sets = {k: list(cfg.get(k) or []) for k in ("train", "val", "test")}
    seen: dict[str, str] = {}
    for name, keys in sets.items():
        for k in keys:
            if k in seen:
                raise R.RegionError(
                    f"video {k!r} is in both {seen[k]!r} and {name!r}: split by video"
                )
            seen[k] = name
    return sets


def reviewed_frames(root: str | Path, keys: list[str]) -> tuple[list[dict], list[dict]]:
    """(usable, refused): usable = frames whose record is REVIEWED and whose mask still matches
    the approved hash; refused = every other frame, with the reason."""
    usable, refused = [], []
    for key in keys:
        vd = VideoDir(root, key)
        if not vd.dir.is_dir():
            refused.append({"video_key": key, "frame": None, "why": "no annotation folder"})
            continue
        for f in vd.frames():
            rec = vd.record(f)
            mask = R.load_mask(vd.mask_path(f)) if vd.mask_path(f).exists() else R.rasterise(rec)
            if R.usable_for_training(rec, mask) and (mask == R.rasterise(rec)).all():
                usable.append({"video_key": key, "frame": f, "image": str(vd.frame_path(f)),
                               "mask": str(vd.mask_path(f)),
                               "reviewer": rec["reviewer"]})  # fmt: skip
            else:
                why = (f"status {rec['status']}" if rec["status"] != R.REVIEWED
                       else "mask changed after review")  # fmt: skip
                refused.append({"video_key": key, "frame": f, "why": why})
    return usable, refused
