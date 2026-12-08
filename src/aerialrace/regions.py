"""Scene regions per pixel (track, run-off, pit, car park ...): masks, review status, box tags.

Optional and used for tagging, analysis and evaluation only: a region never removes a detection,
a truth box or a track. A car on the grass or in the run-off is exactly what the project keeps.

Label maps are single-channel PNGs with one class id per pixel (the annotation tool's keys
1-6 and the user's "class N" are the id + 1):

    0 track            赛道
    1 runoff_grass     缓冲区、草地及其他可能出现事故赛车的区域（围墙旁的缓冲区按实际地面归此类）
    2 pit              维修区、维修通道
    3 parking_paddock  停车场、围场及服务道路（含场馆外的公共道路：用户 2026-10-17 确认）
    4 fixed_scene      看台、建筑、广告牌、围墙本身、远处树木、天空等固定场景
    5 uncertain        不确定（人工明确标为不确定，含边界不清处）
  255 unlabelled       未标注：不是背景，也不是负样本；训练与评估都忽略

"Not asphalt" never means "outside the race": run-off and grass (1) are kept apart from car
parks and the paddock (3). Each annotated frame has a JSON record (the source of truth: polygons
painted in order, so a later shape covers an earlier one), a PNG rasterised from it and a review
status. Only ``reviewed`` masks may be used for training or reported as metrics. A shape
labelled "unlabelled" erases what is under it (screen-recording overlays, player controls,
letterbox bars, logos: not ground, so ignored).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from aerialrace.runinfo import note_input


@dataclass(frozen=True)
class RegionClass:
    id: int
    name: str
    zh: str
    colour: tuple[int, int, int]  # BGR for drawing


CLASSES = (
    RegionClass(0, "track", "赛道", (90, 90, 90)),
    RegionClass(1, "runoff_grass", "缓冲区/草地/可能的事故区域", (60, 200, 60)),
    RegionClass(2, "pit", "维修区/维修通道", (0, 200, 255)),
    RegionClass(3, "parking_paddock", "停车场/围场/服务道路", (200, 80, 200)),
    RegionClass(4, "fixed_scene", "看台/建筑/广告牌等固定场景", (200, 160, 60)),
    RegionClass(5, "uncertain", "不确定", (0, 0, 220)),
)
UNLABELLED = 255
UNCERTAIN = 5
BY_NAME = {c.name: c for c in CLASSES}
NAMES = {c.id: c.name for c in CLASSES} | {UNLABELLED: "unlabelled"}
TRAIN_CLASSES = tuple(c.id for c in CLASSES if c.id != UNCERTAIN)  # 5 learnable classes

# review status of one frame's mask
UNLABELLED_STATUS = "unlabelled"  # 未标注
DRAFT = "draft_pending_review"  # 自动初稿，待人工审核
IN_PROGRESS = "human_in_progress"  # 人工标注中，未审核
REVIEWED = "reviewed"  # 已由人工审核（需要审核者和时间）
STATUSES = (UNLABELLED_STATUS, DRAFT, IN_PROGRESS, REVIEWED)
STATUS_ZH = {UNLABELLED_STATUS: "未标注", DRAFT: "自动初稿，待人工审核",
             IN_PROGRESS: "人工标注中（未审核）", REVIEWED: "已审核"}  # fmt: skip


_PIT = ("pit",)
_PARKING = ("paddock", "car_park", "service", "plaza", "yard", "auto_static", "parking", "apron")


def zone_class(name: str) -> str:
    """Region class suggested by a race-area zone name (for drafts and the race-area prior):
    pit -> pit; paddock, car park, service road, plaza, yard, parked vehicles -> parking_paddock;
    anything else -> uncertain. A suggestion only: the zones were drawn to cover parked cars'
    centres, not the region's true edge."""
    n = name.lower()
    if any(k in n for k in _PIT):
        return "pit"
    if any(k in n for k in _PARKING):
        return "parking_paddock"
    return "uncertain"


class RegionError(RuntimeError):
    """A region record or mask is unusable for the requested purpose."""


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def class_id(label: str | int) -> int:
    if isinstance(label, (int, np.integer)):
        if int(label) in NAMES:
            return int(label)
        raise RegionError(f"unknown region class id {label}")
    if label in BY_NAME:
        return BY_NAME[label].id
    if label == "unlabelled":  # eraser: overlays, player controls, letterbox bars stay ignored
        return UNLABELLED
    raise RegionError(f"unknown region class {label!r}; known: {sorted(BY_NAME)}")


# ------------------------------------------------------------------ records and masks


def new_record(video: str, frame: int, image: str, size: tuple[int, int]) -> dict:
    """Empty record: every pixel unlabelled."""
    return {
        "video": video,
        "frame": int(frame),
        "image": image,
        "width": int(size[0]),
        "height": int(size[1]),
        "status": UNLABELLED_STATUS,
        "shapes": [],
        "annotator": "",
        "reviewer": "",
        "reviewed_at": "",
        "mask_sha256": "",
        "history": [{"time": now(), "who": "make_region_templates.py", "what": "empty template"}],
    }


def rasterise(record: dict) -> np.ndarray:
    """Label map of a record: shapes painted in order onto UNLABELLED."""
    mask = np.full((record["height"], record["width"]), UNLABELLED, np.uint8)
    for s in record["shapes"]:
        pts = np.round(np.asarray(s["points"], float)).astype(np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(mask, [pts.reshape(-1, 1, 2)], class_id(s["label"]))
    return mask


def mask_sha256(mask: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()


def save_record(record: dict, json_path: Path, mask_path: Path) -> np.ndarray:
    mask = rasterise(record)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(mask_path), mask):
        raise RegionError(f"could not write {mask_path}")
    if record["status"] == REVIEWED and record.get("mask_sha256") != mask_sha256(mask):
        raise RegionError("a reviewed record changed: reopen it before editing (approve again)")
    json_path.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    return mask


def load_record(json_path: Path) -> dict:
    note_input(json_path)
    rec = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if rec.get("status") not in STATUSES:
        raise RegionError(f"{json_path}: unknown status {rec.get('status')!r}")
    return rec


def load_mask(path: Path) -> np.ndarray:
    note_input(path)
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None or m.ndim != 2:
        raise RegionError(f"not a single-channel label map: {path}")
    bad = set(np.unique(m).tolist()) - set(NAMES)
    if bad:
        raise RegionError(f"{path}: unknown class ids {sorted(bad)}")
    return m


def approve(record: dict, reviewer: str, reviewed_on: str = "", note: str = "") -> dict:
    """Mark a record reviewed by a named person (the only way to reach REVIEWED).

    ``reviewed_on``: the date the person reviewed it, when it is recorded later (default: now);
    the history entry keeps the time it was recorded as well."""
    if not reviewer.strip():
        raise RegionError("a reviewer name is required to approve a mask")
    mask = rasterise(record)
    if (mask != UNLABELLED).sum() == 0:
        raise RegionError("nothing is labelled: an empty mask cannot be approved")
    t = now()
    record.update(status=REVIEWED, reviewer=reviewer.strip(), reviewed_at=reviewed_on or t,
                  mask_sha256=mask_sha256(mask))  # fmt: skip
    what = f"approved (reviewed) by {reviewer.strip()} on {reviewed_on or t}"
    record["history"].append({"time": t, "who": reviewer.strip(),
                              "what": f"{what}; {note}" if note else what})  # fmt: skip
    return record


def reopen(record: dict, who: str, why: str = "") -> dict:
    record.update(status=IN_PROGRESS, reviewer="", reviewed_at="", mask_sha256="")
    record["history"].append({"time": now(), "who": who, "what": f"reopened {why}".strip()})
    return record


def usable_for_training(record: dict, mask: np.ndarray) -> bool:
    return record.get("status") == REVIEWED and record.get("mask_sha256") == mask_sha256(mask)


# ------------------------------------------------------------------ drawing


def colourise(labels: np.ndarray) -> np.ndarray:
    out = np.zeros((*labels.shape, 3), np.uint8)
    for c in CLASSES:
        out[labels == c.id] = c.colour
    return out


def overlay(img: np.ndarray, labels: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Region colours over the frame; unlabelled pixels left as they are."""
    col = colourise(labels)
    m = labels != UNLABELLED
    out = img.copy()
    out[m] = (alpha * col[m] + (1 - alpha) * img[m]).astype(np.uint8)
    return out


def legend(width: int, statuses: str = "") -> np.ndarray:
    bar = np.zeros((40, width, 3), np.uint8)
    x = 8
    for c in CLASSES:
        cv2.rectangle(bar, (x, 10), (x + 22, 30), c.colour, -1)
        cv2.putText(bar, c.name, (x + 28, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        x += 40 + 11 * len(c.name)
    cv2.putText(bar, f"no colour = unlabelled (ignored) {statuses}", (x, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)  # fmt: skip
    return bar


# ------------------------------------------------------------------ boxes -> regions


def box_point(x: float, y: float, w: float, h: float) -> tuple[float, float]:
    """Bottom centre of a box: where an aerial view's car meets the ground (approximately)."""
    return x + w / 2.0, y + h


def region_at(labels: np.ndarray, conf: np.ndarray | None, pt, radius: int = 2):
    """Majority class in a (2r+1)^2 window around ``pt`` (clipped into the frame), its share
    of the window and the mean confidence of those pixels. Unlabelled pixels never win a vote
    against labelled ones; a window with nothing labelled returns UNLABELLED."""
    hgt, wid = labels.shape
    cx = int(np.clip(round(pt[0]), 0, wid - 1))
    cy = int(np.clip(round(pt[1]), 0, hgt - 1))
    win = labels[max(0, cy - radius) : cy + radius + 1, max(0, cx - radius) : cx + radius + 1]
    vals, counts = np.unique(win[win != UNLABELLED], return_counts=True)
    if len(vals) == 0:
        return UNLABELLED, 0.0, 0.0, (cx, cy)
    k = int(vals[np.argmax(counts)])
    share = float(counts.max() / win.size)
    c = 1.0
    if conf is not None:
        cw = conf[max(0, cy - radius) : cy + radius + 1, max(0, cx - radius) : cx + radius + 1]
        c = float(cw[win == k].mean())
    return k, share, c, (cx, cy)


def tag_boxes(rows, segs: dict, min_conf: float = 0.5, backend: str = "") -> list[dict]:
    """Append region columns to every row (frame, x, y, w, h, ...); never drops or edits one.

    ``segs``: frame -> (labels, conf or None). Rows on frames without a segmentation get
    region_class "not_segmented". A class whose confidence (times the share of the window it
    holds) is below ``min_conf`` is reported as "uncertain", with the raw class kept.
    """
    out = []
    for r in rows:
        r = dict(r)
        px, py = box_point(float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"]))
        seg = segs.get(int(r["frame"]))
        r.update(region_point="bottom_centre", region_x=round(px, 1), region_y=round(py, 1),
                 region_backend=backend)  # fmt: skip
        if seg is None:
            r.update(region_class="not_segmented", region_raw_class="", region_conf=0.0)
            out.append(r)
            continue
        k, share, c, _ = region_at(seg[0], seg[1], (px, py))
        score = c * share
        raw = NAMES[k]
        low = k in (UNLABELLED, UNCERTAIN) or score < min_conf
        r.update(region_class="uncertain" if low else raw, region_raw_class=raw,
                 region_conf=round(score, 3))  # fmt: skip
        out.append(r)
    return out


# ------------------------------------------------------------------ metrics


def confusion(gt: np.ndarray, pred: np.ndarray, n: int = len(CLASSES)) -> np.ndarray:
    """n x n counts over pixels whose GT is a learnable class (unlabelled and uncertain GT are
    ignored); predictions outside 0..n-1 (e.g. unlabelled) count in the uncertain column."""
    keep = (gt != UNLABELLED) & (gt != UNCERTAIN)
    g = gt[keep].astype(np.int64)
    p = pred[keep].astype(np.int64)
    p[(p < 0) | (p >= n)] = UNCERTAIN
    return np.bincount(g * n + p, minlength=n * n).reshape(n, n)


def per_class_scores(cm: np.ndarray) -> dict:
    """IoU and Dice per learnable class from a confusion matrix (None where undefined)."""
    out = {}
    for c in TRAIN_CLASSES:
        tp = cm[c, c]
        fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp
        gt_px = int(cm[c].sum())
        iou = tp / (tp + fp + fn) if tp + fp + fn else None
        dice = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
        out[NAMES[c]] = {"gt_pixels": gt_px, "pred_pixels": int(cm[:, c].sum()),
                         "iou": None if iou is None else round(float(iou), 4),
                         "dice": None if dice is None else round(float(dice), 4),
                         "abstained_as_uncertain": int(cm[c, UNCERTAIN])}  # fmt: skip
    return out
