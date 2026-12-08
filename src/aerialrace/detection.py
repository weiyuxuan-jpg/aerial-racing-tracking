"""Car detection with a user-supplied, local detection model (none ships with the project).

The project has no trained detector: no weights, and no detection framework installed (checked
2026-10-15; see docs/detection_and_multi_tracking.md). This module loads **local** ONNX weights
with OpenCV's DNN module, which the project already has, so no new dependency is needed. Nothing
is downloaded. Without weights, or when OpenCV cannot load them, it raises
``DetectorUnavailable`` with the reason; callers must say so, never fall back silently.

Supported output layouts (choose ``format``):
  ``yolox``    (1, N, 5 + C): cx, cy, w, h, objectness, class scores; YOLOX exports. With
               ``decoded=False`` the boxes are raw grid offsets (the OpenCV Model Zoo YOLOX ONNX),
               decoded here with strides 8 / 16 / 32. Input: BGR 0-255, letterboxed to the top
               left, padding 114.
  ``yolov8``   (1, 4 + C, N): cx, cy, w, h, class scores (no objectness), the layout of
               Ultralytics-style exports. Input: RGB / 255, centred letterbox, padding 114.
               Mind the licence of the weights you load (Ultralytics models are AGPL-3.0).

Small cars in 4K aerial frames: ``tiled_detect`` runs the model on overlapping full-resolution
tiles (plus, optionally, the whole frame for large cars) and merges the boxes with NMS, so a
30-60 px car is not shrunk away by downscaling the whole frame to the model input. A tile that
cuts a large car yields a partial box that IoU-based NMS keeps next to the whole-car box; the
``tile_merge`` steps (``merge_tile_boxes``: border / size / contained) remove such partial
boxes. ``contained`` is the default since 2026-10-17 (the user's decision after
人工标注/赛车标注/training_runs/20261017_false_box_reduction/); ``tile_merge="nms"`` gives the
plain NMS of every run made before.

This code has **not been run on a real model** here (none is available); the decoding and tiling
are unit-tested on synthetic network outputs only.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

Box = tuple[float, float, float, float]  # x, y, w, h (full-resolution px)

COCO80 = (
    "person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant "
    "stop_sign parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe "
    "backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat "
    "baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork knife spoon "
    "bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch "
    "potted_plant bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave "
    "oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier toothbrush"
).split()


class DetectorUnavailable(RuntimeError):
    """No usable detector: missing weights, unloadable model, or no matching class."""


@dataclass
class Detection:
    box: Box
    score: float
    label: str
    source: str  # "detector:<name>" for model boxes; other sources never use this class


@dataclass
class DetectorSpec:
    weights: str  # local path to an ONNX file
    format: str = "yolox"  # yolox | yolov8
    decoded: bool = False  # yolox only: True if the export already decodes the grid
    input_size: int = 640
    classes: tuple[str, ...] = ("car",)  # class names kept (COCO: car; add truck if needed)
    names_file: str | None = None  # one class name per line; default: COCO-80
    score_threshold: float = 0.3
    nms_iou: float = 0.5
    tile: int | None = 640  # tile side in full-resolution px; None = whole frame only
    tile_overlap: float = 0.25
    full_frame: bool = True  # also run on the whole frame (letterboxed) for large cars
    class_aware_nms: bool = False  # True: NMS per class (to keep every class for analysis)
    name: str = ""  # shown in reports; default: the weights file name
    # How tile and whole-frame boxes are merged (see merge_tile_boxes): "nms" (IoU only, the
    # setting of every run before 2026-10-17) or a "+"-joined set of the extra steps in
    # TILE_MERGE_STEPS, e.g. "border+contained". Default: "contained".
    tile_merge: str = "contained"
    contained_frac: float = 0.8  # contained: share of a box's area inside a higher-scoring box
    border_margin: float = 4.0  # border: px from an inner tile edge that count as touching it
    large_frac: float = 0.25  # size: tile boxes with longer side >= this * tile are dropped

    def __post_init__(self):
        merge_steps(self.tile_merge)  # refuse an unknown merge before any frame is run

    @classmethod
    def from_config(cls, cfg: dict | None) -> DetectorSpec | None:
        if not cfg or not cfg.get("weights"):
            return None
        cfg = {k: v for k, v in cfg.items() if k in cls.__dataclass_fields__}
        if "classes" in cfg:
            cfg["classes"] = tuple(cfg["classes"])
        return cls(**cfg)


@dataclass
class Letterbox:
    ratio: float
    pad: tuple[float, float]  # (dx, dy) added before resizing back


def letterbox(img: np.ndarray, size: int, centred: bool) -> tuple[np.ndarray, Letterbox]:
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    out = np.full((size, size, 3), 114, np.uint8)
    dx, dy = ((size - nw) // 2, (size - nh) // 2) if centred else (0, 0)
    out[dy : dy + nh, dx : dx + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, Letterbox(r, (float(dx), float(dy)))


def yolox_grid_decode(raw: np.ndarray, size: int, strides=(8, 16, 32)) -> np.ndarray:
    """Raw YOLOX head output (N, 5 + C) -> boxes in input px (cx, cy, w, h), as in YOLOX's
    ``demo_postprocess``."""
    grids, expanded = [], []
    for s in strides:
        n = size // s
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        expanded.append(np.full((n * n, 1), s))
    grid = np.concatenate(grids, 0).astype(np.float32)
    stride = np.concatenate(expanded, 0).astype(np.float32)
    if len(grid) != len(raw):
        raise DetectorUnavailable(
            f"YOLOX output has {len(raw)} rows, the grid for input {size} has {len(grid)}: wrong "
            "input_size, or set decoded: true for an export that decodes itself"
        )
    out = raw.astype(np.float32).copy()
    out[:, :2] = (out[:, :2] + grid) * stride
    out[:, 2:4] = np.exp(out[:, 2:4]) * stride
    return out


def decode(
    out: np.ndarray, fmt: str, lb: Letterbox, size: int, decoded: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Network output -> (boxes x, y, w, h in the original image px, scores, class ids)."""
    out = np.asarray(out)
    if fmt == "yolox":
        rows = out.reshape(-1, out.shape[-1])
        if not decoded:
            rows = yolox_grid_decode(rows, size)
        cls = rows[:, 5:]
        ids = cls.argmax(1)
        scores = rows[:, 4] * cls[np.arange(len(rows)), ids]
        xywh = rows[:, :4]
    elif fmt == "yolov8":
        rows = out.reshape(out.shape[-2], out.shape[-1]).T  # (N, 4 + C)
        cls = rows[:, 4:]
        ids = cls.argmax(1)
        scores = cls[np.arange(len(rows)), ids]
        xywh = rows[:, :4]
    else:
        raise DetectorUnavailable(f"unknown detector format {fmt!r} (yolox or yolov8)")
    cx = (xywh[:, 0] - lb.pad[0]) / lb.ratio
    cy = (xywh[:, 1] - lb.pad[1]) / lb.ratio
    w, h = xywh[:, 2] / lb.ratio, xywh[:, 3] / lb.ratio
    boxes = np.stack([cx - w / 2, cy - h / 2, w, h], 1)
    return boxes, scores.astype(np.float32), ids.astype(int)


def nms(dets: list[Detection], iou: float, by_label: bool = False) -> list[Detection]:
    """Non-maximum suppression over all boxes, or within each class (``by_label``)."""
    if not dets:
        return []
    if by_label:
        out = [
            d
            for lab in {d.label for d in dets}
            for d in nms([e for e in dets if e.label == lab], iou)
        ]
        return sorted(out, key=lambda d: -d.score)
    boxes = [[float(v) for v in d.box] for d in dets]
    keep = cv2.dnn.NMSBoxes(boxes, [float(d.score) for d in dets], 0.0, iou)
    keep = np.asarray(keep).reshape(-1)
    return sorted((dets[i] for i in keep), key=lambda d: -d.score)


class OnnxDetector:
    """A local ONNX detection model run with OpenCV DNN (CPU)."""

    def __init__(self, spec: DetectorSpec):
        self.spec = spec
        path = Path(spec.weights)
        if not path.is_file():
            raise DetectorUnavailable(
                f"detector weights not found: {path}. The project ships no model; see "
                "docs/detection_and_multi_tracking.md (section 5) for licensed options. Without "
                "a model, draw the target with scripts/pick_box.py."
            )
        try:
            self.net = cv2.dnn.readNetFromONNX(str(path))
        except cv2.error as e:  # unsupported operators, corrupt file
            raise DetectorUnavailable(f"OpenCV could not load {path}: {e}") from e
        if spec.names_file:
            names = [
                ln.strip() for ln in Path(spec.names_file).read_text().splitlines() if ln.strip()
            ]
        else:
            names = list(COCO80)
        self.names = names
        self.keep = {i for i, n in enumerate(names) if n in spec.classes}
        if not self.keep:
            raise DetectorUnavailable(
                f"none of the classes {spec.classes} is in the model's class list "
                f"({len(names)} names)"
            )
        self.name = spec.name or path.name
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    def _blob(self, img: np.ndarray) -> tuple[np.ndarray, Letterbox]:
        s = self.spec
        if s.format == "yolox":
            lb_img, lb = letterbox(img, s.input_size, centred=False)
            blob = lb_img.transpose(2, 0, 1)[None].astype(np.float32)
        else:
            lb_img, lb = letterbox(img, s.input_size, centred=True)
            blob = cv2.dnn.blobFromImage(lb_img, 1 / 255.0, swapRB=True)
        return blob, lb

    def _check(self, out: np.ndarray) -> None:
        """Refuse an output layout the decoders do not read, instead of decoding it wrongly."""
        s, n = self.spec, len(self.names)
        want = (5 if s.format == "yolox" else 4) + n
        got = out.shape[-1] if s.format == "yolox" else (out.shape[1] if out.ndim == 3 else None)
        if out.ndim != 3 or out.shape[0] != 1 or got != want:
            layout = f"(1, N, {want})" if s.format == "yolox" else f"(1, {want}, N)"
            raise DetectorUnavailable(
                f"{self.name}: output shape {tuple(out.shape)} does not fit format {s.format!r} "
                f"with {n} class names (expected {layout}). Exports with NMS built in and "
                "end-to-end (DETR-style) outputs are not supported; check names_file as well"
            )

    def detect(self, img: np.ndarray) -> list[Detection]:
        """Boxes of the kept classes in ``img`` px, score >= threshold, after NMS."""
        s = self.spec
        blob, lb = self._blob(img)
        self.net.setInput(blob)
        try:
            out = np.asarray(self.net.forward())
        except cv2.error as e:  # e.g. a fixed input size other than input_size
            raise DetectorUnavailable(
                f"{self.name} failed on a {s.input_size} px input: {e}"
            ) from e
        self._check(out)
        boxes, scores, ids = decode(out, s.format, lb, s.input_size, s.decoded)
        out_d = [
            Detection(tuple(float(v) for v in b), float(sc), self.names[i], f"detector:{self.name}")
            for b, sc, i in zip(boxes, scores, ids, strict=True)
            if sc >= s.score_threshold and i in self.keep and b[2] > 1 and b[3] > 1
        ]
        return nms(out_d, s.nms_iou, s.class_aware_nms)


def load_detector(spec: DetectorSpec | None) -> OnnxDetector:
    if spec is None:
        raise DetectorUnavailable("no detector configured (no weights path given)")
    if spec.format not in ("yolox", "yolov8"):
        raise DetectorUnavailable(f"unknown detector format {spec.format!r} (yolox or yolov8)")
    from aerialrace.runinfo import note_input

    note_input(spec.weights)
    return OnnxDetector(spec)


def tiles(width: int, height: int, tile: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Overlapping tiles (x, y, w, h) covering the frame; edge tiles are shifted inwards so every
    tile is full size (or the whole side, if the frame is smaller)."""
    tw, th = min(tile, width), min(tile, height)
    step = max(1, int(tile * (1 - overlap)))

    def starts(n, t):
        if n <= t:
            return [0]
        s = list(range(0, n - t, step))
        return s + [n - t]

    return [(x, y, tw, th) for y in starts(height, th) for x in starts(width, tw)]


TILE_MERGE_STEPS = ("border", "size", "contained")  # applied in this order around the NMS


def merge_steps(name: str) -> tuple[str, ...]:
    """``"nms"`` -> (); ``"border+contained"`` -> ("border", "contained"); unknown -> ValueError."""
    name = (name or "nms").strip()
    if name == "nms":
        return ()
    steps = {s.strip() for s in name.split("+")}
    bad = steps - set(TILE_MERGE_STEPS)
    if bad:
        raise ValueError(
            f"unknown tile_merge {name!r}: use nms, or a '+'-joined set of {TILE_MERGE_STEPS}"
        )
    return tuple(s for s in TILE_MERGE_STEPS if s in steps)


@dataclass
class TileBox:
    """One box of one pass, in full-frame px, before the merge and the clipping."""

    det: Detection
    tile: tuple[int, int, int, int] | None  # the tile (x, y, w, h) it came from; None = whole frame


@dataclass
class TiledResult:
    detections: list[Detection]
    tiles: int
    full_frame: bool
    raw: int = 0  # boxes before the merge
    notes: list[str] = field(default_factory=list)
    found: list[TileBox] = field(default_factory=list)  # the boxes before the merge


def touches_inner_edge(
    box: Box, tile: tuple[int, int, int, int], frame: tuple[int, int], margin: float
) -> bool:
    """True if ``box`` reaches to within ``margin`` px of (or past) an edge of ``tile`` that is
    not an edge of the frame: the tile may have cut the object there."""
    x, y, w, h = box
    tx, ty, tw, th = tile
    fw, fh = frame
    return (
        (tx > 0 and x <= tx + margin)
        or (tx + tw < fw and x + w >= tx + tw - margin)
        or (ty > 0 and y <= ty + margin)
        or (ty + th < fh and y + h >= ty + th - margin)
    )


def _inside(a: Box, b: Box) -> float:
    """Share of ``a``'s area that lies inside ``b``."""
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    area = a[2] * a[3]
    return ix * iy / area if area > 0 else 0.0


def suppress_contained(dets: list[Detection], frac: float, by_label: bool) -> list[Detection]:
    """Greedy by score: drop a box when >= ``frac`` of its area lies inside a box already kept
    (of the same class, with ``by_label``), as scripts/eval_detections.py --suppress-contained."""
    kept: list[Detection] = []
    for d in sorted(dets, key=lambda d: -d.score):
        if not any(
            _inside(d.box, k.box) >= frac for k in kept if not by_label or k.label == d.label
        ):
            kept.append(d)
    return kept


def merge_tile_boxes(
    found: list[TileBox], spec: DetectorSpec, frame: tuple[int, int]
) -> list[Detection]:
    """Merge the boxes of all tiles and the whole frame (``frame`` = (width, height)).

    ``spec.tile_merge`` = "nms": IoU-based NMS, then clipping to the frame. A tile that cuts a
    large car gives a partial box whose IoU with the whole-car box is small, so NMS keeps both.
    The extra steps (any "+"-joined set, applied in this order; the default is "contained"):

      border     before the NMS, drop tile boxes that touch an inner tile edge
                 (``touches_inner_edge``): an object up to the overlap in size lies wholly inside
                 some tile, a larger one is left to the whole frame
      size       before the NMS, drop tile boxes whose longer side is >= ``large_frac * tile``
                 (by default the overlap): such a car need not fit inside any tile, so its tile
                 boxes may be partial, and the whole frame is left to find it. Small cars are
                 never dropped. (Letting large whole-frame boxes absorb the tile boxes inside
                 them instead failed: on 4K frames the whole frame yields low-score "car" boxes
                 the size of the frame, which swallowed small cars.)
      contained  after the NMS and clipping, drop a box lying >= ``contained_frac`` inside a
                 higher-scoring kept box (``suppress_contained``)

    "border" and "size" drop a large car that only cut tiles see if the whole frame misses it;
    "contained" keeps a partial box that scores higher than the whole-car box.
    """
    steps = merge_steps(spec.tile_merge)
    if "border" in steps:
        m = spec.border_margin
        found = [
            b
            for b in found
            if b.tile is None or not touches_inner_edge(b.det.box, b.tile, frame, m)
        ]
    if "size" in steps and spec.tile:
        big = spec.large_frac * spec.tile
        found = [b for b in found if b.tile is None or max(b.det.box[2], b.det.box[3]) < big]
    merged = nms([b.det for b in found], spec.nms_iou, spec.class_aware_nms)
    w, h = frame
    clipped = []
    for d in merged:
        x, y, bw, bh = d.box
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(float(w), x + bw), min(float(h), y + bh)
        if x1 - x0 > 1 and y1 - y0 > 1:
            clipped.append(Detection((x0, y0, x1 - x0, y1 - y0), d.score, d.label, d.source))
    if "contained" in steps:
        clipped = suppress_contained(clipped, spec.contained_frac, spec.class_aware_nms)
    return clipped


def tiled_detect(detector, img: np.ndarray, spec: DetectorSpec) -> TiledResult:
    """``detector.detect`` on overlapping tiles (and the whole frame), merged by
    ``merge_tile_boxes`` (NMS + contained by default)."""
    h, w = img.shape[:2]
    found: list[TileBox] = []
    grid = tiles(w, h, spec.tile, spec.tile_overlap) if spec.tile else []
    for x, y, tw, th in grid:
        for d in detector.detect(img[y : y + th, x : x + tw]):
            bx, by, bw, bh = d.box
            det = Detection((bx + x, by + y, bw, bh), d.score, d.label, d.source)
            found.append(TileBox(det, (x, y, tw, th)))
    if spec.full_frame or not grid:
        found += [TileBox(d, None) for d in detector.detect(img)]
    merged = merge_tile_boxes(found, spec, (w, h))
    return TiledResult(
        merged, len(grid), bool(spec.full_frame or not grid), len(found), found=found
    )


def iou(a: Box, b: Box) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def size(b: Box) -> float:
    return math.sqrt(max(b[2], 0.0) * max(b[3], 0.0))
