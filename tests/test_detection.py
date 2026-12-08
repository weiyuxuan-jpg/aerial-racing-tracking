"""Detector decoding and tiling (aerialrace.detection) and multi-car association
(aerialrace.tracking.multi), on synthetic inputs only: no real detection model is available."""

import importlib.util
import sys

import cv2
import numpy as np
import pandas as pd
import pytest

from aerialrace import detection as D
from aerialrace.config import PROJECT_ROOT
from aerialrace.tracking.multi import Box2, MultiTracker, MultiTrackParams, similarity


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- decoding


def test_yolox_decoded_layout_maps_back_through_the_letterbox():
    lb = D.Letterbox(ratio=0.5, pad=(0.0, 0.0))  # a 1280-wide image shrunk into a 640 input
    rows = np.zeros((3, 5 + 80), np.float32)
    rows[0, :5] = [100, 60, 20, 10, 0.9]
    rows[0, 5 + 2] = 0.8  # car
    rows[1, :5] = [300, 300, 40, 40, 0.9]
    rows[1, 5 + 0] = 0.9  # person
    boxes, scores, ids = D.decode(rows[None], "yolox", lb, 640, decoded=True)
    assert ids[0] == 2 and scores[0] == pytest.approx(0.72)
    assert boxes[0] == pytest.approx([180, 110, 40, 20])  # (cx - w/2) / r ...


def test_yolox_raw_grid_is_decoded_with_strides():
    size = 64  # grid 8x8 + 4x4 + 2x2 = 84 rows
    raw = np.zeros((84, 5 + 80), np.float32)
    raw[9, :5] = [0.5, 0.5, 0.0, 0.0, 1.0]  # stride 8, cell (1, 1): centre (12, 12), size 8
    raw[9, 5 + 2] = 1.0
    out = D.yolox_grid_decode(raw, size)
    assert out[9, :4] == pytest.approx([12, 12, 8, 8])
    with pytest.raises(D.DetectorUnavailable, match="wrong input_size"):
        D.yolox_grid_decode(raw[:50], size)


def test_yolov8_layout_and_centred_letterbox():
    lb = D.Letterbox(ratio=1.0, pad=(0.0, 140.0))  # 640x360 image centred in a 640 input
    out = np.zeros((1, 4 + 80, 2), np.float32)
    out[0, :4, 0] = [320, 320, 40, 20]
    out[0, 4 + 2, 0] = 0.7
    boxes, scores, ids = D.decode(out, "yolov8", lb, 640, decoded=True)
    assert ids[0] == 2 and scores[0] == pytest.approx(0.7)
    assert boxes[0] == pytest.approx([300, 170, 40, 20])


def test_letterbox_keeps_aspect():
    img = np.zeros((360, 1280, 3), np.uint8)
    out, lb = D.letterbox(img, 640, centred=True)
    assert out.shape == (640, 640, 3) and lb.ratio == pytest.approx(0.5) and lb.pad == (0.0, 230.0)


# ---------------------------------------------------------------- loading and tiling


def test_missing_or_bad_weights_fail_clearly(tmp_path):
    with pytest.raises(D.DetectorUnavailable, match="no detector configured"):
        D.load_detector(None)
    with pytest.raises(D.DetectorUnavailable, match="weights not found"):
        D.load_detector(D.DetectorSpec(weights=str(tmp_path / "none.onnx")))
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"not a model")
    with pytest.raises(D.DetectorUnavailable, match="could not load"):
        D.load_detector(D.DetectorSpec(weights=str(bad)))
    with pytest.raises(D.DetectorUnavailable, match="unknown detector format"):
        D.load_detector(D.DetectorSpec(weights=str(bad), format="ssd"))


class _Net:
    def __init__(self, out):
        self.out = out

    def setInput(self, blob):  # noqa: N802 (OpenCV's name)
        self.blob = blob

    def forward(self):
        return self.out


def _detector(out, fmt="yolox"):
    det = object.__new__(D.OnnxDetector)  # skip the file loading: no model exists
    det.spec = D.DetectorSpec(weights="x", format=fmt, decoded=True, input_size=64)
    det.net, det.names, det.keep, det.name = _Net(out), list(D.COCO80), {2}, "fake"
    return det


def test_an_output_layout_that_does_not_fit_is_refused_not_misread():
    img = np.zeros((64, 64, 3), np.uint8)
    rows = np.zeros((1, 3, 85), np.float32)
    rows[0, 0, :5] = [32, 32, 20, 10, 0.9]
    rows[0, 0, 5 + 2] = 0.9
    assert [d.label for d in _detector(rows).detect(img)] == ["car"]
    nms_export = np.zeros((1, 3, 7), np.float32)  # x1, y1, x2, y2, score, class, batch
    with pytest.raises(D.DetectorUnavailable, match="NMS built in"):
        _detector(nms_export).detect(img)
    with pytest.raises(D.DetectorUnavailable, match=r"expected \(1, 84, N\)"):
        _detector(np.zeros((1, 85, 10), np.float32), "yolov8").detect(img)


def test_tiles_cover_the_frame_with_overlap():
    t = D.tiles(3840, 2160, 640, 0.25)
    cover = np.zeros((2160, 3840), bool)
    for x, y, w, h in t:
        assert w == 640 and h == 640 and x + w <= 3840 and y + h <= 2160
        cover[y : y + h, x : x + w] = True
    assert cover.all() and len(t) == 40
    assert D.tiles(500, 300, 640, 0.25) == [(0, 0, 500, 300)]


class FakeDetector:
    """Returns a car wherever a bright 40x20 block lies fully inside the image it is given."""

    def __init__(self, cars):
        self.cars = cars  # full-frame boxes
        self.offset = (0, 0)
        self.calls = 0

    def detect(self, img):
        self.calls += 1
        h, w = img.shape[:2]
        out = []
        ys, xs = np.nonzero(img[..., 0] > 200)
        if len(xs):
            for x0 in np.unique(xs[(xs == 0) | (img[ys, np.maximum(xs - 1, 0), 0] <= 200)]):
                sel = xs >= x0
                y0 = ys[sel].min()
                bw = min(40, w - x0)
                bh = min(20, h - y0)
                out.append(
                    D.Detection(
                        (float(x0), float(y0), float(bw), float(bh)),
                        0.9 if bw == 40 else 0.5,
                        "car",
                        "detector:fake",
                    )
                )
        return out


def test_tiled_detection_finds_small_cars_and_merges_tile_duplicates():
    img = np.zeros((1000, 1600, 3), np.uint8)
    img[500:520, 470:510] = 255  # straddles the tile border at x = 480
    spec = D.DetectorSpec(weights="x", tile=640, tile_overlap=0.25, full_frame=False)
    res = D.tiled_detect(FakeDetector([]), img, spec)
    full = [d for d in res.detections if d.box[2] == 40]
    assert len(full) == 1 and full[0].box[:2] == pytest.approx((470, 500))
    assert res.tiles == len(D.tiles(1600, 1000, 640, 0.25)) and not res.full_frame


# ---------------------------------------------------------------- merging tile boxes
# 1600 x 1000 frame, 640 px tiles, 25 % overlap: tiles start at x 0 / 480 / 960, y 0 / 360, so
# the inner tile edges are x = 480, 640, 960, 1120 and y = 360, 640.


class BlockDetector:
    """A car per bright block in the image it is given, boxed to the part it can see. A block
    cut by the image edge scores ``partial``, a whole one ``whole``; on the whole frame (the
    shape ``full``), blocks shorter than ``min_full`` px are missed, as after downscaling."""

    def __init__(self, full, whole=0.9, partial=0.5, min_full=60):
        self.full, self.whole, self.partial, self.min_full = full, whole, partial, min_full

    def detect(self, img):
        h, w = img.shape[:2]
        n, _, stats, _ = cv2.connectedComponentsWithStats((img[..., 0] > 200).astype(np.uint8))
        out = []
        for x, y, bw, bh, _ in stats[1:n]:
            if img.shape[:2] == self.full and max(bw, bh) < self.min_full:
                continue
            cut = x == 0 or y == 0 or x + bw == w or y + bh == h
            score = self.partial if cut else self.whole
            out.append(D.Detection((float(x), float(y), float(bw), float(bh)), score, "car", "f"))
        return out


def _frame(*cars):
    img = np.zeros((1000, 1600, 3), np.uint8)
    for x, y, w, h in cars:
        img[y : y + h, x : x + w] = 255
    return img


def _merge(img, merge, det=None, **kw):
    spec = D.DetectorSpec(weights="x", tile=640, tile_overlap=0.25, tile_merge=merge, **kw)
    res = D.tiled_detect(det or BlockDetector(img.shape[:2]), img, spec)
    return sorted((tuple(round(v) for v in d.box), round(d.score, 2)) for d in res.detections)


def test_merge_option_is_parsed_and_unknown_ones_are_refused():
    assert D.merge_steps("nms") == () and D.merge_steps("") == ()
    assert D.merge_steps("contained+border") == ("border", "contained")  # fixed order
    with pytest.raises(ValueError, match="unknown tile_merge"):
        D.DetectorSpec(weights="x", tile_merge="wbf")
    spec = D.DetectorSpec.from_config({"weights": "x", "tile_merge": "size", "large_frac": 0.3})
    assert spec.tile_merge == "size" and spec.large_frac == 0.3
    assert D.DetectorSpec(weights="x").tile_merge == "contained"  # default since 2026-10-17


def test_inner_tile_edges_are_told_from_frame_edges():
    frame = (1600, 1000)
    assert D.touches_inner_edge((600, 100, 40, 20), (0, 0, 640, 640), frame, 4)  # x = 640
    assert D.touches_inner_edge((610, 100, 28, 20), (0, 0, 640, 640), frame, 4)  # 2 px short
    assert not D.touches_inner_edge((0, 0, 40, 20), (0, 0, 640, 640), frame, 4)  # frame corner
    assert not D.touches_inner_edge((1560, 980, 40, 20), (960, 360, 640, 640), frame, 4)
    assert D.touches_inner_edge((962, 500, 40, 20), (960, 360, 640, 640), frame, 4)  # x = 960


def test_a_large_car_cut_by_a_tile_leaves_a_partial_box_that_plain_nms_keeps():
    img = _frame((560, 400, 300, 200))  # whole inside tile x 480; tile x 0 sees x 560-640 only
    whole = ((560, 400, 300, 200), 0.9)
    assert _merge(img, "nms") == [((560, 400, 80, 200), 0.5), whole]  # IoU 0.27: both kept
    for merge in ("contained", "border", "size", "border+contained", "size+contained"):
        assert _merge(img, merge) == [whole], merge
    default = D.DetectorSpec(weights="x", tile=640, tile_overlap=0.25)  # contained by default
    res = D.tiled_detect(BlockDetector(img.shape[:2]), img, default)
    assert [(tuple(round(v) for v in d.box), round(d.score, 2)) for d in res.detections] == [whole]


def test_a_higher_scoring_partial_box_defeats_containment_but_not_border_or_size():
    img = _frame((560, 400, 300, 200))
    det = BlockDetector(img.shape[:2], whole=0.6, partial=0.95)
    assert len(_merge(img, "contained", det)) == 2  # the partial box is kept first
    assert _merge(img, "border", det) == [((560, 400, 300, 200), 0.6)]
    assert _merge(img, "size", det) == [((560, 400, 300, 200), 0.6)]  # the whole-frame box


def test_border_and_size_leave_large_cars_to_the_whole_frame():
    img = _frame((400, 100, 700, 300))  # wider than any tile: every tile box is cut
    det = BlockDetector(img.shape[:2], min_full=10_000)  # and the whole frame misses it
    assert _merge(img, "border", det) == []  # the risk of both: the car is lost,
    assert _merge(img, "size", det) == [((960, 360, 140, 40), 0.5)]  # or only a corner is left
    assert len(_merge(img, "contained", det)) > 0 and len(_merge(img, "nms", det)) > 0
    whole = ((400, 100, 700, 300), 0.9)
    assert _merge(img, "border") == [whole] == _merge(img, "size+contained")
    assert _merge(img, "size") == [whole, ((960, 360, 140, 40), 0.5)]  # a corner < 160 px


def test_small_cars_on_and_near_tile_edges_are_kept_by_every_merge():
    cars = [
        (630, 200, 30, 16),  # straddles x = 640: tile x 0 sees a 10 px sliver
        (610, 500, 30, 16),  # ends exactly on x = 640, wholly inside tile x 480
        (470, 352, 30, 16),  # straddles x = 480 and y = 360
        (1000, 630, 30, 16),  # straddles y = 640
        (1570, 984, 30, 16),  # frame corner: not an inner edge
        (200, 800, 30, 16),  # interior
    ]
    img = _frame(*cars)  # the whole frame misses all of them (< 60 px)
    want = sorted((c, 0.5 if c[0] == 1570 else 0.9) for c in cars)  # the corner car is cut
    for merge in ("border", "contained", "border+contained"):
        assert _merge(img, merge) == want, merge
    for merge in ("nms", "size"):  # slivers of small cars stay, the whole boxes too
        got = _merge(img, merge)
        assert set(want) <= set(got), merge


def test_containment_in_the_detector_matches_the_scoring_variant():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 300, (40, 2))
    wh = rng.uniform(5, 120, (40, 2))
    sc = rng.uniform(0.05, 1, 40)
    dets = [D.Detection((*p, *s), float(c), "car", "f") for p, s, c in zip(xy, wh, sc, strict=True)]
    kept = {d.score for d in D.suppress_contained(dets, 0.8, by_label=True)}
    E = _script("eval_detections")
    pred = pd.DataFrame(
        [(0, *d.box, d.score) for d in dets], columns=["frame", "x", "y", "w", "h", "score"]
    )
    assert kept == set(E.suppress_contained(pred, 0.8).score) and 0 < len(kept) < 40


# ---------------------------------------------------------------- multi-car tracking


def _boxes(*cars, score=0.9):
    return [Box2((x, y, 40, 20), score, "detector:test") for x, y in cars]


def test_similarity_handles_small_fast_boxes():
    a = (0.0, 0.0, 40.0, 20.0)
    assert similarity(a, (30.0, 0.0, 40.0, 20.0), 1.0) > 0.0  # IoU small, distance term > 0
    assert similarity(a, (300.0, 0.0, 40.0, 20.0), 1.0) == 0.0


def test_two_cars_keep_their_ids_under_a_camera_pan():
    tr = MultiTracker(MultiTrackParams(min_hits=2))
    H = np.array([[1.0, 0, -5], [0, 1, 0], [0, 0, 1]])  # the scene moves 5 px left per frame
    ids = set()
    for k in range(20):
        rows = tr.step(k, _boxes((100 + 3 * k, 100), (400 - 3 * k, 300)), H if k else None)
        ids |= {r["track_id"] for r in rows}
        if k > 2:
            assert len(rows) == 2 and not any(r["identity_uncertain"] for r in rows)
    assert ids == {1, 2}


def test_crossing_cars_are_marked_uncertain_not_swapped_silently():
    tr = MultiTracker(MultiTrackParams(min_hits=2))
    flagged = set()
    for k in range(30):
        a, b = (100 + 10 * k, 200), (390 - 10 * k, 200)  # same lane, they meet at k ~ 14
        for r in tr.step(k, _boxes(a, b)):
            if r["identity_uncertain"]:
                flagged.add(k)
    assert any(12 <= k <= 17 for k in flagged)
    assert any(e["reason"] in ("overlap", "ambiguous") for e in tr.events)


def test_resume_after_a_gap_is_uncertain_and_a_cut_ends_every_track():
    tr = MultiTracker(MultiTrackParams(min_hits=2, resume_frames=3, appearance_max_dist=None))
    for k in range(5):
        tr.step(k, _boxes((100 + 4 * k, 100)))
    for k in range(5, 12):  # hidden for 7 frames
        tr.step(k, [])
    rows = tr.step(12, _boxes((100 + 4 * 12, 100)))
    assert rows[0]["track_id"] == 1 and "resumed" in rows[0]["reasons"]
    rows = tr.step(13, _boxes((100 + 4 * 13, 100)), cut=True)
    assert rows == [] and tr.ended[-1].end_reason == "cut"
    for k in range(14, 17):
        rows = tr.step(k, _boxes((100 + 4 * k, 100)))
    assert rows and rows[0]["track_id"] == 2  # a new identity after the cut


def test_low_score_boxes_keep_a_confirmed_track():
    tr = MultiTracker(MultiTrackParams(min_hits=2))
    for k in range(4):
        tr.step(k, _boxes((100 + 4 * k, 100)))
    rows = tr.step(4, _boxes((116, 100), score=0.3))  # blurred: low score
    assert rows and rows[0]["matched"] and rows[0]["track_id"] == 1


def test_resume_with_different_colours_starts_a_new_track():
    p = MultiTrackParams(min_hits=2, resume_frames=2, appearance_max_dist=0.3)
    tr = MultiTracker(p)
    red = np.zeros((300, 600, 3), np.uint8)
    for k in range(4):
        img = red.copy()
        img[100:120, 100 + 4 * k : 140 + 4 * k] = (0, 0, 255)
        tr.step(k, _boxes((100 + 4 * k, 100)), frame=img)
    for k in range(4, 8):
        tr.step(k, [], frame=red)
    img = red.copy()
    img[100:120, 132:172] = (255, 0, 0)  # a blue car where the red one should be
    tr.step(8, _boxes((132, 100)), frame=img)
    assert any(e["reason"] == "resume_refused" for e in tr.events)
    assert max(t.id for t in tr.tracks) == 2
