"""Region-segmenter recipes (class weights, views) and leave-one-video-out folds."""

import importlib.util
import random
import sys
from types import SimpleNamespace

import numpy as np
import yaml

from aerialrace import region_recipes as RR
from aerialrace import regions as R
from aerialrace.config import PROJECT_ROOT
from aerialrace.region_store import load_split

VIDEOS = ["overtaking", "single_lap", "truck", "hua2", "hua3", "shot01"]
COMPLETE = {"single_lap", "truck", "hua2"}
IMS = [{"shot01", "hua3"}]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_class_weights_favour_rare_classes_and_skip_ignored_pixels():
    m = np.full((10, 100), R.UNLABELLED, np.uint8)
    m[:, :60] = 0  # track: common
    m[:, 60:90] = 1  # runoff
    m[:, 90:95] = 2  # pit: rare
    m[:, 95:] = R.UNCERTAIN  # ignored
    w = dict(zip(R.TRAIN_CLASSES, RR.class_weights([m]), strict=True))
    assert w[2] > w[1] > w[0]
    assert w[3] == w[4] == 1.0  # absent from training: never in the loss
    assert RR.class_weights([m], clip=(0.5, 2.0))[2] == 2.0
    assert RR.class_weights([np.full((4, 4), R.UNLABELLED, np.uint8)]) == [1.0] * 5


def test_strong_view_keeps_labels_and_ignores_pixels_from_outside_the_frame():
    img = np.zeros((300, 400, 3), np.uint8)
    mask = np.zeros((300, 400), np.uint8)
    img[:, 200:], mask[:, 200:] = 200, 4
    for seed in range(20):
        a, b = RR.strong_view(img, mask, random.Random(seed), crop=128)
        a2, b2 = RR.strong_view(img, mask, random.Random(seed), crop=128)
        assert a.shape == (128, 128, 3) and b.shape == (128, 128)
        assert set(np.unique(b)) <= {0, 4, R.UNLABELLED}
        assert (a == a2).all() and (b == b2).all()  # seeded
    # a frame smaller than the crop is padded with ignored pixels, never with a class
    _, b = RR.strong_view(img[:40, :40], mask[:40, :40], random.Random(0), crop=128, scale=(1, 1))
    assert (b == R.UNLABELLED).sum() > 0 and set(np.unique(b)) <= {0, R.UNLABELLED}


def test_whole_frame_view_matches_the_inference_size_and_base_jitter_is_unchanged():
    img = np.full((200, 300, 3), 100, np.uint8)
    mask = np.zeros((200, 300), np.uint8)
    mask[:, 150:] = 3
    a, b = RR.whole_frame_view(img, mask, random.Random(1), (128, 72))
    assert a.shape == (72, 128, 3) and set(np.unique(b)) == {0, 3}
    # strong=False is the first model's jitter: same draws, same result
    r1, r2 = random.Random(5), random.Random(5)
    out = RR.colour_jitter(img, r1)
    if r2.random() < 0.8:
        x, y = r2.uniform(0.8, 1.2), r2.uniform(-20, 20)
        ref = np.clip(img.astype(np.float32) * x + y, 0, 255).astype(np.uint8)
    else:
        ref = img
    assert (out == ref).all()


def test_lovo_folds_never_train_or_validate_on_held_out_videos():
    folds = RR.lovo_folds(VIDEOS, COMPLETE, IMS)
    assert [f["name"] for f in folds] == [*VIDEOS, "hua3+shot01"]
    for f in folds:
        test = set(f["test"])
        assert not test & set(f["refit_train"]) and f["inner_val"] not in test
        assert sorted(f["refit_train"]) == sorted([*f["inner_train"], f["inner_val"]])
        assert set(f["refit_train"]) | test == set(VIDEOS)
        assert f["inner_val"] in COMPLETE
        if test & {"hua3", "shot01"}:
            assert f["inner_val"] not in {"hua3", "shot01"}  # not the held-out venue
    by = {f["name"]: f for f in folds}
    assert by["hua3+shot01"]["refit_train"] == ["overtaking", "single_lap", "truck", "hua2"]
    assert by["overtaking"]["inner_val"] == "single_lap" and by["truck"]["inner_val"] == "hua2"


def test_lovo_plan_writes_video_level_split_files(tmp_path, monkeypatch):
    lovo = _script("lovo_region_seg")
    every = {R.NAMES[c] for c in R.TRAIN_CLASSES}
    monkeypatch.setattr(lovo, "classes_present",
                        lambda root, v: every if v in COMPLETE else {"track"})  # fmt: skip
    lovo.plan(SimpleNamespace(run_dir=str(tmp_path), root="unused"))
    for f in RR.lovo_folds(VIDEOS, COMPLETE, IMS):
        d = tmp_path / "folds" / f["name"]
        inner, refit = load_split(d / "split_inner.yaml"), load_split(d / "split_refit.yaml")
        assert inner["val"] == [f["inner_val"]] and refit["val"] == []
        assert inner["test"] == refit["test"] == f["test"]
        assert not set(f["test"]) & (set(inner["train"]) | set(refit["train"]))
        assert (
            "not the confirmed split"
            in yaml.safe_load((d / "split_inner.yaml").read_text())["status"]
        )
