"""The shot registry: strata, venue groups and split rules (configs/splits.yaml)."""

import os

import pytest
import yaml

from aerialrace import shots as S
from aerialrace.config import load_config
from aerialrace.shots import ShotRegistryError, load_shots

STRATA = {
    "full_size": {"parameters_from": "full_size"},
    "kart": {"parameters_from": "full_size"},
}


def _write(tmp_path, shots, strata=STRATA):
    p = tmp_path / "splits.yaml"
    p.write_text(yaml.safe_dump({"strata": strata, "shots": shots}), encoding="utf-8")
    return p


def _core(stratum="full_size", group="g1", role=None, duration=25.0, ratio=0.9):
    return {"video": "v.mp4", "stratum": stratum, "venue_group": group, "core": True,
            "duration_s": duration, "feasibility": {"inlier_ratio_median": ratio},
            "role": role}  # fmt: skip


def test_project_registry_loads_and_reports_per_stratum():
    reg = load_shots()  # configs/splits.yaml as committed in the project
    per = {k: sorted(s.name for s in v) for k, v in reg.by_stratum().items()}
    assert per == {"full_size": ["bend_race", "hua2", "hua3", "shot01", "track_parking"],
                   "kart": ["karting"]}  # fmt: skip
    assert reg.shots["karting"].role == "test" and reg.parameters_from("kart") == "full_size"
    # the split decided on 2026-10-19 (task 0-7): every core shot has a role
    assert sorted(s.name for s in reg.core(role="dev")) == ["bend_race", "hua3", "shot01"]
    assert sorted(s.name for s in reg.core(role="test")) == ["hua2", "karting", "track_parking"]
    assert not [s.name for s in reg.core() if s.role is None]
    assert all(s.duration_s >= 20 for s in reg.core())
    ims = {s.name for s in reg.shots.values() if s.venue_group == "ims"}
    assert ims == {"shot01", "hua3", "bend_race", "hua2"}  # hua2 found to be IMS on 2026-12-07
    # hua2 keeps its test role as a same-venue held-out shot; the other test shots are unseen venues
    flagged = {s.name for s in reg.core(role="test") if S.split_info(s)["same_venue_as_dev"]}
    assert flagged == {"hua2"}


def test_core_needs_20_s_and_registration(tmp_path):
    with pytest.raises(ShotRegistryError, match="needs >= 20 s"):
        load_shots(_write(tmp_path, {"short": _core(duration=13.6)}))
    with pytest.raises(ShotRegistryError, match="inlier ratio"):
        load_shots(_write(tmp_path, {"bad": _core(ratio=0.466)}))
    sup = {"video": "v.mp4", "stratum": "full_size", "venue_group": "g", "core": False}
    with pytest.raises(ShotRegistryError, match="needs 'why'"):
        load_shots(_write(tmp_path, {"s": sup}))
    assert load_shots(_write(tmp_path, {"s": sup | {"why": "13 s"}})).core() == []


def test_split_rules(tmp_path):
    with pytest.raises(ShotRegistryError, match="share a venue"):
        load_shots(_write(tmp_path, {"a": _core(role="dev"), "b": _core(role="test")}))
    with pytest.raises(ShotRegistryError, match="cannot be dev"):
        load_shots(_write(tmp_path, {"k": _core("kart", "gk", role="dev")}))
    with pytest.raises(ShotRegistryError, match="unknown stratum"):
        load_shots(_write(tmp_path, {"x": _core("truck")}))
    reg = load_shots(_write(tmp_path, {"a": _core(role="dev"), "b": _core(group="g2", role="test"),
                                       "k": _core("kart", "gk", role="test")}))  # fmt: skip
    assert [s.name for s in reg.core(role="test")] == ["b", "k"]
    assert [s.name for s in reg.core("kart")] == ["k"]


def test_same_venue_test_shot_needs_the_flag(tmp_path):
    late = _core(role="test") | {"same_venue_as_dev": "venue found after the split was frozen"}
    reg = load_shots(_write(tmp_path, {"a": _core(role="dev"), "b": late}))
    assert S.split_info(reg.shots["b"])["same_venue_as_dev"] is True
    assert S.split_info(reg.shots["a"])["same_venue_as_dev"] is False
    with pytest.raises(ShotRegistryError, match="only for a test shot"):
        load_shots(_write(tmp_path, {"a": _core(role="dev") | {"same_venue_as_dev": "x"}}))


def _registry(tmp_path):
    videos = {n: tmp_path / f"{n}.mp4" for n in ("d", "t", "k")}
    for v in videos.values():
        v.write_bytes(b"x")
    os.symlink(videos["d"], tmp_path / "link_to_d.mp4")
    shots = {
        "d": _core(role="dev") | {"video": str(videos["d"])},
        "t": _core(group="g2", role="test") | {"video": str(videos["t"])},
        "k": _core("kart", "gk", role="test") | {"video": str(videos["k"])},
    }
    return load_shots(_write(tmp_path, shots)), videos


def test_find_and_select(tmp_path):
    reg, videos = _registry(tmp_path)
    assert reg.find("t").name == "t" and reg.find(videos["k"]).name == "k"
    assert reg.find(tmp_path / "link_to_d.mp4").name == "d"  # same file through a symlink
    assert reg.find(tmp_path / "other.mp4") is None
    assert [s.name for s in reg.select("dev")] == ["d"]
    assert sorted(s.name for s in reg.select("test")) == ["k", "t"]
    assert [s.name for s in reg.select("test", "full_size")] == ["t"]
    with pytest.raises(ShotRegistryError, match="split must be"):
        reg.select("val")
    assert load_shots().find("data/raw/shot01_aerial.mp4").name == "shot01"  # real_shots video


def test_test_shots_are_never_tuned_and_every_test_run_is_logged(tmp_path, capsys):
    reg, _ = _registry(tmp_path)
    log = tmp_path / "test_runs.csv"
    assert S.use_shot(reg, "d", "tune", "script", {"a": 1}, log_path=log).name == "d"
    with pytest.raises(ShotRegistryError, match="never chosen on it"):
        S.use_shot(reg, "t", "tune", "script", {"a": 1}, log_path=log)
    with pytest.raises(ShotRegistryError, match="--test-shot"):
        S.use_shot(reg, "t", "evaluate", "script", {"a": 1}, log_path=log)
    assert not log.exists()  # refused uses and dev shots leave no row
    S.use_shot(reg, "t", "evaluate", "script", {"a": 1}, allow_test=True, log_path=log)
    S.use_shot(reg, "t", "evaluate", "script", {"a": 2}, allow_test=True, log_path=log)
    assert "with other parameters before" in capsys.readouterr().out
    S.use_shot(reg, "k", "screen", "check", None, log_path=log)  # screening: no flag needed
    rows = S.read_log(log)
    assert [(r["shot"], r["purpose"]) for r in rows] == [
        ("t", "evaluate"),
        ("t", "evaluate"),
        ("k", "screen"),
    ]
    assert rows[0]["config_sha256"] != rows[1]["config_sha256"] and rows[2]["stratum"] == "kart"
    assert S.use_shot(reg, tmp_path / "new.mp4", "evaluate", "s", log_path=log) is None
    assert "no split role" in capsys.readouterr().out
    with pytest.raises(ShotRegistryError, match="purpose"):
        S.use_shot(reg, "d", "train", "s", log_path=log)


def test_config_digest_is_stable_and_sensitive():
    a = S.config_digest({"x": 1, "y": {"z": [1, 2]}})
    assert a == S.config_digest({"y": {"z": [1, 2]}, "x": 1}) and len(a) == 16
    assert a != S.config_digest({"x": 1, "y": {"z": [1, 3]}}) and S.config_digest(None) == ""


# ---------------------------------------------------------------- segments, overlay masks (A-2)


def test_project_registry_has_segments_and_overlay_masks_for_every_shot():
    reg = load_shots()
    raw = yaml.safe_load(S.resolve(S.DEFAULT).read_text(encoding="utf-8"))["shots"]
    for name, shot in reg.shots.items():
        assert "segments" in raw[name] and "overlay_mask" in raw[name], (
            name
        )  # explicit, not default
        assert shot.segments is not None and len(shot.segments) == 1, (
            name
        )  # task 0-2: one shot each
    masked = {n for n, s in reg.shots.items() if s.overlay is not None}
    assert masked == {"overtaking", "single_lap", "f1_start_crash", "solberg_crash"}
    assert all(reg.shots[n].overlay.status == "confirmed" for n in masked)  # user, 2026-10-20
    assert not any(s.overlay for s in reg.core())  # the core shots carry no overlays (task 0-2)
    assert reg.shots["single_lap"].segments == ((0, 2582),)  # 2583-2584 show player UI
    # solberg_crash's registry mask is its real_shots overlay_boxes, so Stage A sees the same mask
    boxes = load_config()["real_shots"]["solberg_crash"]["overlay_boxes"]
    assert [list(b) for b in reg.shots["solberg_crash"].overlay.boxes] == boxes


def test_segments_are_checked(tmp_path):
    ok = load_shots(_write(tmp_path, {"a": _core() | {"segments": [[0, 9], [12, 30]]}}))
    assert ok.shots["a"].segments == ((0, 9), (12, 30))
    for bad, why in (
        ([[5, 2]], "first <= last"),
        ([[0, 9], [9, 20]], "must not overlap"),
        ([[10, 20], [0, 5]], "sorted"),
        ([[0, 1.5]], "whole frames"),
        ([[0, 1, 2]], r"\[first, last\]"),
        ([], "empty"),
    ):
        with pytest.raises(ShotRegistryError, match=why):
            load_shots(_write(tmp_path, {"a": _core() | {"segments": bad}}))


def test_shot_segments_and_index():
    shot = S.Shot("a", "v.mp4", "full_size", "g", True, "dev", segments=((0, 9), (12, 30)))
    assert S.shot_segments(shot, 100) == [(0, 9), (12, 30)]
    assert S.shot_segments(shot, 20) == [(0, 9), (12, 19)]  # a shorter run cuts the last one
    assert S.shot_segments(shot, 11) == [(0, 9)]
    assert S.shot_segments(None, 50) == [(0, 49)]  # not registered: the whole clip
    assert S.shot_segments(S.Shot("b", "v", "full_size", "g", True, None), 7) == [(0, 6)]
    with pytest.raises(ShotRegistryError, match="no segment starts"):
        S.shot_segments(S.Shot("c", "v", "full_size", "g", True, None, segments=((5, 9),)), 5)
    idx = S.segment_index([(0, 2), (5, 6)], 8)
    assert idx.tolist() == [0, 0, 0, -1, -1, 1, 1, -1]
    assert S.segment_index(None, 3).tolist() == [0, 0, 0]


def test_overlay_mask_from_png_boxes_and_polygons(tmp_path):
    import cv2
    import numpy as np

    png = np.full((40, 60), 255, np.uint8)
    png[0:5, 0:10] = 0
    cv2.imwrite(str(tmp_path / "m.png"), png)
    spec = {"png": str(tmp_path / "m.png"), "boxes": [[50, 30, 20, 20]],
            "polygons": [[[20, 20], [30, 20], [30, 30]]], "status": "confirmed"}  # fmt: skip
    reg = load_shots(_write(tmp_path, {"a": _core() | {"overlay_mask": spec}}))
    o = reg.shots["a"].overlay
    m = o.array((60, 40))
    assert m.dtype == np.uint8 and m.shape == (40, 60)
    assert (m[0:5, 0:10] == 0).all() and (m[30:, 50:] == 0).all()  # png and box (clipped)
    assert m[25, 28] == 0 and m[22, 21] == 255 and m[20, 40] == 255  # inside / outside the polygon
    assert S.shot_mask(reg.shots["a"], (60, 40)).sum() == m.sum()
    assert S.OverlayMask.from_spec(o.spec()) == o and len(o.spec()["png_sha256"]) == 64
    info = S.shot_setup(reg.shots["a"], [(0, 9)], (60, 40), True)
    assert info["segments"] == [[0, 9]] and info["overlay_mask"]["status"] == "confirmed"
    assert info["overlay_mask"]["applied"] and 0 < info["overlay_mask"]["excluded_fraction"] < 1
    with pytest.raises(ShotRegistryError, match="needs 80x40"):
        o.array((80, 40))
    plain = load_shots(_write(tmp_path, {"a": _core() | {"overlay_mask": str(tmp_path / "m.png")}}))
    assert plain.shots["a"].overlay.status == "draft"  # a plain path is a draft
    assert S.shot_mask(None, (60, 40)) is None
    assert S.shot_setup(None, [(0, 4)], (60, 40), False)["overlay_mask"] is None


def test_overlay_mask_is_checked(tmp_path):
    for bad, why in (
        ({"boxes": [[0, 0, 5, 5]], "status": "ok"}, "draft or confirmed"),
        ({"boxes": [[0, 0, 0, 5]]}, "w, h > 0"),
        ({"polygons": [[[0, 0], [1, 1]]]}, "at least 3 points"),
        ({"status": "draft"}, "needs png, boxes or polygons"),
        ({"png": "data/reference/missing.png"}, "does not exist"),
        ({"boxes": [[0, 0, 5, 5]], "colour": 1}, "unknown keys"),
    ):
        with pytest.raises(ShotRegistryError, match=why):
            load_shots(_write(tmp_path, {"a": _core() | {"overlay_mask": bad}}))
