"""The shot registry (configs/splits.yaml): stratum, venue group and role of every real shot.

RQ1-RQ2 results are reported per stratum and never pooled across strata; shots that share (or
may share) a venue stay on one side of a dev / test split. ``load_shots`` refuses a registry that
breaks these rules (task 0-7, docs/annotation_protocol.md sections 10 and 15):

- a core shot (usable for RQ1-RQ2) is at least ``MIN_DURATION_S`` long and its registration met
  the feasibility criterion (median inlier ratio >= ``MIN_INLIER_RATIO``);
- a supplementary shot says why it is not core;
- one venue group never has both dev and test shots. The one exception is a test shot whose
  venue was found to be a dev venue only after the split was frozen: it says so in
  ``same_venue_as_dev`` (the evidence), keeps its role, and result files record the flag, so it
  is reported as a same-venue held-out shot and never as an unseen-venue test;
- a stratum whose parameters come from another stratum has no dev shots of its own.

Every script that works on real shots goes through ``use_shot`` with its purpose:

- ``tune``: thresholds or parameters are chosen on this shot. A test shot is refused.
- ``evaluate``: results that may be reported. A test shot needs ``allow_test`` (the scripts'
  ``--test-shot``: the parameters are frozen), and every such run goes into ``TEST_LOG``
  (data/test_runs.csv, in git) with a digest of the config and the code version, so the report
  can say how often each test shot was looked at; a repeat with other parameters is flagged.
- ``screen``: data checks such as the feasibility check (registration quality decides whether a
  shot is core at all). Allowed on test shots, and logged there.

Annotation (landmarks, tyres) is not gated: dev and test shots both need ground truth. Shots not
in the registry (synthetic data, new clips) pass with a note: they carry no split role.

Each entry also says which frames form single continuous shots and what to keep out of the
registration (task A-2):

- ``segments``: [[first, last], ...] (frames, inclusive), sorted and disjoint; null or missing =
  the whole clip. Nothing is chained, filtered or matched across two segments, and frames outside
  every segment (a cut, a player screen at the end) are not used (``shot_segments``).
- ``overlay_mask``: static screen graphics (broadcast logos, player controls, watermarks) that
  would vote for "no camera motion": ``png`` (same size as the video, 0 = overlay), ``boxes``
  [[x, y, w, h], ...] and / or ``polygons`` [[[x, y], ...], ...] in full-resolution px, and
  ``status``: ``draft`` (drawn or drafted by a script or by Claude, not yet confirmed by the user)
  or ``confirmed``. A plain string is a PNG path with status draft. null = no overlays.
  Scripts apply drafts too and record the status (``shot_setup``).
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from aerialrace.config import PROJECT_ROOT, resolve

DEFAULT = "configs/splits.yaml"
TEST_LOG = "data/test_runs.csv"
LOG_COLUMNS = ["time", "script", "shot", "stratum", "purpose", "config_sha256", "code", "command"]
PURPOSES = ("tune", "evaluate", "screen")
SPLITS = ("all", "dev", "test")
MIN_DURATION_S = 20.0  # proposal 6.2: shots of at least 20 s; not relaxed
MIN_INLIER_RATIO = 0.5  # proposal 6.1 feasibility criterion
ROLES = (None, "dev", "test")
MASK_STATUS = ("draft", "confirmed")

Box = tuple[float, float, float, float]


class ShotRegistryError(ValueError):
    pass


@dataclass(frozen=True)
class OverlayMask:
    """Static screen overlays of one shot (module docstring): a PNG and / or boxes and polygons,
    all of them excluded."""

    png: str | None = None
    boxes: tuple[Box, ...] = ()
    polygons: tuple[tuple[tuple[float, float], ...], ...] = ()
    status: str = "draft"

    def array(self, size: tuple[int, int]) -> np.ndarray:
        """uint8 (h, w) for a ``size`` = (w, h) video: 255 = usable background, 0 = overlay."""
        w, h = size
        m = np.full((h, w), 255, np.uint8)
        if self.png:
            from aerialrace.runinfo import note_input

            note_input(self.png)
            img = cv2.imread(str(resolve(self.png)), cv2.IMREAD_GRAYSCALE)
            if img is None or img.shape != (h, w):
                got = None if img is None else img.shape[::-1]
                raise ShotRegistryError(f"overlay mask {self.png}: needs {w}x{h}, got {got}")
            m[img == 0] = 0
        for x, y, bw, bh in self.boxes:  # clamp first: a negative start would count from the end
            x0, y0 = max(0, int(x)), max(0, int(y))
            m[y0 : max(y0, min(h, math.ceil(y + bh))), x0 : max(x0, min(w, math.ceil(x + bw)))] = 0
        if self.polygons:
            pts = [np.round(np.asarray(p, float)).astype(np.int32) for p in self.polygons]
            cv2.fillPoly(m, pts, 0)
        return m

    @classmethod
    def from_spec(cls, raw) -> OverlayMask | None:
        """``overlay_mask`` as written (module docstring), or ``spec()``; None = no overlays."""
        if raw is None:
            return None
        if isinstance(raw, str):
            raw = {"png": raw}
        unknown = set(raw) - {"png", "png_sha256", "boxes", "polygons", "status", "note"}
        if unknown:
            raise ValueError(f"overlay_mask: unknown keys {sorted(unknown)}")
        boxes = tuple(tuple(float(v) for v in b) for b in raw.get("boxes") or ())
        polys = tuple(tuple((float(x), float(y)) for x, y in p) for p in raw.get("polygons") or ())
        m = cls(raw.get("png"), boxes, polys, raw.get("status", "draft"))
        if m.status not in MASK_STATUS:
            raise ValueError(f"overlay_mask.status must be draft or confirmed, not {m.status!r}")
        if any(len(b) != 4 or b[2] <= 0 or b[3] <= 0 for b in boxes):
            raise ValueError("overlay_mask.boxes: [x, y, w, h] with w, h > 0")
        if any(len(p) < 3 for p in polys):
            raise ValueError("overlay_mask.polygons: at least 3 points each")
        if not (m.png or boxes or polys):
            raise ValueError("overlay_mask needs png, boxes or polygons (null = no overlays)")
        if m.png and not resolve(m.png).exists():
            raise ValueError(f"overlay_mask.png {m.png} does not exist")
        return m

    def spec(self) -> dict:
        """JSON-able form for ``from_spec`` (a run's cache key: it includes the PNG's hash)."""
        polygons = [[list(q) for q in p] for p in self.polygons]
        out = {"png": self.png, "boxes": [list(b) for b in self.boxes], "polygons": polygons,
               "status": self.status}  # fmt: skip
        if self.png:
            out["png_sha256"] = hashlib.sha256(resolve(self.png).read_bytes()).hexdigest()
        return out

    def info(self, size: tuple[int, int] | None = None) -> dict:
        """What a result file records about the mask (excluded share when ``size`` is given)."""
        out = {"status": self.status, "png": self.png, "boxes": [list(b) for b in self.boxes],
               "polygons": len(self.polygons)}  # fmt: skip
        if size is not None:
            out["excluded_fraction"] = round(float((self.array(size) == 0).mean()), 4)
        return out


@dataclass(frozen=True)
class Shot:
    name: str
    video: str
    stratum: str
    venue_group: str
    core: bool
    role: str | None
    duration_s: float | None = None
    venue_confirmed: bool = False
    info: dict = field(default_factory=dict, compare=False)  # every other field, as written
    segments: tuple[tuple[int, int], ...] | None = None  # [first, last] frames; None = whole clip
    overlay: OverlayMask | None = None  # None = no overlays


@dataclass
class Registry:
    strata: dict[str, dict]
    shots: dict[str, Shot]

    def core(self, stratum: str | None = None, role: str | None = None) -> list[Shot]:
        """Core shots, optionally of one stratum and / or one role ("dev", "test")."""
        return [
            s
            for s in self.shots.values()
            if s.core
            and (stratum is None or s.stratum == stratum)
            and (role is None or s.role == role)
        ]

    def by_stratum(self) -> dict[str, list[Shot]]:
        """Core shots per stratum: the unit every RQ1-RQ2 table is reported in."""
        return {k: self.core(k) for k in self.strata if self.core(k)}

    def parameters_from(self, stratum: str) -> str:
        return self.strata[stratum].get("parameters_from", stratum)

    def find(self, key: str | Path) -> Shot | None:
        """The shot named ``key``, else the one whose video is the same file (a ``real_shots``
        entry such as shot01_pack points at shot01's video); None if not registered."""
        if str(key) in self.shots:
            return self.shots[str(key)]
        target = _same_file(key)
        for s in self.shots.values():
            if _same_file(s.video) == target:
                return s
        return None

    def select(self, split: str = "all", stratum: str | None = None) -> list[Shot]:
        """Core shots of one split ("dev", "test" or "all") and optionally one stratum."""
        if split not in SPLITS:
            raise ShotRegistryError(f"split must be one of {', '.join(SPLITS)}, not {split!r}")
        return self.core(stratum, None if split == "all" else split)


def load_shots(path: str | Path = DEFAULT) -> Registry:
    from aerialrace.runinfo import note_input

    note_input(path)
    raw = yaml.safe_load(resolve(path).read_text(encoding="utf-8")) or {}
    strata = raw.get("strata") or {}
    shots, problems = {}, []
    for name, d in (raw.get("shots") or {}).items():
        d = dict(d or {})
        missing = [k for k in ("video", "stratum", "venue_group", "core") if k not in d]
        if missing:
            problems.append(f"{name}: missing {', '.join(missing)}")
            continue
        try:
            segments = _segments(d.pop("segments", None))
            overlay = OverlayMask.from_spec(d.pop("overlay_mask", None))
        except (TypeError, ValueError) as e:
            problems.append(f"{name}: {e}")
            continue
        shot = Shot(
            name=name,
            video=str(d.pop("video")),
            stratum=str(d.pop("stratum")),
            venue_group=str(d.pop("venue_group")),
            core=bool(d.pop("core")),
            role=d.pop("role", None),
            duration_s=d.pop("duration_s", None),
            venue_confirmed=bool(d.pop("venue_confirmed", False)),
            info=d,
            segments=segments,
            overlay=overlay,
        )
        shots[name] = shot
        problems += _check_shot(shot, strata)
    problems += _check_groups(shots, strata)
    if problems:
        raise ShotRegistryError(f"{path}: " + "; ".join(problems))
    return Registry(strata, shots)


def _segments(raw) -> tuple[tuple[int, int], ...] | None:
    """``segments`` as written -> sorted, disjoint (first, last) frame pairs; None = whole clip."""
    if raw is None:
        return None
    out = []
    for seg in raw:
        if len(seg) != 2 or any(isinstance(v, bool) or int(v) != v for v in seg):
            raise ValueError(f"a segment is [first, last] (whole frames), not {seg!r}")
        a, b = int(seg[0]), int(seg[1])
        if a < 0 or b < a:
            raise ValueError(f"segment {[a, b]}: needs 0 <= first <= last")
        if out and a <= out[-1][1]:
            raise ValueError(f"segment {[a, b]}: segments must be sorted and must not overlap")
        out.append((a, b))
    if not out:
        raise ValueError("segments is empty (null = the whole clip)")
    return tuple(out)


def _check_shot(s: Shot, strata: dict) -> list[str]:
    out = []
    if s.stratum not in strata:
        out.append(f"{s.name}: unknown stratum {s.stratum!r} (known: {', '.join(strata)})")
    if s.role not in ROLES:
        out.append(f"{s.name}: role must be dev, test or null, not {s.role!r}")
    if s.core:
        if s.duration_s is None or float(s.duration_s) < MIN_DURATION_S:
            out.append(f"{s.name}: a core shot needs >= {MIN_DURATION_S:g} s, has {s.duration_s}")
        ratio = (s.info.get("feasibility") or {}).get("inlier_ratio_median")
        if ratio is None or float(ratio) < MIN_INLIER_RATIO:
            out.append(f"{s.name}: a core shot needs median inlier ratio >= {MIN_INLIER_RATIO}")
    elif not s.info.get("why"):
        out.append(f"{s.name}: a supplementary shot needs 'why' it is not core")
    if s.stratum in strata and s.role == "dev":
        src = strata[s.stratum].get("parameters_from", s.stratum)
        if src != s.stratum:
            out.append(f"{s.name}: stratum {s.stratum} takes its parameters from {src}, so its "
                       "shots cannot be dev shots")  # fmt: skip
    return out


def _check_groups(shots: dict[str, Shot], strata: dict) -> list[str]:
    out = []
    for k, v in strata.items():
        if v.get("parameters_from", k) not in strata:
            out.append(
                f"stratum {k}: parameters_from {v.get('parameters_from')!r} is not a stratum"
            )
    roles: dict[str, dict[str, list[str]]] = {}
    for s in shots.values():
        if s.info.get("same_venue_as_dev"):
            # a venue found only after the split was frozen: the test shot keeps its role (it was
            # evaluated once with frozen parameters) but is reported as a same-venue held-out shot
            if s.role != "test":
                out.append(f"{s.name}: same_venue_as_dev is only for a test shot")
            continue
        if s.role:
            roles.setdefault(s.venue_group, {}).setdefault(s.role, []).append(s.name)
    for g, by_role in roles.items():
        if "dev" in by_role and "test" in by_role:
            out.append(f"venue group {g}: dev {by_role['dev']} and test {by_role['test']} share a "
                       "venue; keep the group on one side")  # fmt: skip
    return out


# ---------------------------------------------------------------------- test-set guard


def _same_file(path: str | Path) -> str:
    p = resolve(path)
    try:
        return str(p.resolve())
    except OSError:
        return str(p)


def config_digest(cfg: dict | None) -> str:
    """Short SHA-256 of the whole config (any change counts: the conservative reading)."""
    if cfg is None:
        return ""
    text = json.dumps(cfg, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def code_version() -> str:
    """``git describe --always --dirty`` of the project ("" when git is not available)."""
    try:
        out = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, timeout=30)  # fmt: skip
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def read_log(path: str | Path = TEST_LOG) -> list[dict]:
    p = resolve(path)
    if not p.exists():
        return []
    with p.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _append_log(path: str | Path, row: dict) -> None:
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with p.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, LOG_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_COLUMNS})


def use_shot(
    reg: Registry,
    key: str | Path,
    purpose: str,
    script: str,
    cfg: dict | None = None,
    allow_test: bool = False,
    log_path: str | Path = TEST_LOG,
) -> Shot | None:
    """Gate one use of a real shot by its split role (module docstring); returns its ``Shot``
    (None if it is not registered). Raises ``ShotRegistryError`` when the use is not allowed."""
    if purpose not in PURPOSES:
        raise ShotRegistryError(f"purpose must be one of {', '.join(PURPOSES)}, not {purpose!r}")
    shot = reg.find(key)
    if shot is None:
        print(f"note: {key} is not in {DEFAULT}: no split role (not RQ1-RQ2 evidence)")
        return None
    if shot.role != "test":
        return shot
    if purpose == "tune":
        raise ShotRegistryError(
            f"{shot.name} is a test shot: parameters are never chosen on it (task 0-7). Use the "
            f"dev shots: {', '.join(s.name for s in reg.select('dev'))}"
        )
    if purpose == "evaluate" and not allow_test:
        raise ShotRegistryError(
            f"{shot.name} is a test shot: evaluate it only with frozen parameters and say so with "
            f"--test-shot; every such run is logged in {TEST_LOG}"
        )
    digest = config_digest(cfg)
    same = (shot.name, script, purpose)
    before = [r for r in read_log(log_path) if (r["shot"], r["script"], r["purpose"]) == same]
    if before:
        other = {r["config_sha256"] for r in before} - {digest, ""}
        print(f"WARNING: test shot {shot.name} already ran {len(before)} time(s) through {script}"
              + ("; with other parameters before: report every run" if other else ""))  # fmt: skip
    _append_log(log_path, {
        "time": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "script": script, "shot": shot.name, "stratum": shot.stratum, "purpose": purpose,
        "config_sha256": digest, "code": code_version(), "command": " ".join(sys.argv),
    })  # fmt: skip
    return shot


def split_info(shot: Shot | None) -> dict | None:
    """What a result file records about its shot's place in the split."""
    if shot is None:
        return None
    return {"registry_shot": shot.name, "role": shot.role, "stratum": shot.stratum,
            "core": shot.core, "venue_group": shot.venue_group,
            "same_venue_as_dev": bool(shot.info.get("same_venue_as_dev"))}  # fmt: skip


# ---------------------------------------------------------------------- segments and overlays


def shot_segments(shot: Shot | None, n_frames: int) -> list[tuple[int, int]]:
    """The single-shot intervals (first, last) of ``shot`` among frames 0..n_frames-1: the
    registry's ``segments`` cut at ``n_frames`` (a shorter run), or the whole clip for a shot
    without segments or not in the registry. Raises if no segment starts before ``n_frames``."""
    if n_frames <= 0:
        raise ShotRegistryError("no frames")
    if shot is None or shot.segments is None:
        return [(0, n_frames - 1)]
    out = [(a, min(b, n_frames - 1)) for a, b in shot.segments if a < n_frames]
    if not out:
        raise ShotRegistryError(f"{shot.name}: no segment starts before frame {n_frames}")
    return out


def segment_index(segments: list[tuple[int, int]] | None, n: int) -> np.ndarray:
    """Segment number of each of ``n`` frames, -1 outside every segment (None = one segment)."""
    if segments is None:
        return np.zeros(n, int)
    idx = np.full(n, -1)
    for k, (a, b) in enumerate(segments):
        idx[a : b + 1] = k
    return idx


def shot_mask(shot: Shot | None, size: tuple[int, int]) -> np.ndarray | None:
    """The shot's overlay mask for a ``size`` = (w, h) video (255 = usable), None without one."""
    return None if shot is None or shot.overlay is None else shot.overlay.array(size)


def shot_setup(
    shot: Shot | None, segments: list[tuple[int, int]], size: tuple[int, int], masked: bool
) -> dict:
    """What a result file records about the segments and the overlay mask a run used."""
    mask = None
    if shot is not None and shot.overlay is not None:
        mask = shot.overlay.info(size) | {"applied": masked}
    return {"segments": [list(s) for s in segments], "overlay_mask": mask}
