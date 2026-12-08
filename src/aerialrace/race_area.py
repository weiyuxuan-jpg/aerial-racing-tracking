"""Per-video race area: where boxes count as part of the competition, set by a person.

The area is optional. Without a config nothing is filtered (``load_race_area(None)`` is None),
and a filter that is asked for but cannot be applied raises ``RaceAreaError`` instead of
dropping boxes. A config (YAML) holds:

    video: data/raw/<file>.mp4
    status: candidate            # candidate (needs a person) | confirmed
    coords: reference            # reference: polygons in reference-frame px, carried into each
                                 #   frame by the homographies below; image: polygons in frame px
    homographies:                # coords: reference only
      file: outputs/.../<shot>_front_end_v2.npz
      key: H_C2                  # H[t] maps frame t -> reference frame
    rule: centre                 # a box is in the area when its centre is
    include: null                # null = the whole frame; else a list of zones (below)
    exclude:                     # zones taken out of the area
      - name: car_park
        reason: parked road cars beyond the wall
        status: candidate
        polygon: [[x, y], ...]   # in the coordinates named by ``coords``
        frames: [first, last]    # optional (coords: image): only on these frames

The area is meant to be generous: track, run-off, grass and anything a car leaving the track
could reach stay in it; only places that are clearly not part of the race (car parks, a paddock
behind a wall) are excluded. Which places those are is decided per video, by a person.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from aerialrace.config import resolve


class RaceAreaError(RuntimeError):
    """The race-area config is unusable: nothing may be filtered with it."""


@dataclass
class Zone:
    name: str
    polygon: np.ndarray  # (N, 2), in the config's coordinates
    reason: str = ""
    status: str = "candidate"
    frames: tuple[int, int] | None = None

    @classmethod
    def from_config(cls, z: dict, i: int) -> Zone:
        poly = np.asarray(z.get("polygon") or [], float)
        if poly.ndim != 2 or poly.shape[0] < 3 or poly.shape[1] != 2:
            raise RaceAreaError(f"zone {z.get('name', i)!r}: polygon needs >= 3 [x, y] points")
        frames = tuple(int(v) for v in z["frames"]) if z.get("frames") else None
        return cls(
            str(z.get("name") or f"zone{i}"),
            poly,
            str(z.get("reason", "")),
            str(z.get("status", "candidate")),
            frames,
        )


@dataclass
class RaceArea:
    path: str
    video: str
    status: str
    coords: str
    include: list[Zone] | None
    exclude: list[Zone]
    homographies: np.ndarray | None = None
    rule: str = "centre"
    notes: list[str] = field(default_factory=list)

    @classmethod
    def from_file(cls, path: str | Path) -> RaceArea:
        p = resolve(path)
        if not p.is_file():
            raise RaceAreaError(f"race-area config not found: {p}")
        from aerialrace.runinfo import note_input

        note_input(p)
        cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        coords = cfg.get("coords", "image")
        if coords not in ("image", "reference"):
            raise RaceAreaError(f"{p}: coords must be 'image' or 'reference', not {coords!r}")
        if cfg.get("rule", "centre") != "centre":
            raise RaceAreaError(f"{p}: only rule 'centre' is implemented")
        H = None
        if coords == "reference":
            h = cfg.get("homographies") or {}
            f = resolve(h.get("file", ""))
            if not h.get("file") or not f.is_file():
                raise RaceAreaError(
                    f"{p}: coords 'reference' needs homographies.file (missing: {f}); without "
                    "the per-frame homographies the area cannot be placed, so nothing is filtered"
                )
            H = np.load(f)[h.get("key", "H_C2")].astype(float)
        inc = cfg.get("include")
        return cls(
            path=str(path),
            video=str(cfg.get("video", "")),
            status=str(cfg.get("status", "candidate")),
            coords=coords,
            include=None if inc is None else [Zone.from_config(z, i) for i, z in enumerate(inc)],
            exclude=[Zone.from_config(z, i) for i, z in enumerate(cfg.get("exclude") or [])],
            homographies=H,
        )

    def _to_image(self, frame: int, poly: np.ndarray) -> np.ndarray:
        if self.coords == "image":
            return poly
        if self.homographies is None or not 0 <= frame < len(self.homographies):
            raise RaceAreaError(f"no homography for frame {frame} in {self.path}")
        Hf = self.homographies[frame]
        if not np.isfinite(Hf).all():
            raise RaceAreaError(f"homography of frame {frame} is not finite in {self.path}")
        p = np.c_[poly, np.ones(len(poly))] @ np.linalg.inv(Hf).T
        if (p[:, 2] <= 0).any():
            raise RaceAreaError(f"zone polygon crosses the horizon on frame {frame}")
        return p[:, :2] / p[:, 2:3]

    def polygons(self, frame: int) -> tuple[list[tuple[Zone, np.ndarray]] | None, list]:
        """Zones active on ``frame`` with their polygons in that frame's pixels."""

        def active(zs):
            return [z for z in zs if z.frames is None or z.frames[0] <= frame <= z.frames[1]]

        inc = None
        if self.include is not None:
            inc = [(z, self._to_image(frame, z.polygon)) for z in active(self.include)]
        exc = [(z, self._to_image(frame, z.polygon)) for z in active(self.exclude)]
        return inc, exc

    def zone_of(self, frame: int, points) -> list[str | None]:
        """Per point: None if in the race area, else why not ("outside_include" or the name of
        the excluding zone)."""
        inc, exc = self.polygons(frame)
        out = []
        for x, y in np.asarray(points, float).reshape(-1, 2):
            pt = (float(x), float(y))
            if inc is not None and not any(_inside(poly, pt) for _, poly in inc):
                out.append("outside_include")
                continue
            hit = next((z.name for z, poly in exc if _inside(poly, pt)), None)
            out.append(hit)
        return out

    def inside(self, frame: int, points) -> np.ndarray:
        return np.array([z is None for z in self.zone_of(frame, points)], bool)


def _inside(poly: np.ndarray, pt) -> bool:
    return cv2.pointPolygonTest(poly.astype(np.float32).reshape(-1, 1, 2), pt, False) >= 0


def load_stop_zones(path: str | Path | None) -> list[Zone]:
    """Stop-exclusion zones (task D-1, proposal 5.6): pit lane, pit entry / exit and grid, under
    ``stop_exclusion`` of a race-area YAML, as polygons in reference-frame px (frame 0):

        stop_exclusion:
          coords: reference
          zones:
            - {name: pit_lane, reason: ..., status: draft | confirmed, polygon: [[x, y], ...]}

    While the car is inside one, no stop candidate starts and no true stop is counted. The race
    area's own homographies are not needed: positions are already in frame-0 px. Empty without
    a path or a ``stop_exclusion`` section."""
    if not path:
        return []
    p = resolve(path)
    if not p.is_file():
        raise RaceAreaError(f"stop-zone config not found: {p}")
    from aerialrace.runinfo import note_input

    note_input(p)
    se = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("stop_exclusion") or {}
    if se.get("coords", "reference") != "reference":
        raise RaceAreaError(f"{p}: stop_exclusion zones must be in reference coords (frame 0 px)")
    return [Zone.from_config(z, i) for i, z in enumerate(se.get("zones") or [])]


def in_zones(zones: list[Zone], points) -> np.ndarray:
    """Per point (frame-0 px): inside any of the zones? A NaN point is outside."""
    pts = np.asarray(points, float).reshape(-1, 2)
    out = np.zeros(len(pts), bool)
    for i, (x, y) in enumerate(pts):
        if np.isfinite(x) and np.isfinite(y):
            out[i] = any(_inside(z.polygon, (float(x), float(y))) for z in zones)
    return out


def load_race_area(path: str | Path | None) -> RaceArea | None:
    """None when no area is configured (keep every box); raises RaceAreaError if unusable."""
    return None if not path else RaceArea.from_file(path)


def draw(img: np.ndarray, area: RaceArea, frame: int, scale: float = 1.0) -> np.ndarray:
    """Shade the excluded zones (and outside the include zones) on ``img`` and label them."""
    inc, exc = area.polygons(frame)
    shade = img.copy()
    if inc is not None:
        mask = np.zeros(img.shape[:2], np.uint8)
        for _, poly in inc:
            cv2.fillPoly(mask, [np.round(poly * scale).astype(np.int32)], 255)
        shade[mask == 0] = (0.4 * shade[mask == 0] + 0.6 * np.array([0, 0, 120])).astype(np.uint8)
    for _, poly in exc:
        cv2.fillPoly(shade, [np.round(poly * scale).astype(np.int32)], (0, 0, 140))
    out = cv2.addWeighted(shade, 0.35, img, 0.65, 0)
    for zones, colour, kind in ((inc or [], (0, 255, 255), "AREA"), (exc, (0, 0, 255), "EXCLUDE")):
        for z, poly in zones:
            pts = np.round(poly * scale).astype(np.int32)
            cv2.polylines(out, [pts], True, colour, 3)
            mask = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(mask, [pts], 1)
            m = cv2.moments(mask, binaryImage=True)
            if m["m00"] == 0:  # the zone is not in view on this frame
                continue
            cx, cy = int(m["m10"] / m["m00"]) - 120, int(m["m01"] / m["m00"])
            text = f"{kind} {z.name} ({z.status})"
            cv2.putText(out, text, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(out, text, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1)
    return out


def left_area_events(tracks, min_frames: int = 3) -> list[dict]:
    """ "Left the race area" CANDIDATES from tagged track rows (nothing is removed).

    ``tracks``: rows with frame, track_id, x, y, w, h, matched and ``zone`` ("in_area" or the
    name of an excluded zone; anything else, e.g. "unknown", breaks a run). Only matched
    (observed) rows count. A candidate is a run of >= ``min_frames`` matched rows in the area
    followed, with no other observation in between, by >= ``min_frames`` matched rows in one
    excluded zone. It says where a track went, not what happened: no accident judgement.
    """
    import pandas as pd

    df = pd.DataFrame(tracks)
    out = []
    if df.empty:
        return out
    for tid, g in df[df.matched.astype(bool)].sort_values("frame").groupby("track_id"):
        zones, frames = list(g.zone), list(g.frame)
        runs, start = [], 0  # (zone, first index, last index) of consecutive equal zones
        for k in range(1, len(zones) + 1):
            if k == len(zones) or zones[k] != zones[start]:
                runs.append((zones[start], start, k - 1))
                start = k
        for (za, a0, a1), (zb, b0, b1) in zip(runs[:-1], runs[1:], strict=True):
            if za == "in_area" and zb not in ("in_area", "unknown") and a1 - a0 + 1 >= min_frames \
                    and b1 - b0 + 1 >= min_frames:  # fmt: skip
                r = g.iloc[b0]
                out.append({
                    "track_id": int(tid), "last_inside_frame": int(frames[a1]),
                    "first_outside_frame": int(frames[b0]), "zone": zb,
                    "outside_frames": int(b1 - b0 + 1),
                    "cx": round(float(r.x + r.w / 2), 1), "cy": round(float(r.y + r.h / 2), 1),
                })  # fmt: skip
    return out
