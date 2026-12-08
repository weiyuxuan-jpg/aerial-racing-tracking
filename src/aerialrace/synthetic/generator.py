"""Render a synthetic shot by warping a planar track image along a programmed camera path.

Each frame comes with its exact world -> frame homography G_t, so H_{0<-t} = G_0 . G_t^{-1} is
ground truth for registration (RQ1). An optional car sprite drives along the track centre line
with a programmed speed profile; its ground point, box and stop intervals are exact ground truth
for tracking (RQ2) and stop candidates (RQ3). Motion blur is rendered by averaging sub-frame warps
over the exposure (car included), and sensor noise is added last; the ground truth is the
mid-exposure state.

Harder shots (RQ4): ``rivals`` adds similar-looking cars that drive the same centre line at a
programmed gap and lateral offset (to provoke tracker switches; their boxes are ground truth too),
and ``occluders`` adds static bands the cars pass under (a bridge hides them, a tree shadow
darkens them; the hidden fraction of the target's body is ground truth). See occluders.py and
difficulty.py.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from aerialrace.config import resolve
from aerialrace.registration.homography import apply
from aerialrace.video import iter_frames

from .camera import POSE_FIELDS, CameraPath
from .car import CarSprite
from .occluders import OccluderLayer
from .track import CarMotion, CentreLine, RivalMotion, SpeedProfile


def load_background(cfg: dict) -> np.ndarray:
    """Background from ``{image: path}`` or ``{video: path, frame: n}``, optionally ``scale``d."""
    if "image" in cfg:
        from aerialrace.runinfo import note_input

        note_input(cfg["image"])
        img = cv2.imread(str(resolve(cfg["image"])), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(cfg["image"])
    else:
        n = cfg.get("frame", 0)
        _, _, img = next(iter_frames(resolve(cfg["video"]), start=n, stop=n + 1))
    s = cfg.get("scale", 1.0)
    return img if s == 1.0 else cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


STOP_DEFINITION = (
    "slow_s: longest interval around a stop where speed <= alpha * v_before (proposal 5.6); "
    "match detections against slow_s. stopped_s: speed is exactly 0."
)


@dataclass
class SyntheticFrame:
    idx: int
    t: float
    image: np.ndarray  # BGR uint8
    G: np.ndarray  # H_{t<-W}, world (background px) -> frame
    inside: bool  # whole frame footprint lies inside the background


class SyntheticSequence:
    def __init__(
        self,
        background: np.ndarray,
        scenario: dict,
        frame_size,
        fps: float,
        centre_line=None,
        stop_alpha: float = 0.1,
    ):
        """``centre_line``: default track waypoints (world px) for a scenario's ``car``."""
        self.ground = background  # the track plane without occluders
        self.frame_size = tuple(frame_size)
        self.fps = fps
        h, w = background.shape[:2]
        self.world_size = (w, h)
        self.motion = self.car = None
        self.rivals: list[tuple[RivalMotion, CarSprite]] = []
        line = None
        car = scenario.get("car")
        if car is not None:
            waypoints = car.get("centre_line", centre_line)
            if waypoints is None:
                raise ValueError("a car needs a centre line: car.centre_line or track_centre_line")
            line = CentreLine(waypoints)
            profile = SpeedProfile(car["speed_profile"])
            self.motion = CarMotion(line, profile, car.get("start_s_px", 0.0))
            self.car = self._sprite(car)
            self.stop_alpha = stop_alpha
            for r in scenario.get("rivals", []):
                motion = RivalMotion(self.motion, r["gap_px"], r.get("lateral_px", 0.0))
                self.rivals.append((motion, self._sprite({**car, **r})))
        elif scenario.get("rivals"):
            raise ValueError("rivals drive relative to the target: the scenario needs a car")
        self.occluders = None
        if scenario.get("occluders"):
            if line is None:
                raise ValueError("occluders are placed along the car's centre line: add a car")
            self.occluders = OccluderLayer.from_config(
                scenario["occluders"], line, self.motion, background.shape, scenario.get("seed", 0)
            )
        # what the camera sees without cars; the same array as the ground when nothing occludes
        self.world = background if self.occluders is None else self.occluders.bake(background)
        follow_fn = self.motion.position if self.motion is not None else None
        self.path = CameraPath(scenario, self.frame_size, fps, self.world_size, follow_fn)
        self.n_frames = self.path.n_frames
        self.noise_sigma = scenario.get("noise_sigma", 0.0)
        self.blur_samples = max(1, scenario.get("blur_samples", 1))
        self.exposure = scenario.get("exposure", 0.5)  # fraction of the frame interval
        self.rng = np.random.default_rng(scenario.get("seed", 0) + 1)

    @staticmethod
    def _sprite(car: dict) -> CarSprite:
        return CarSprite(
            size_px=car.get("size_px", (46, 20)),
            colour=car.get("colour", "#d62828"),
            body_offset_px=car.get("body_offset_px", (0.0, -5.0)),
            shadow_offset_px=car.get("shadow_offset_px", (4.0, 3.0)),
        )

    # ------------------------------------------------------------ camera ground truth

    def homography(self, idx: int) -> np.ndarray:
        return self.path.homography(idx / self.fps)

    def H_ref_from(self, idx: int, ref: int = 0) -> np.ndarray:
        """True H_{ref<-idx}."""
        H = self.homography(ref) @ np.linalg.inv(self.homography(idx))
        return H / H[2, 2]

    # ------------------------------------------------------------ rendering

    def _cars_at(self, t: float) -> list[tuple[CarSprite, np.ndarray, float]]:
        """(sprite, ground point, heading) of every car at time ``t``; the target first."""
        if self.car is None:
            return []
        cars = [(self.car, self.motion.position(t), float(self.motion.heading_deg(t)))]
        for motion, sprite in self.rivals:
            cars.append((sprite, motion.position(t), float(motion.heading_deg(t))))
        return cars

    def _warp(self, G: np.ndarray, t: float) -> np.ndarray:
        """Warp the world (with the cars at time ``t`` composited on it) into the frame."""
        restore = None
        cars = self._cars_at(t)
        patches = [sp.patch(g, self.world.shape) for sp, g, _ in cars]
        patches = [(ys, xs) for ys, xs in patches if ys.stop > ys.start and xs.stop > xs.start]
        if patches:  # one region around all cars: draw them on the ground, then the occluders
            ys = slice(min(p[0].start for p in patches), max(p[0].stop for p in patches))
            xs = slice(min(p[1].start for p in patches), max(p[1].stop for p in patches))
            origin = np.array([xs.start, ys.start], float)
            region = self.ground[ys, xs].copy()
            for sprite, g, heading in cars:
                sprite.composite(region, g - origin, heading)
            # None: no occluder near the cars, so the world equals the ground in this region
            tau = None if self.occluders is None else self.occluders.transmission(ys, xs)
            if tau is not None:  # baked + (with cars - ground) * tau
                ground = self.ground[ys, xs].astype(np.float32)
                mixed = self.world[ys, xs] + (region - ground) * tau[..., None]
                region = np.clip(mixed + 0.5, 0, 255).astype(np.uint8)
            restore = (ys, xs, self.world[ys, xs].copy())
            self.world[ys, xs] = region
        try:
            return cv2.warpPerspective(
                self.world,
                G,
                self.frame_size,
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
        finally:
            if restore is not None:
                ys, xs, saved = restore
                self.world[ys, xs] = saved

    def _inside(self, G: np.ndarray) -> bool:
        w, h = self.frame_size
        pts = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64).reshape(-1, 1, 2)
        world = cv2.perspectiveTransform(pts, np.linalg.inv(G)).reshape(-1, 2)
        W, H = self.world_size
        return bool(((world >= 0) & (world <= (W, H))).all())

    def render(self, idx: int) -> SyntheticFrame:
        t = idx / self.fps
        G = self.path.homography(t)
        if self.blur_samples == 1:
            img = self._warp(G, t).astype(np.float32)
        else:
            half = 0.5 * self.exposure / self.fps
            ts = np.linspace(t - half, t + half, self.blur_samples)
            img = np.mean(
                [self._warp(self.path.homography(s), s) for s in ts], axis=0, dtype=np.float32
            )
        if self.noise_sigma > 0:
            img += self.rng.normal(0.0, self.noise_sigma, img.shape).astype(np.float32)
        img = np.clip(img + 0.5, 0, 255).astype(np.uint8)
        return SyntheticFrame(idx, t, img, G, self._inside(G))

    def __iter__(self) -> Iterator[SyntheticFrame]:
        for idx in range(self.n_frames):
            yield self.render(idx)

    # ------------------------------------------------------------ car ground truth

    def _box(self, sprite: CarSprite, G: np.ndarray, g, heading: float) -> np.ndarray:
        """Axis-aligned frame box (x0, y0, x1, y1) around a car's visible body."""
        body = apply(G, sprite.body_corners(g, heading))
        return np.r_[body.min(axis=0), body.max(axis=0)]

    def hidden_fractions(self, idx: int) -> tuple[float, float]:
        """Fractions of the target's drawn body under a bridge and under a shadow (mid-exposure)."""
        if self.occluders is None:
            return 0.0, 0.0
        t = idx / self.fps
        g, hd = self.motion.position(t), float(self.motion.heading_deg(t))
        ys, xs, a = self.car.body_alpha(g, hd, self.world.shape)
        total = float(a.sum())
        if total <= 0:
            return 0.0, 0.0
        cov = (self.occluders.coverage(ys, xs, kind) for kind in ("bridge", "shadow"))
        bridge, shadow = (float((a * c).sum()) / total for c in cov)
        return bridge, shadow

    def car_state(self, idx: int, dt: float = 1e-3) -> dict:
        """Exact car ground truth for frame ``idx`` (mid-exposure).

        ``frame_*`` are frame px, ``ref_*`` reference-keyframe (frame 0) px, ``world_*``
        background px. The ground point is the footprint centre (= tyre-contact centroid on the
        ground); the box is the visible body, displaced by its height offset. ``visible``: the
        box lies inside the frame; ``occluded_fraction`` / ``shaded_fraction``: share of the body
        under a bridge / a shadow (the box stays the full, amodal box).
        """
        if self.motion is None:
            raise ValueError("scenario has no car")
        m, t = self.motion, idx / self.fps
        G, G0 = self.path.homography(t), self.path.homography(0.0)
        g, hd = m.position(t), float(m.heading_deg(t))
        tyres = apply(G, self.car.tyre_contacts(g, hd))
        x0, y0, x1, y1 = self._box(self.car, G, g, hd)
        w, h = self.frame_size
        occluded, shaded = self.hidden_fractions(idx)

        def speed(project) -> float:  # central difference of a projected ground point
            a, b = project(t - dt), project(t + dt)
            return float(np.linalg.norm(b - a) / (2 * dt))

        gf, gr = apply(G, g)[0], apply(G0, g)[0]
        return {
            "frame": idx,
            "t_s": t,
            "world_x": float(g[0]),
            "world_y": float(g[1]),
            "heading_deg": hd,
            "arc_length_px": float(m.arc_length(t)),
            "speed_world_px_s": float(m.speed(t)),
            "frame_x": gf[0],
            "frame_y": gf[1],
            "ref_x": gr[0],
            "ref_y": gr[1],
            "speed_ref_px_s": speed(lambda s: apply(G0, m.position(s))[0]),
            "speed_image_px_s": speed(lambda s: apply(self.path.homography(s), m.position(s))[0]),
            "bbox_x": x0,
            "bbox_y": y0,
            "bbox_w": x1 - x0,
            "bbox_h": y1 - y0,
            "box_centre_x": (x0 + x1) / 2,
            "box_centre_y": (y0 + y1) / 2,
            "box_bottom_x": (x0 + x1) / 2,
            "box_bottom_y": y1,
            "tyre_centroid_x": tyres[:, 0].mean(),
            "tyre_centroid_y": tyres[:, 1].mean(),
            "tyres_frame": tyres,
            "visible": bool(x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h),
            "occluded_fraction": occluded,
            "shaded_fraction": shaded,
        }

    def rival_states(self, idx: int) -> list[dict]:
        """Ground truth of each rival car at frame ``idx``: world / frame point, box, gap."""
        t = idx / self.fps
        G = self.path.homography(t)
        out = []
        for motion, sprite in self.rivals:
            g, hd = motion.position(t), float(motion.heading_deg(t))
            x0, y0, x1, y1 = self._box(sprite, G, g, hd)
            out.append(
                {
                    "world": np.asarray(g, float),
                    "frame": apply(G, g)[0],
                    "bbox": np.array([x0, y0, x1 - x0, y1 - y0]),
                    "gap_px": float(motion.gap(t)),
                    "speed_px_s": float(motion.speed(t)),
                }
            )
        return out

    def stops(self) -> list[dict]:
        """Ground-truth stops with frame ranges (see ``SpeedProfile.stops`` for the definition)."""
        out = []
        for st in self.motion.profile.stops(self.stop_alpha):
            for key in ("stopped", "slow"):
                a, b = st[f"{key}_s"]
                st[f"{key}_frames"] = [
                    int(np.ceil(a * self.fps - 1e-9)),
                    int(np.floor(b * self.fps + 1e-9)),
                ]
            out.append(st)
        return [s for s in out if s["slow_s"][0] < self.n_frames / self.fps]

    # ------------------------------------------------------------ export

    def ground_truth(self) -> tuple[dict, pd.DataFrame | None, dict | None]:
        """All ground truth in memory: (arrays as in ground_truth.npz, car table, stops meta)."""
        n = self.n_frames
        arrays = {
            "t_s": np.arange(n) / self.fps,
            "G_frame_from_world": np.array([self.homography(i) for i in range(n)]),
            "H_ref_from_t": np.array([self.H_ref_from(i) for i in range(n)]),
            "pose": np.array([self.path.pose(i / self.fps) for i in range(n)]),
            "pose_fields": np.array(POSE_FIELDS),
        }
        if self.motion is None:
            return arrays, None, None
        states = [self.car_state(i) for i in range(n)]
        df = pd.DataFrame([{k: v for k, v in s.items() if k != "tyres_frame"} for s in states])
        stops = self.stops()
        in_stop = np.zeros(n, bool)
        for st in stops:
            a, b = st["slow_frames"]
            in_stop[a : b + 1] = True
        df["stopped"] = df["speed_world_px_s"] <= 1e-9
        df["in_stop_interval"] = in_stop
        arrays |= {
            "car_ground_point_frame": df[["frame_x", "frame_y"]].to_numpy(),
            "car_ground_point_ref": df[["ref_x", "ref_y"]].to_numpy(),
            "car_ground_point_world": df[["world_x", "world_y"]].to_numpy(),
            "car_bbox_frame": df[["bbox_x", "bbox_y", "bbox_w", "bbox_h"]].to_numpy(),
            "car_tyres_frame": np.array([s["tyres_frame"] for s in states]),
            "car_speed_ref_px_s": df["speed_ref_px_s"].to_numpy(),
            "car_visible": df["visible"].to_numpy(),
            "car_occluded_fraction": df["occluded_fraction"].to_numpy(),
            "car_shaded_fraction": df["shaded_fraction"].to_numpy(),
            "stops_slow_s": np.array([s["slow_s"] for s in stops]).reshape(-1, 2),
        }
        if self.rivals:
            rs = [self.rival_states(i) for i in range(n)]
            arrays |= {
                f"rival_{key}": np.array([[r[src] for r in row] for row in rs])
                for key, src in (
                    ("bbox_frame", "bbox"),
                    ("ground_point_frame", "frame"),
                    ("ground_point_world", "world"),
                    ("gap_px", "gap_px"),
                    ("speed_px_s", "speed_px_s"),
                )
            }
            arrays["rival_lateral_px"] = np.array([m.lateral for m, _ in self.rivals])
        meta = {
            "definition": STOP_DEFINITION,
            "alpha": self.stop_alpha,
            "fps": self.fps,
            "frames": n,
            "units": "seconds, frame indices, world px/s",
            "stops": stops,
        }
        if self.occluders is not None:
            meta["occluders"] = [o.as_dict() for o in self.occluders.items]
        return arrays, df, meta

    def save_ground_truth(self, out_dir: str | Path) -> None:
        """Write ground_truth.npz (+ car_track.csv and stops.json when there is a car)."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        arrays, df, meta = self.ground_truth()
        if df is not None:
            df.round(4).to_csv(out / "car_track.csv", index=False)
            (out / "stops.json").write_text(json.dumps(meta, indent=2))
        np.savez_compressed(out / "ground_truth.npz", **arrays)
