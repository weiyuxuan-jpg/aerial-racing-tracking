"""Difficulty knobs for synthetic shots (RQ4): one factor at a time on top of a base scenario.

Every function returns a modified deep copy (the base is never changed); a level of None returns
the base unchanged, i.e. the nominal level. Ground truth stays exact: noise, blur and jitter only
change the rendering or the (known) camera path, occluders are static parts of the plane, and a
rival is an extra car with its own ground truth.

  factor          level                               what changes
  noise_sigma     std of Gaussian noise (grey levels) ``noise_sigma``
  blur_px         blur length at the peak image speed ``exposure`` and ``blur_samples``
  zoom_rate       d ln(zoom) / dt                     zoom in / out, alternating every 2.5 s
  jitter_scale    multiplier                          jitter amplitudes (position, roll, zoom)
  rotation_deg_s  camera roll rate (deg/s)            ``rot_deg_s`` of every segment (an orbit)
  occlusion_s     seconds under a bridge              one opaque band at ``occlusion_start_s``
  rival_offset_m  lateral distance (m)                an identical car passes alongside

``blur_px`` sets the exposure so that the background, moving at the shot's peak image speed,
smears over that many pixels. Exposures above one frame interval are a blur-only knob: the same
blur as a proportionally faster pan, without the larger frame-to-frame motion.
"""

from __future__ import annotations

import copy
import math

FACTORS = (
    "noise_sigma",
    "blur_px",
    "zoom_rate",
    "jitter_scale",
    "rotation_deg_s",
    "occlusion_s",
    "rival_offset_m",
)


def peak_image_speed(sc: dict) -> float:
    """Upper bound on the background's image speed (px/s) from the programmed motion."""
    zoom = sc.get("start", {}).get("zoom", 1.0)
    if sc.get("follow") is not None:  # the camera pans with the car
        world = max(v for _, v in sc["car"]["speed_profile"])
    else:
        world = max(math.hypot(*s.get("pan_px_s", (0, 0))) for s in sc["segments"])
    return world * zoom


def with_noise(sc: dict, sigma: float) -> dict:
    out = copy.deepcopy(sc)
    out["noise_sigma"] = float(sigma)
    return out


def with_blur(sc: dict, blur_px: float, fps: float, max_step_px: float = 2.0) -> dict:
    """Motion blur of ``blur_px`` at the peak image speed, sampled every <= ``max_step_px``."""
    out = copy.deepcopy(sc)
    if blur_px <= 0:
        out["blur_samples"], out["exposure"] = 1, 0.0
        return out
    out["exposure"] = blur_px * fps / peak_image_speed(sc)
    out["blur_samples"] = int(math.ceil(blur_px / max_step_px)) + 1
    return out


def blur_length_px(sc: dict, fps: float) -> float:
    """Blur length a scenario renders at its peak image speed (0 without blur)."""
    if sc.get("blur_samples", 1) <= 1:
        return 0.0
    return sc.get("exposure", 0.5) * peak_image_speed(sc) / fps


def with_zoom_oscillation(sc: dict, rate: float, half_period_s: float = 2.5) -> dict:
    """Add a zoom-in / zoom-out cycle: +rate for half a period, then -rate, and so on."""
    out = copy.deepcopy(sc)
    if rate == 0:
        return out
    segs, t = [], 0.0
    for seg in sc["segments"]:
        end = t + seg["duration_s"]
        while end - t > 1e-9:
            k = math.floor(t / half_period_s + 1e-9)
            piece_end = min(end, (k + 1) * half_period_s)
            sign = 1.0 if k % 2 == 0 else -1.0
            segs.append(
                seg
                | {
                    "duration_s": round(piece_end - t, 9),
                    "zoom_per_s": seg.get("zoom_per_s", 0.0) + sign * rate,
                }
            )
            t = piece_end
    out["segments"] = segs
    return out


def with_jitter_scale(sc: dict, k: float) -> dict:
    out = copy.deepcopy(sc)
    j = out.setdefault("jitter", {})
    for key in ("pos_px", "rot_deg", "zoom"):
        j[key] = j.get(key, 0.0) * k
    return out


def with_rotation(sc: dict, deg_s: float) -> dict:
    out = copy.deepcopy(sc)
    for seg in out["segments"]:
        seg["rot_deg_s"] = float(deg_s)
    return out


def with_occluder(
    sc: dict, start_s: float, duration_s: float, kind: str = "bridge", half_width_px=90.0
) -> dict:
    """The target's ground point is under the band from ``start_s`` for ``duration_s``."""
    out = copy.deepcopy(sc)
    if duration_s <= 0:
        return out
    occ = {"kind": kind, "time_s": [start_s, start_s + duration_s], "half_width_px": half_width_px}
    out.setdefault("occluders", []).append(occ)
    return out


def with_rival(
    sc: dict,
    lateral_px: float,
    pass_s: float,
    gap_px: float = 200.0,
    approach_s: float = 5.0,
    pull_away_px: float = 1500.0,
    pull_away_s: float = 10.0,
    colour: str | None = None,
) -> dict:
    """A rival that catches up from far behind, passes alongside at ``pass_s`` and pulls away.

    The gap runs -pull_away_px -> -gap_px -> +gap_px -> +pull_away_px with smoothstep easing,
    so the rival is alongside (gap within one car length L) for about
    1.3 * ``approach_s`` * L / ``gap_px`` seconds. No colour: the rival looks exactly like the
    target (a teammate in the same livery).
    """
    out = copy.deepcopy(sc)
    t0, t1 = pass_s - approach_s, pass_s + approach_s
    rival = {
        "lateral_px": float(lateral_px),
        "gap_px": [
            [t0 - pull_away_s, -pull_away_px],
            [t0, -gap_px],
            [t1, gap_px],
            [t1 + pull_away_s, pull_away_px],
        ],
    }
    if colour is not None:
        rival["colour"] = colour
    out.setdefault("rivals", []).append(rival)
    return out


def apply_factor(
    sc: dict,
    factor: str,
    level,
    *,
    fps: float,
    px_per_m: float = 10.0,
    occlusion_start_s: float | None = None,
    rival_pass_s: float | None = None,
) -> dict:
    """``sc`` with one difficulty factor set to ``level`` (None: unchanged, the nominal level)."""
    if factor not in FACTORS:
        raise ValueError(f"unknown difficulty factor {factor!r}; known: {FACTORS}")
    if level is None:
        return copy.deepcopy(sc)
    if factor == "noise_sigma":
        return with_noise(sc, level)
    if factor == "blur_px":
        return with_blur(sc, level, fps)
    if factor == "zoom_rate":
        return with_zoom_oscillation(sc, level)
    if factor == "jitter_scale":
        return with_jitter_scale(sc, level)
    if factor == "rotation_deg_s":
        return with_rotation(sc, level)
    if factor == "occlusion_s":
        if occlusion_start_s is None:
            raise ValueError("occlusion_s needs occlusion_start_s for this shot")
        return with_occluder(sc, occlusion_start_s, level)
    if rival_pass_s is None:
        raise ValueError("rival_offset_m needs rival_pass_s for this shot")
    return with_rival(sc, level * px_per_m, rival_pass_s)


def resolve_scenario(scenarios: dict, name: str, fps: float, px_per_m: float = 10.0) -> dict:
    """Scenario ``name`` from the config, with ``base`` and ``difficulty`` expanded.

    ``base: other`` starts from scenario ``other`` (this scenario's own top-level keys replace
    its keys); ``difficulty: {factor: level, ...}`` then applies the knobs in order, with
    ``occlusion_start_s`` / ``rival_pass_s`` given in the same mapping when needed.
    """
    sc = scenarios[name]
    out = resolve_scenario(scenarios, sc["base"], fps, px_per_m) if "base" in sc else {}
    out |= {k: copy.deepcopy(v) for k, v in sc.items() if k not in ("base", "difficulty")}
    knobs = dict(sc.get("difficulty") or {})
    ctx = {k: knobs.pop(k) for k in ("occlusion_start_s", "rival_pass_s") if k in knobs}
    for factor, level in knobs.items():
        out = apply_factor(out, factor, level, fps=fps, px_per_m=px_per_m, **ctx)
    return out
