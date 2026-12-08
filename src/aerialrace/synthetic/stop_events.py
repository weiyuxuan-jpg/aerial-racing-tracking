"""Synthetic follow shots for RQ3 (task D-4): random stops and stop look-alikes.

Each shot is the follow-car template with a random speed profile at a cruise speed: one or two
real stops (stationary 1-5 s) and one or two look-alikes the stop rule must not report:

  brief_stop   stationary so briefly that the slow interval is shorter than T_d (not a stop by
               the definition of proposal 5.6)
  slow_corner  heavy braking to 25-45 % of the speed before, held 1.5-3 s
  crawl        down to 12-20 % of the speed before (just above alpha = 0.1), held 2-4 s

and one of four families on top:

  plain        follow shot only (H1: the camera stops with the car)
  occluded     one stop under a shadow band, or the car passes under a bridge while braking
  camera       a zoom and roll burst of the camera while the car stops
  edge         the camera holds the car near the frame edge (a constant follow offset)

``make_shot`` returns the scenario (for aerialrace.synthetic.generator) and the event list with
the times the analysis needs. Ground-truth stops still come from the generator
(``SpeedProfile.stops``); ``label_stops`` keeps those whose slow interval lasts at least T_d.
"""

from __future__ import annotations

import copy

import numpy as np

from aerialrace.synthetic.track import SpeedProfile

FAMILIES = ("plain", "occluded", "camera", "edge")
NEGATIVES = ("brief_stop", "slow_corner", "crawl")


def _event_kinds(rng: np.random.Generator) -> list[str]:
    n_stop = int(rng.integers(1, 3))
    n_neg = int(rng.integers(1, 3)) if n_stop == 1 else 1
    kinds = ["stop"] * n_stop + [str(k) for k in rng.choice(NEGATIVES, n_neg, replace=False)]
    rng.shuffle(kinds)
    return kinds


def speed_events(
    rng: np.random.Generator, duration_s: float = 30.0, lead_s: float = 4.0
) -> tuple[list[list[float]], list[dict]]:
    """Speed keyframes [[t, v], ...] (world px/s) and the events placed in them.

    Before every event the car cruises at least ``lead_s`` (the stop rule's reference speed is
    the median over [t - 3 s, t - 1 s]). Braking 8-14 m/s^2 and acceleration 4-7 m/s^2 at
    ~10 world px per metre."""
    v = float(rng.uniform(150, 190))
    keys, events, t = [[0.0, v]], [], 0.0
    for kind in _event_kinds(rng):
        t_brake = t + lead_s + float(rng.uniform(0.0, 2.0))
        if kind in ("stop", "brief_stop"):
            low = 0.0
            hold = (
                float(rng.choice([1.0, 1.5, 2.0, 3.0, 5.0]))
                if kind == "stop"
                else float(rng.uniform(0.0, 0.25))
            )
        elif kind == "slow_corner":
            low, hold = v * float(rng.uniform(0.25, 0.45)), float(rng.uniform(1.5, 3.0))
        else:  # crawl
            low, hold = v * float(rng.uniform(0.12, 0.20)), float(rng.uniform(2.0, 4.0))
        t_low = t_brake + (v - low) / float(rng.uniform(80, 140))
        t_go = t_low + hold
        t_back = t_go + (v - low) / float(rng.uniform(40, 70))
        if t_back > duration_s - 1.0:
            break
        keys += [[round(t_brake, 3), v], [round(t_low, 3), low], [round(t_go, 3), low],
                 [round(t_back, 3), v]]  # fmt: skip
        events.append({"kind": kind, "brake_s": round(t_brake, 3), "low_s": round(t_low, 3),
                       "go_s": round(t_go, 3), "back_s": round(t_back, 3),
                       "level": round(low / v, 3)})  # fmt: skip
        t = t_back
    if keys[-1][0] < duration_s:
        keys.append([duration_s, v])
    return keys, events


def fit_length(keys: list[list[float]], budget_px: float) -> list[list[float]]:
    """Scale the speeds so the distance driven stays within ``budget_px`` of centre line."""
    total = float(SpeedProfile(keys).distance(keys[-1][0]))
    if total <= budget_px:
        return keys
    k = budget_px / total
    return [[t, round(v * k, 3)] for t, v in keys]


def make_shot(
    base: dict, family: str, seed: int, duration_s: float = 30.0, line_length_px: float = 4400.0
) -> tuple[dict, list[dict]]:
    """Scenario and events of one RQ3 shot (``base``: the follow-car scenario, resolved)."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}: {FAMILIES}")
    rng = np.random.default_rng([seed, FAMILIES.index(family)])
    start_px = float(rng.uniform(0, 250))
    keys, events = speed_events(rng, duration_s)
    keys = fit_length(keys, line_length_px - start_px - 100)
    sc = copy.deepcopy(base)
    sc["segments"] = [{"duration_s": duration_s, "rot_deg_s": float(rng.uniform(-0.15, 0.15))}]
    sc["car"] = sc["car"] | {"speed_profile": keys, "start_s_px": round(start_px, 1)}
    sc.pop("occluders", None)
    sc.pop("rivals", None)
    stops = [e for e in events if e["kind"] == "stop"]
    target = stops[int(rng.integers(len(stops)))] if stops else None
    for e in events:
        e["family"] = family
        e["family_effect"] = False
    if family == "occluded" and target is not None:
        if rng.random() < 0.5:  # a shadow band over the place where it stops
            s_stop = start_px + float(SpeedProfile(keys).distance(target["low_s"]))
            occ = {"kind": "shadow", "arc_px": [round(s_stop - 45, 1), round(s_stop + 45, 1)],
                   "half_width_px": 90, "strength": 0.55}  # fmt: skip
            target["family_effect"] = "shadow over the stop"
        else:  # under a bridge while braking; it stops beyond the bridge
            a = target["brake_s"] + 0.1
            occ = {"kind": "bridge", "time_s": [a, a + 0.8], "half_width_px": 90}
            target["family_effect"] = "bridge while braking"
        sc["occluders"] = [occ]
    elif family == "camera" and target is not None:
        a = max(0.0, target["low_s"] - 0.5)
        zoom = float(rng.choice([-1, 1]) * rng.uniform(0.08, 0.15))
        roll = float(rng.choice([-1, 1]) * rng.uniform(2.0, 4.0))
        burst = {"duration_s": 2.5, "zoom_per_s": zoom, "rot_deg_s": roll}
        rest = sc["segments"][0]["rot_deg_s"]
        segs = [{"duration_s": a, "rot_deg_s": rest}] if a > 0 else []
        segs += [burst, {"duration_s": duration_s - a - 2.5, "rot_deg_s": rest}]
        sc["segments"] = [s for s in segs if s["duration_s"] > 0]
        target["family_effect"] = "zoom and roll burst"
    elif family == "edge":
        zoom = float(sc.get("start", {}).get("zoom", 1.0))
        half = np.array([960.0, 540.0]) / zoom  # world px from the frame centre to its edges
        axis = int(rng.integers(2))
        off = [0.0, 0.0]
        off[axis] = float(rng.choice([-1, 1]) * 0.72 * half[axis])
        sc["follow"] = sc.get("follow", {}) | {"offset_px": [round(v, 1) for v in off]}
        for e in events:
            e["family_effect"] = "car near the frame edge"
    sc["seed"] = int(seed)
    return sc, events


def label_stops(stops: list[dict], dwell_s: float) -> tuple[list[dict], list[dict]]:
    """(stops by definition, brief stops): a stop counts when its slow interval lasts T_d."""
    keep = [s for s in stops if s["slow_s"][1] - s["slow_s"][0] >= dwell_s]
    brief = [s for s in stops if s["slow_s"][1] - s["slow_s"][0] < dwell_s]
    return keep, brief
