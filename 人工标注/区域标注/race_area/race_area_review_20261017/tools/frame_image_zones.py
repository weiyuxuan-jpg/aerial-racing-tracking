"""Add per-frame IMAGE-pixel exclusion zones to a race-area config that uses reference coords
(helper; every zone stays a candidate until a person confirms it).

    python 人工标注/race_area_review_20261017/tools/frame_image_zones.py --config CONFIG.yaml
        --spec ZONES.yaml [--out CONFIG.yaml] [--check]

The loader (aerialrace.race_area) takes one coordinate system per config. A zone that must be
drawn in the pixels of one frame (because the reference frame does not see that place, or the
homography chain cannot be trusted there) is therefore stored as

    frames: [f, f]            # active on frame f only
    image_polygon: [[x, y]]   # what a person drew, in frame-f pixels (the loader ignores it)
    polygon: [[X, Y]]         # the same outline in reference px: H[f] applied to image_polygon

On frame f the loader maps ``polygon`` back with inv(H[f]), which returns ``image_polygon``
exactly (checked here to < 0.01 px), so the zone does not depend on how accurate H[f] is, and
on every other frame it is inactive. Zones written by an earlier run (``generated_from:
image_polygon``) are replaced; all other zones are kept unchanged (checked). The spec lists
zones as ``{name, reason, frame, image_polygon}``. ``--check`` only verifies a config.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

from aerialrace.race_area import load_race_area

TAG = "image_polygon"


def to_reference(H, poly):
    p = np.c_[np.asarray(poly, float), np.ones(len(poly))] @ np.asarray(H).T
    if (p[:, 2] <= 0).any():
        raise SystemExit("image polygon crosses the reference frame's horizon: cannot store it")
    return p[:, :2] / p[:, 2:3]


def check(path: str) -> int:
    area = load_race_area(path)
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    n = 0
    for z in cfg.get("exclude") or []:
        if z.get("generated_from") != TAG:
            continue
        f = int(z["frames"][0])
        got = {zz.name: poly for zz, poly in area.polygons(f)[1]}[z["name"]]
        err = float(np.abs(got - np.asarray(z["image_polygon"], float)).max())
        if err > 0.01:
            raise SystemExit(f"{z['name']}: round trip off by {err:.3f} px on frame {f}")
        for g in (f - 24, f + 24):  # neighbouring sampled frames: inactive
            if 0 <= g < len(area.homographies) and np.isfinite(area.homographies[g]).all():
                assert z["name"] not in {zz.name for zz, _ in area.polygons(g)[1]}
        print(f"ok {z['name']}: frame {f}, round trip {err:.1e} px, inactive on other frames")
        n += 1
    print(f"{n} image-pixel zones verified in {path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--spec", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        return check(args.config)
    text = Path(args.config).read_text(encoding="utf-8")
    header = "".join(line + "\n" for line in text.splitlines() if line.startswith("#"))
    cfg = yaml.safe_load(text)
    if cfg.get("coords") != "reference":
        raise SystemExit("config is not in reference coords: write image zones directly")
    H = np.load(cfg["homographies"]["file"])[cfg["homographies"].get("key", "H_C2")]
    kept = [z for z in cfg.get("exclude") or [] if z.get("generated_from") != TAG]
    spec = yaml.safe_load(Path(args.spec).read_text(encoding="utf-8"))
    new = []
    for s in spec["zones"]:
        f = int(s["frame"])
        if not np.isfinite(H[f]).all():
            raise SystemExit(f"{s['name']}: no homography for frame {f}")
        ref = to_reference(H[f], s["image_polygon"])
        new.append({
            "name": s["name"],
            "reason": s["reason"],
            "status": "candidate",
            "frames": [f, f],
            "generated_from": TAG,
            "image_polygon": [[float(x), float(y)] for x, y in s["image_polygon"]],
            "polygon": [[round(float(x), 3), round(float(y), 3)] for x, y in ref],
        })  # fmt: skip
    cfg["exclude"] = kept + new
    extra = "".join(f"# {line}\n" for line in spec.get("header", "").strip().splitlines())
    out = Path(args.out or args.config)
    out.write_text(
        header + extra + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False, width=100),
        encoding="utf-8",
    )
    after = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert [z for z in after["exclude"] if z.get("generated_from") != TAG] == kept
    print(f"{len(kept)} existing zones kept unchanged, {len(new)} image-pixel zones written")
    return check(str(out))


if __name__ == "__main__":
    sys.exit(main())
