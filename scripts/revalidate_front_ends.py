"""Copy cached Stage C front ends with C2's or C1's validity recomputed (tasks A-4, A-5).

``--valid`` (A-4) emulates a front end that still chains through fits passing
``registration.direct`` (the bounds the cache ran with) but marks a frame invalid (A-1: no
measurement, split) only when its fit fails the looser ``--valid`` bounds. ``--c1-valid`` (A-5)
re-decides C1's validity from the cached frame-to-frame signals under ``registration.quality``
with these values merged over it (C1 always chains its fit, so nothing else changes). Without an
option that condition's validity is copied as cached. ``front_end.npz`` is rewritten with the new
``q_c2_valid`` / ``q_c1_valid``; ``truth.npz`` and ``spec.json`` are linked, so the copy still
matches the cache check of rq3_synthetic.py / rq4_sweep.py run with the original config and
``--analyse-only``.

Usage:  python scripts/revalidate_front_ends.py SRC_SHOTS DST_SHOTS [--config FILE]
            [--valid min_inliers=0 min_inlier_ratio=0.1 max_correction_px=25 ...]
            [--c1-valid min_inlier_ratio=0.35 ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import calibrate_c1_quality as c1
import numpy as np
import yaml
from calibrate_direct_quality import revalidate

from aerialrace import runinfo
from aerialrace.config import load_config


def _values(pairs: list[str]) -> dict:
    return {k: yaml.safe_load(v) for k, v in (kv.split("=", 1) for kv in pairs)}


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path, help="shots/ folder of a cached run")
    ap.add_argument("dst", type=Path, help="new shots/ folder")
    ap.add_argument("--config", default=None, help="the config the cache ran with")
    ap.add_argument("--valid", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--c1-valid", nargs="+", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    runinfo.configure(
        load_config(args.config), roots=[args.dst], config_path=args.config, args=args
    )
    reg = load_config(args.config)["registration"]
    before = reg["direct"]
    valid = before | _values(args.valid)
    c1_valid = reg["quality"] | _values(args.c1_valid)
    shots = sorted(p for p in args.src.iterdir() if (p / "front_end.npz").exists())
    for src in shots:
        dst = args.dst / src.name
        dst.mkdir(parents=True, exist_ok=True)
        with np.load(src / "front_end.npz") as d:
            fe = {k: d[k] for k in d.files}
        if args.valid:
            fe = revalidate(fe, valid, before)
        if args.c1_valid:
            fe = c1.revalidate(fe, c1_valid)
        np.savez_compressed(dst / "front_end.npz", **fe)
        for name in ("truth.npz", "spec.json"):
            link = dst / name
            if not link.exists():
                link.symlink_to((src / name).resolve())
    c2_text = valid if args.valid else "as cached"
    c1_text = c1_valid if args.c1_valid else "as cached"
    print(f"{len(shots)} front ends -> {args.dst}  (C2 valid: {c2_text}; C1 valid: {c1_text})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
