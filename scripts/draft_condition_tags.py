"""Suggest each shot's condition tags from its registration (task E-1), for a person to confirm.

    python scripts/draft_condition_tags.py [--shot NAME ... | --split dev|test|all]

Reads compare_registration.py's outputs/rq1/<shot>[_masked]/ (per_frame.csv, homographies.npz:
run it first) and writes outputs/condition_tags/{measures.csv, suggested.yaml}: pan speed of the
frame centre over the ground, zoom rate, frame -> keyframe inliers, frame-to-frame residual,
overlay mask, and the tags they suggest (``evaluation.strata``; occlusion is never suggested).
Nothing is written into configs/splits.yaml: copy a shot's tags there as ``conditions: [...]``
with ``conditions_status: confirmed`` once you agree; only confirmed tags stratify results.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
import yaml

from aerialrace import runinfo
from aerialrace.config import load_config, resolve
from aerialrace.evaluation.strata import measured_conditions
from aerialrace.shots import load_shots, shot_mask, shot_segments
from aerialrace.video import probe


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--shot", nargs="+", default=None)
    ap.add_argument("--split", choices=("dev", "test", "all"), default="all")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = resolve(cfg["paths"]["outputs"]) / "condition_tags"
    runinfo.configure(cfg, roots=[out], config_path=args.config, args=args)
    reg = load_shots()
    shots = [reg.shots[n] for n in args.shot] if args.shot else reg.select(args.split)
    rows, suggested = [], {}
    for s in shots:
        info = probe(resolve(s.video))
        size = (info.width, info.height)
        mask = shot_mask(s, size)
        segs = shot_segments(s, info.frame_count)
        tag = s.name + ("_seg0" if len(segs) > 1 else "") + ("_masked" if mask is not None else "")
        folder = resolve(cfg["paths"]["outputs"]) / "rq1" / tag
        if not (folder / "homographies.npz").exists():
            print(f"{s.name}: no {folder}; run scripts/compare_registration.py --shot {s.name}")
            continue
        for f in ("per_frame.csv", "homographies.npz"):
            runinfo.note_input(folder / f)
        with np.load(folder / "homographies.npz") as d:
            H = d["H_ref_from_t_C1"]
        m = measured_conditions(
            pd.read_csv(folder / "per_frame.csv"), H, size, info.fps, s.overlay is not None
        )
        rows.append(
            {"shot": s.name, "stratum": s.stratum, **m, "suggested": ";".join(m["suggested"])}
        )
        suggested[s.name] = {"conditions": m["suggested"], "conditions_status": "draft"}
        print(f"{s.name}: {json.dumps(m)}")
    if not rows:
        return 0
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "measures.csv", index=False)
    (out / "suggested.yaml").write_text(
        "# Suggested condition tags (scripts/draft_condition_tags.py): DRAFT, not used until a\n"
        "# person copies them into configs/splits.yaml with conditions_status: confirmed.\n"
        + yaml.safe_dump(suggested, sort_keys=True, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"Outputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
