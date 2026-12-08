"""Per held-out video: the 2026-10-17 multi-view row vs each false-box variant. Run from the
project root after run_evals.sh and select_thresholds.py:

    .venv/bin/python 人工标注/training_runs/20261017_false_box_reduction/summarise.py

Every row is scored by eval_detector_matrix.py on the same annotation JPGs and truth tables as
20261017_multiview_s (car class, IoU 0.5, centre rule for small cars). Videos are never pooled.

  baseline     the 2026-10-17 row: tile_merge nms, threshold 0.3 (20261017_multiview_s/eval/)
  V1           tile_merge contained (0.8), threshold 0.3; same model run, merged from raw boxes
  V3           tile_merge nms, threshold chosen by inner cross-validation (select_thresholds.py)
  V1+V3        supplement: contained, with the threshold chosen by inner CV on contained runs
  V2           not trained: background crops could not be confirmed without the user (see
               background_candidates.csv)

Writes per_video_comparison.csv and per_video_comparison.md.
"""

import json
import sys
from pathlib import Path

import pandas as pd

OUT = Path("人工标注/training_runs/20261017_false_box_reduction")
MV = Path("人工标注/training_runs/20261017_multiview_s")
ROWS = [  # video, 2026-10-17 eval folder, outer fold, trained on
    ("shot01", "mv_lovo_shot01", "lovo_shot01", "single_lap+overtaking+hua2+hua3"),
    ("shot01", "mv_venue_ims_out", "venue_ims_out", "single_lap+overtaking+hua2"),
    ("single_lap", "mv_lovo_single_lap", "lovo_single_lap", "shot01+overtaking+hua2+hua3"),
    ("overtaking", "mv_lovo_overtaking", "lovo_overtaking", "shot01+single_lap+hua2+hua3"),
    ("hua2", "mv_lovo_hua2", "lovo_hua2", "shot01+single_lap+overtaking+hua3"),
    ("hua2", "mv_lovo_hua2_norot", None, "same as lovo_hua2, no rotation"),
    ("hua3", "mv_lovo_hua3", "lovo_hua3", "shot01+single_lap+overtaking+hua2"),
    ("hua3", "mv_venue_ims_out", "venue_ims_out", "single_lap+overtaking+hua2"),
    ("truck", "mv_final", "final", "all five race-car videos"),
]
KEYS = ["precision", "recall", "f1", "ap", "true_boxes", "true_positives", "misses",
        "false_boxes", "matched_iou_mean"]  # fmt: skip
DELTA = ["precision", "recall", "f1", "ap", "misses", "false_boxes", "duplicates"]


def read(d: Path) -> dict | None:
    if not (d / "review_car" / "causes.json").exists():
        return None
    e = json.loads((d / "eval_car.json").read_text(encoding="utf-8"))
    c = json.loads((d / "review_car" / "causes.json").read_text(encoding="utf-8"))
    v = json.loads((d / "eval_vehicle.json").read_text(encoding="utf-8"))
    row = {k: e[k] for k in KEYS} | {"threshold": e["score_threshold"]}
    row["duplicates"] = c["false_causes"].get("duplicate", 0)
    row["false_background"] = c["false_causes"].get("background", 0)
    row["vehicle_f1"], row["vehicle_ap"] = v["f1"], v["ap"]
    return row


def main() -> int:
    thr = pd.read_csv(OUT / "thresholds.csv") if (OUT / "thresholds.csv").exists() else None
    curves = OUT / "heldout_threshold_curves.csv"
    held = pd.read_csv(curves) if curves.exists() else None
    out = []
    for video, name, fold, trained in ROWS:
        variants = {
            "baseline": MV / "eval" / video / name,
            "V1 contained": OUT / "v1_contained" / video / name / "merge_contained",
            "V3 inner-CV threshold": OUT / "v3_threshold" / video / name,
            "V1+V3 (supplement)": OUT / "v13_contained_threshold" / video / name,
        }
        base = None
        for label, d in variants.items():
            r = read(d)
            row = {"video": video, "model": name, "outer_fold": fold, "trained_on": trained,
                   "variant": label}  # fmt: skip
            if r is None:
                why = "no inner models (control run)" if fold is None else "not run yet"
                out.append(row | {"status": why})
                continue
            row |= {"status": "ok", "merge": "contained" if "V1" in label else "nms"} | r
            if label == "baseline":
                base = r
            elif base is not None:
                for k in DELTA:
                    row[f"d_{k}"] = round(r[k] - base[k], 3)
            if label.startswith("V1") and (d.parent / "tile_merge.csv").exists():
                tm = pd.read_csv(d.parent / "tile_merge.csv")
                m = tm[(tm["merge"] == "contained") & (tm["setting"] == "car")].iloc[0]
                row["hits_lost_vs_nms_at_0.3"] = int(m.hits_lost_vs_nms)
            if held is not None and fold is not None:
                merge = "contained" if "V1" in label else "nms"
                h = held[(held.model == name) & (held.video == video) & (held["merge"] == merge)]
                if len(h):
                    best = h.loc[h.f1.idxmax()]
                    row["heldout_best_threshold_for_reading_only"] = best.threshold
                    row["heldout_best_f1_for_reading_only"] = round(best.f1, 3)
            out.append(row)
    df = pd.DataFrame(out)
    df.to_csv(OUT / "per_video_comparison.csv", index=False)

    head = ("| video | model | variant | thr | P | R | F1 | AP | FN | FP | dup | IoU | "
            "ΔP | ΔR | ΔF1 | ΔAP | ΔFP |")  # fmt: skip
    lines = [head, "|---" * 17 + "|"]
    for _, r in df.iterrows():
        if r.status != "ok":
            lines.append(f"| {r.video} | {r.model} | {r.variant} | {r.status} |" + " |" * 13)
            continue
        d = [r.get(f"d_{k}") for k in ("precision", "recall", "f1", "ap", "false_boxes")]
        d = [
            "" if pd.isna(x) else f"{x:+.3f}" if i < 4 else f"{int(x):+d}" for i, x in enumerate(d)
        ]
        lines.append(
            f"| {r.video} | {r.model} | {r.variant} | {r.threshold:.2f} | {r.precision} | "
            f"{r.recall} | {r.f1} | {r.ap} | {int(r.misses)} | {int(r.false_boxes)} | "
            f"{int(r.duplicates)} | "
            f"{r.matched_iou_mean} | " + " | ".join(d) + " |"
        )
    if thr is not None:
        lines += ["", "| outer fold | merge | inner videos | chosen threshold | inner mean F1 "
                  "(chosen / 0.3) |", "|---|---|---|---|---|"]  # fmt: skip
        for _, t in thr.iterrows():
            lines.append(
                f"| {t.outer_fold} | {t.merge} | {t.inner_videos} | {t.chosen_threshold:.2f} | "
                f"{t['inner_mean_f1_at_chosen']} / {t['inner_mean_f1_at_0.3']} |"
            )
    (OUT / "per_video_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
