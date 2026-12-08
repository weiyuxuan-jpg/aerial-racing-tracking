"""Collect scripts/eval_tile_merge.py results into one table (one row per video, model, merge and
setting; nothing pooled), and check the "nms" rows against the earlier, unchanged evaluations.

    python scripts/summarise_tile_merge.py 人工标注/赛车标注/training_runs/20261017_tile_merge

Expects <root>/<video>/<model>/tile_merge.csv. Writes <root>/summary.csv and
<root>/reference_check.csv: for each run with an earlier evaluation, whether the earlier
detections.csv is reproduced box for box by the new run's default merge, the earlier main-setting
metrics next to the new "nms" ones, and the earlier post-processing variant
(eval_detections.py --suppress-contained 0.8) next to the new "contained" merge.
"""

from __future__ import annotations

import sys

import pandas as pd

from aerialrace import runinfo
from aerialrace.config import resolve

FT = "人工标注/赛车标注/training_runs/20261017_yolox_finetune"
EV = "人工标注/赛车标注/evaluations/detector_eval_20261016"
# (video folder, model folder) -> (kind, earlier run dir or None, row key in the supplement table)
RUNS = {
    ("shot01", "yolox_s"): ("COCO", f"{EV}/shot01/yolox_s", None),
    ("shot01", "yolox_l"): ("COCO", f"{EV}/shot01/yolox_l", None),
    ("shot01", "ft_s_final"): ("final, unseen video", None, None),
    ("shot01", "ft_l_final"): ("final, unseen video", None, None),
    ("overtaking", "yolox_s"): ("COCO", f"{FT}/baseline/overtaking/yolox_s", "baseline"),
    ("overtaking", "yolox_l"): ("COCO", f"{FT}/baseline/overtaking/yolox_l", "baseline"),
    ("overtaking", "ft_s_fold1"): (
        "fold1, held out",
        f"{FT}/yolox_s/fold1/val_overtaking",
        "fine-tuned fold1",
    ),
    ("overtaking", "ft_l_fold1"): (
        "fold1, held out",
        f"{FT}/yolox_l/fold1/val_overtaking",
        "fine-tuned fold1",
    ),
    ("overtaking", "ft_s_final"): (
        "final, in-sample",
        f"{FT}/yolox_s/final/insample_overtaking",
        "final (in-sample)",
    ),
    ("overtaking", "ft_l_final"): ("final, in-sample", None, None),
    ("single_lap", "yolox_s"): ("COCO", f"{FT}/baseline/single_lap/yolox_s", "baseline"),
    ("single_lap", "yolox_l"): ("COCO", f"{FT}/baseline/single_lap/yolox_l", "baseline"),
    ("single_lap", "ft_s_fold2"): (
        "fold2, held out",
        f"{FT}/yolox_s/fold2/val_single_lap",
        "fine-tuned fold2",
    ),
    ("single_lap", "ft_l_fold2"): (
        "fold2, held out",
        f"{FT}/yolox_l/fold2/val_single_lap",
        "fine-tuned fold2",
    ),
    ("single_lap", "ft_s_final"): (
        "final, in-sample",
        f"{FT}/yolox_s/final/insample_single_lap",
        "final (in-sample)",
    ),
    ("single_lap", "ft_l_final"): ("final, in-sample", None, None),
}
ARCH = {"s": "yolox_s", "l": "yolox_l"}
COLS = ["frame", "x", "y", "w", "h", "score", "label", "source"]
MAIN = ["precision", "recall", "f1", "ap", "true_positives", "misses", "false_boxes"]


@runinfo.recorded
def main() -> int:
    root = resolve(sys.argv[1])
    runinfo.configure(roots=[root])
    sup = pd.read_csv(resolve(FT) / "supplement_contained_suppression.csv")
    tables, checks = [], []
    for (video, model), (kind, old, sup_kind) in RUNS.items():
        run = root / video / model
        if not (run / "tile_merge.csv").exists():
            print(f"missing: {run / 'tile_merge.csv'}")
            continue
        t = pd.read_csv(run / "tile_merge.csv")
        t.insert(0, "kind", kind)
        t.insert(0, "run", model)
        t["video"] = video
        tables.append(t)
        if old is None:
            continue
        new_main = t[(t["merge"] == "nms") & (t.setting == "car")].iloc[0]
        old_main = pd.read_csv(resolve(old) / "metrics.csv").query("setting == 'car'").iloc[0]
        a = pd.read_csv(run / "detections.csv")[COLS]
        b = pd.read_csv(resolve(old) / "detections.csv")[COLS]
        row = {
            "video": video,
            "run": model,
            "earlier": old,
            "detections_identical": bool(len(a) == len(b) and a.equals(b)),
            "earlier_boxes": len(b),
            "new_boxes": len(a),
        }
        for k in MAIN:
            row[f"earlier_{k}"] = old_main[k]
            row[f"new_{k}"] = new_main[k]
        row["main_metrics_identical"] = all(
            abs(float(old_main[k]) - float(new_main[k])) < 1e-9 for k in MAIN
        )
        if sup_kind:
            arch = ARCH[model.split("_")[1]] if model.startswith("ft_") else model
            s = sup[(sup.video == video) & (sup.model == arch) & (sup.kind == sup_kind)]
            c = t[(t["merge"] == "contained") & (t.setting == "car")].iloc[0]
            if len(s):
                s = s.iloc[0]
                row["earlier_postproc_precision"] = s.precision_variant
                row["new_contained_precision"] = c.precision
                row["earlier_postproc_recall"] = s.recall_variant
                row["new_contained_recall"] = c.recall
                row["postproc_identical"] = bool(
                    abs(s.precision_variant - c.precision) < 1e-9
                    and abs(s.recall_variant - c.recall) < 1e-9
                    and int(s.fp_variant) == int(c.false_boxes)
                )
        checks.append(row)
    df = pd.concat(tables, ignore_index=True)
    first = ["video", "model", "run", "kind", "merge", "setting"]
    df = df[first + [c for c in df.columns if c not in first]]
    df.to_csv(root / "summary.csv", index=False)
    ck = pd.DataFrame(checks)
    ck.to_csv(root / "reference_check.csv", index=False)
    show = ["video", "run", "detections_identical", "main_metrics_identical", "postproc_identical"]
    print(ck[[c for c in show if c in ck]].to_string(index=False))
    print(f"{len(df)} rows -> {root / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
