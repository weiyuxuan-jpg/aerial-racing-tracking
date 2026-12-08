"""Baseline vs fine-tuned detector on each validation video, side by side (never pooled).

    python scripts/compare_finetune.py 人工标注/赛车标注/training_runs/<run>

Reads <run>/data_manifest.json, the baseline scores <run>/baseline/<video>/<model>/metrics.csv
and the fine-tuned scores <run>/<model>/<fold>/val_<video>/metrics.csv (all written by
scripts/eval_detector_matrix.py with the same truth table, classes, IoU rule and thresholds), and
writes <run>/comparison.csv and <run>/comparison.md. A fine-tuned row is only shown for a video
the fold did not train on; the "final" model has no held-out video and is not scored here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from aerialrace import runinfo

COLS = ["precision", "recall", "f1", "ap", "true_positives", "misses", "false_boxes",
        "matched_iou_mean", "matched_iou_median", "true_boxes", "frames_scored"]  # fmt: skip


@runinfo.recorded
def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    run = Path(sys.argv[1])
    runinfo.configure(roots=[run.absolute()])
    man = json.loads((run / "data_manifest.json").read_text(encoding="utf-8"))
    rows = []
    for fold in man["folds"]:
        for video in fold["val"]:
            for mdir in sorted(
                p for p in run.iterdir() if p.is_dir() and p.name.startswith("yolox")
            ):
                model = mdir.name
                base = run / "baseline" / video / model / "metrics.csv"
                tuned = mdir / fold["fold"] / f"val_{video}" / "metrics.csv"
                for kind, path in (("baseline", base), ("fine-tuned", tuned)):
                    if not path.exists():
                        continue
                    m = pd.read_csv(path)
                    trained = "+".join(fold["train"]) if kind != "baseline" else "COCO only"
                    for _, r in m.iterrows():
                        rows.append(
                            {"video": video, "model": model, "fold": fold["fold"],
                             "train_videos": trained, "kind": kind, "setting": r.setting}
                            | {c: r[c] for c in COLS}
                        )  # fmt: skip
    if not rows:
        print("nothing to compare yet")
        return 1
    df = pd.DataFrame(rows)
    df.to_csv(run / "comparison.csv", index=False)
    head = (
        "| video | model | kind (training data) | setting | P | R | F1 | AP | TP | FN | FP | IoU |"
    )
    lines = [head, "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (v, mo), g in df.groupby(["video", "model"], sort=False):
        for _, r in g[g.setting.isin(["car", "car@0.1", "car@0.5", "vehicle"])].iterrows():
            iou = "-" if pd.isna(r.matched_iou_mean) else f"{r.matched_iou_mean:.2f}"
            lines.append(
                f"| {v} | {mo} | {r.kind} ({r.train_videos}) | {r.setting} | {r.precision:.3f} | "
                f"{r.recall:.3f} | {r.f1:.3f} | {r.ap:.3f} | {r.true_positives} | {r.misses} | "
                f"{r.false_boxes} | {iou} |"
            )
    (run / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
