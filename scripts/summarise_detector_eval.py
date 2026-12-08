"""Collect per-video detector results into one table: one row per video x model x setting.

    python scripts/summarise_detector_eval.py 人工标注/赛车标注/evaluations/detector_eval_<date>

Reads every metrics.csv under <dir> (e.g. <video>/<model>/ or <video>/<model>/<variant>/) and the
review_{car,vehicle}/causes.json next to it (written by scripts/eval_detector_matrix.py), and
writes <dir>/summary.csv and <dir>/causes_summary.csv with a ``run`` column (the folder).
Videos are never pooled: there is no total row. ``precision_without_static`` drops the false
boxes that recur at a fixed ground position (most likely parked road cars, which the reference
does not label as race cars); it is a diagnostic, not a metric.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from aerialrace import runinfo


@runinfo.recorded
def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    root = Path(sys.argv[1])
    runinfo.configure(roots=[root.absolute()])
    rows, causes = [], []
    for m in sorted(root.rglob("metrics.csv")):
        df = pd.read_csv(m)
        df.insert(0, "run", m.parent.relative_to(root).as_posix())
        for name in ("car", "vehicle"):
            c = m.parent / f"review_{name}" / "causes.json"
            if not c.exists():
                continue
            cj = json.loads(c.read_text(encoding="utf-8"))
            static = int(cj["false_causes"].get("static", 0))
            sel = df.setting == name
            tp, fp = df.loc[sel, "true_positives"], df.loc[sel, "false_boxes"]
            df.loc[sel, "static_false_boxes"] = static
            df.loc[sel, "precision_without_static"] = (tp / (tp + fp - static)).round(3)
            causes.append(
                {
                    "run": df.run.iloc[0],
                    "video": df.video.iloc[0],
                    "model": df.model.iloc[0],
                    "setting": name,
                }
                | {f"miss_{k}": v for k, v in cj["miss_causes"].items()}
                | {f"false_{k}": v for k, v in cj["false_causes"].items()}
            )
        rows.append(df)
    if not rows:
        print(f"no metrics.csv under {root}")
        return 1
    pd.concat(rows).to_csv(root / "summary.csv", index=False)
    pd.DataFrame(causes).fillna(0).to_csv(root / "causes_summary.csv", index=False)
    print(f"{root / 'summary.csv'} and {root / 'causes_summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
