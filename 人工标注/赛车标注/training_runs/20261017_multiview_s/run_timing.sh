#!/bin/bash
# Clean timing, run only when nothing else is using the machine: every annotation JPG of hua2 (4K)
# and truck (1080p) (detect_frames.py reads all JPGs in --frames-dir; the 6-frame truth subset only
# feeds its checks), same tiling as every evaluation (640 px tiles, 25 % overlap, + full frame),
# OpenCV DNN on CPU.
# All YOLOX-S models share one graph, so the official S and one fine-tuned S bracket them all.
set -e
RUN=人工标注/training_runs/20261017_multiview_s
source $RUN/eval_lib.sh
mkdir -p $RUN/timing
for v in hua2 truck; do
  .venv/bin/python - "$(truth_of $v)" "$RUN/timing/truth_$v.csv" <<'PY'
import sys
import pandas as pd
t = pd.read_csv(sys.argv[1], encoding="utf-8-sig")
keep = sorted(t.frame.unique())[:6]
t[t.frame.isin(keep)].to_csv(sys.argv[2], index=False)
PY
  for m in "official_s models/yolox_s/yolox_s.onnx" "multiview_final_s $RUN/runs/final/model.onnx" \
           "official_l models/yolox_l/yolox_l.onnx"; do
    set -- $m
    echo "=== $v $1 $(date +%H:%M:%S)"
    .venv/bin/python scripts/detect_frames.py --truth $RUN/timing/truth_$v.csv \
      --frames-dir $(frames_of $v) --from-jpg --weights $2 --out-dir $RUN/timing/$v/$1 --force \
      2>&1 | grep -v "^  frame"
  done
done
.venv/bin/python - <<'PY'
import json
from pathlib import Path
rows = []
for f in sorted(Path("人工标注/training_runs/20261017_multiview_s/timing").glob("*/*/run.json")):
    r = json.loads(f.read_text(encoding="utf-8"))
    rows.append(f"{f.parent.parent.name:6s} {f.parent.name:18s} median {r.get('seconds_per_frame_median')} s/frame")
print("\n".join(rows))
PY
