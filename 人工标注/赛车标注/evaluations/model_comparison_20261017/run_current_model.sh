#!/bin/bash
# Current project model (official YOLOX-L ONNX, COCO) on the reviewed, never-trained-on videos,
# on the exact annotation JPGs, with the project's default tiled detection; then the fixed scoring.
set -e
C=人工标注/model_comparison_20261017
for d in 航拍卡车比赛 航拍赛车画面3 航拍赛车画面2; do
  echo "=== $d $(date +%H:%M)"
  .venv/bin/python scripts/detect_frames.py --truth $C/truth_copies/${d}_truth_for_eval.csv \
    --frames-dir 人工标注/$d/frames --from-jpg --weights models/yolox_l/yolox_l.onnx \
    --out-dir $C/current_yolox_l/$d 2>&1 | grep -v "^  frame"
  .venv/bin/python scripts/eval_detector_matrix.py --truth $C/truth_copies/${d}_truth_for_eval.csv \
    --run-dir $C/current_yolox_l/$d --frames-dir 人工标注/$d/frames | head -5
done
echo "CURRENT MODEL DONE $(date +%H:%M)"
