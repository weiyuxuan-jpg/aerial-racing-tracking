#!/bin/bash
# Official YOLOX-S and last time's final fine-tuned YOLOX-S on videos they never trained on.
cd "$(dirname "$0")/../../.." && source 人工标注/training_runs/20261017_multiview_s/eval_lib.sh
for v in truck hua3 shot01 hua2; do
  evaluate $v official_yolox_s models/yolox_s/yolox_s.onnx
  evaluate $v prev_final_s models/finetuned_racing/20261017/yolox_s_racecar_final.onnx
done
echo "REFERENCE DONE $(date +%H:%M)"
