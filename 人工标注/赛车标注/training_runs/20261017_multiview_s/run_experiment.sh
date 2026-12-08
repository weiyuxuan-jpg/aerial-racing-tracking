#!/bin/bash
# Multi-view YOLOX-S fine-tuning, 2026-10-17. Run from the project root.
# 1) manifest + video-level splits; 2) one training run per split (MPS, seed 0, 1000 iters,
# rotations on), plus one no-rotation control on the top-down hold-out; ONNX per run.
set -e
RUN=人工标注/training_runs/20261017_multiview_s
A=人工标注
.venv/bin/python scripts/make_finetune_manifest.py --out $RUN/data_manifest.json \
  --video shot01=$A/最初两个示例/shot01 --table shot01=$A/最初两个示例/shot01/car_boxes_draft.csv \
  --video single_lap=$A/new_video_annotations_20261016/single_lap \
  --video overtaking=$A/new_video_annotations_20261016/overtaking \
  --video hua2=$A/航拍赛车画面2 --video hua3=$A/航拍赛车画面3 --video truck=$A/航拍卡车比赛 \
  --group shot01=IMS --group hua3=IMS \
  --split "lovo_shot01:train=single_lap,overtaking,hua2,hua3:val=shot01" \
  --split "lovo_single_lap:train=shot01,overtaking,hua2,hua3:val=single_lap" \
  --split "lovo_overtaking:train=shot01,single_lap,hua2,hua3:val=overtaking" \
  --split "lovo_hua2:train=shot01,single_lap,overtaking,hua3:val=hua2" \
  --split "lovo_hua3:train=shot01,single_lap,overtaking,hua2:val=hua3" \
  --split "venue_ims_out:train=single_lap,overtaking,hua2:val=shot01,hua3" \
  --split "final:train=shot01,single_lap,overtaking,hua2,hua3:val=truck"
train() {  # name split extra-args...
  local name=$1 split=$2; shift 2
  [ -f $RUN/runs/$name/model_final.pth ] && { echo "skip $name (done)"; return; }
  echo "=== train $name ($split) $(date +%H:%M)"
  .venv-train/bin/python -W ignore scripts/finetune_yolox.py --manifest $RUN/data_manifest.json \
    --fold $split --model yolox_s --weights models/yolox_s/yolox_s.pth \
    --out-dir $RUN/runs/$name --onnx-out $RUN/runs/$name/model.onnx \
    --iters 1000 --device mps --seed 0 "$@" 2>&1 | grep -v "^ *$"
}
ROT="--rot90 0.5 --rotate-deg 15 --rotate-p 0.5"
for s in lovo_hua2 lovo_single_lap lovo_overtaking lovo_shot01 lovo_hua3 venue_ims_out final; do
  train $s $s $ROT
done
train lovo_hua2_norot lovo_hua2
echo "TRAINING DONE $(date +%H:%M)"
