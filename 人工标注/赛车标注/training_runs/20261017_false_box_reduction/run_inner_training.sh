#!/bin/bash
# Inner cross-validation models for choosing the score threshold (variant 3), 2026-10-17.
# Run from the project root. Same recipe as 20261017_multiview_s/run_experiment.sh (YOLOX-S,
# official COCO weights, MPS, seed 0, 1000 iters, rotations on); only the training videos differ.
#   l2o_<a>_<b>: leaves out a and b (trains on the other three race videos). For outer fold
#     lovo_a it is the inner model validated on b, and for lovo_b the one validated on a.
#     l2o_shot01_hua3 trains on exactly the videos of venue_ims_out, so that model is reused.
#   l3o_<v>: inner models of venue_ims_out (shot01 and hua3 out) validated on v.
set -e
cd "$(dirname "$0")/../../.."
source 人工标注/training_runs/20261017_false_box_reduction/lib.sh
A=人工标注
SL=single_lap OV=overtaking H2=hua2 H3=hua3 S1=shot01
.venv/bin/python scripts/make_finetune_manifest.py --out $OUT/inner_manifest.json \
  --video shot01=$A/最初两个示例/shot01 --table shot01=$A/最初两个示例/shot01/car_boxes_draft.csv \
  --video single_lap=$A/new_video_annotations_20261016/single_lap \
  --video overtaking=$A/new_video_annotations_20261016/overtaking \
  --video hua2=$A/航拍赛车画面2 --video hua3=$A/航拍赛车画面3 --video truck=$A/航拍卡车比赛 \
  --group shot01=IMS --group hua3=IMS \
  --split "l2o_shot01_single_lap:train=$OV,$H2,$H3:val=$S1,$SL" \
  --split "l2o_shot01_overtaking:train=$SL,$H2,$H3:val=$S1,$OV" \
  --split "l2o_shot01_hua2:train=$SL,$OV,$H3:val=$S1,$H2" \
  --split "l2o_single_lap_overtaking:train=$S1,$H2,$H3:val=$SL,$OV" \
  --split "l2o_single_lap_hua2:train=$S1,$OV,$H3:val=$SL,$H2" \
  --split "l2o_single_lap_hua3:train=$S1,$OV,$H2:val=$SL,$H3" \
  --split "l2o_overtaking_hua2:train=$S1,$SL,$H3:val=$OV,$H2" \
  --split "l2o_overtaking_hua3:train=$S1,$SL,$H2:val=$OV,$H3" \
  --split "l2o_hua2_hua3:train=$S1,$SL,$OV:val=$H2,$H3" \
  --split "l3o_single_lap:train=$OV,$H2:val=$SL" \
  --split "l3o_overtaking:train=$SL,$H2:val=$OV" \
  --split "l3o_hua2:train=$SL,$OV:val=$H2"
train() {  # split
  local name=$1
  [ -f $OUT/inner_runs/$name/model.onnx ] && { echo "skip $name (done)"; return; }
  echo "=== train $name $(date +%H:%M)"
  .venv-train/bin/python -W ignore scripts/finetune_yolox.py --manifest $OUT/inner_manifest.json \
    --fold $name --model yolox_s --weights models/yolox_s/yolox_s.pth \
    --out-dir $OUT/inner_runs/$name --onnx-out $OUT/inner_runs/$name/model.onnx \
    --iters 1000 --device mps --seed 0 --rot90 0.5 --rotate-deg 15 --rotate-p 0.5 2>&1 | grep -v "^ *$"
}
for s in l2o_shot01_single_lap l2o_shot01_overtaking l2o_shot01_hua2 l2o_single_lap_overtaking \
         l2o_single_lap_hua2 l2o_single_lap_hua3 l2o_overtaking_hua2 l2o_overtaking_hua3 \
         l2o_hua2_hua3 l3o_single_lap l3o_overtaking l3o_hua2; do
  train $s
done
echo "INNER TRAINING DONE $(date +%H:%M)"
