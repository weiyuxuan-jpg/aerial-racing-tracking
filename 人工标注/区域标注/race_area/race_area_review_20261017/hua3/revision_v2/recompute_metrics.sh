#!/bin/bash
# Provisional zone metrics for hua3, before (v1, backed-up config) and after (v2) the revision.
# Same detections, truth, score 0.3 and IoU 0.5 as before; nothing is re-detected or deleted.
set -e
V=人工标注/race_area_review_20261017/hua3/revision_v2
M=$V/metrics
mkdir -p $M/heldout_s
VID=素材/航拍赛车画面3.mp4
cfg() { [ "$1" = v1 ] && echo $V/hua3_candidate_v1_before_revision.yaml || echo configs/race_areas/candidates/hua3_candidate.yaml; }  # bash 3.2
L_T=人工标注/model_comparison_20261017/truth_copies/航拍赛车画面3_truth_for_eval.csv
L_P=人工标注/model_comparison_20261017/current_yolox_l/航拍赛车画面3/detections.csv
S_T=人工标注/training_runs/20261017_multiview_s/truth/航拍赛车画面3_truth_for_eval.csv
for ver in v1 v2; do
  .venv/bin/python scripts/eval_zones.py --truth $L_T --pred $L_P --video $VID --race-area $(cfg $ver) \
    --classes car,truck,bus,motorcycle --nms-iou 0.5 --out $M/yolox_l_vehicle_$ver.json > /dev/null
  .venv/bin/python scripts/eval_zones.py --truth $L_T --pred $L_P --video $VID --race-area $(cfg $ver) \
    --classes car --out $M/yolox_l_car_$ver.json > /dev/null
  for m in official_yolox_s prev_final_s mv_lovo_hua3 mv_venue_ims_out; do
    .venv/bin/python scripts/eval_zones.py --truth $S_T \
      --pred 人工标注/training_runs/20261017_multiview_s/eval/hua3/$m/detections.csv --video $VID \
      --race-area $(cfg $ver) --classes car --out $M/heldout_s/${m}_car_$ver.json > /dev/null
  done
done
echo "metrics written to $M"
