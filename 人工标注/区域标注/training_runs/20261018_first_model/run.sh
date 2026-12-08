#!/bin/bash
# First scene-region model, 2026-10-18. Run from the project root.
# Split: 人工标注/region_segmentation/splits_proposal.yaml (confirmed by the user on 2026-10-18):
#   train single_lap, overtaking, truck (18 reviewed frames); val hua2 (6); test shot01 + hua3 (14).
# The validation video picks the best checkpoint; the test videos are used once, at the end.
set -e
RUN=人工标注/region_segmentation/training_runs/20261018_first_model
ROOT=人工标注/region_segmentation
step=${1:-all}
if [ "$step" = all ] || [ "$step" = train ]; then
  .venv-train/bin/python -u -W ignore scripts/train_region_seg.py --split $ROOT/splits_proposal.yaml \
    --out-dir $RUN/model --iters 2000 --batch 8 --lr 1e-3 --device mps --seed 0 --eval-every 250
fi
if [ "$step" = all ] || [ "$step" = eval ]; then
  truth_of() { case $1 in
    hua2) echo "人工标注/航拍赛车画面2/boxes_ai_draft.csv 素材/航拍赛车画面2.mp4" ;;
    hua3) echo "人工标注/航拍赛车画面3/boxes_ai_draft.csv 素材/航拍赛车画面3.mp4" ;;
    shot01) echo "人工标注/最初两个示例/shot01/car_boxes_draft.csv data/raw/shot01_aerial.mp4" ;;
    *) echo "" ;;
  esac; }
  for v in hua2 shot01 hua3 single_lap overtaking truck; do
    set -- $(truth_of $v)
    .venv/bin/python scripts/segment_regions.py --backend onnx --model $RUN/model/model.onnx \
      --frames-dir $ROOT/$v/frames --out-dir $RUN/predictions/$v ${1:+--truth $1 --video-name $2} > $RUN/predictions_$v.log
    .venv/bin/python scripts/eval_regions.py --pred-dir $RUN/predictions/$v --video $v \
      --out-dir $RUN/eval/$v ${1:+--truth-boxes $1 --video-name $2} > $RUN/eval_$v.log
    echo "evaluated $v"
  done
fi
