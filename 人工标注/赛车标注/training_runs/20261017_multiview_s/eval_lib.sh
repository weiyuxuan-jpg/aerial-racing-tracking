#!/bin/bash
# Shared helpers: detect on the exact annotation JPGs, then the fixed scoring matrix.
RUN=人工标注/training_runs/20261017_multiview_s
A=人工标注
truth_of() {  # video -> reviewed truth table (copies add an annotator column / empty frames only)
  case $1 in
    shot01) echo $A/最初两个示例/shot01/car_boxes_draft.csv ;;
    single_lap|overtaking) echo $A/new_video_annotations_20261016/$1/boxes_ai_draft.csv ;;
    hua2) echo $RUN/truth/航拍赛车画面2_truth_for_eval.csv ;;
    hua3) echo $RUN/truth/航拍赛车画面3_truth_for_eval.csv ;;
    truck) echo $RUN/truth/航拍卡车比赛_truth_for_eval.csv ;;
  esac
}
frames_of() {
  case $1 in
    shot01) echo $A/最初两个示例/shot01/frames ;;
    single_lap|overtaking) echo $A/new_video_annotations_20261016/$1/frames ;;
    hua2) echo $A/航拍赛车画面2/frames ;; hua3) echo $A/航拍赛车画面3/frames ;; truck) echo $A/航拍卡车比赛/frames ;;
  esac
}
evaluate() {  # video model-name weights
  local v=$1 name=$2 w=$3 out=$RUN/eval/$1/$2
  [ -f $out/review_vehicle/causes.json ] && { echo "skip $v $name (done)"; return; }
  echo "=== $v / $name $(date +%H:%M)"
  [ -f $out/detections.csv ] || .venv/bin/python scripts/detect_frames.py --truth $(truth_of $v) \
      --frames-dir $(frames_of $v) --from-jpg --weights $w --out-dir $out 2>&1 | grep -v "^  frame"
  .venv/bin/python scripts/eval_detector_matrix.py --truth $(truth_of $v) --run-dir $out \
      --frames-dir $(frames_of $v) > $out/matrix_stdout.txt 2>&1 && sed -n 2p $out/matrix_stdout.txt
}
