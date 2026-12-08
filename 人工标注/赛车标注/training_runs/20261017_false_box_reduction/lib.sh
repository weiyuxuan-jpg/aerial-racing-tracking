#!/bin/bash
# Shared helpers (run from the project root). Same protocol as 20261017_multiview_s/eval_lib.sh:
# detect on the exact annotation JPGs (640 px tiles, 25 % overlap, + whole frame, NMS 0.5,
# tile_merge nms), then eval_detector_matrix.py. Here every run also saves its raw boxes.
OUT=人工标注/training_runs/20261017_false_box_reduction
MV=人工标注/training_runs/20261017_multiview_s
A=人工标注
truth_of() {  # video -> the reviewed truth table the multi-view evaluation used
  case $1 in
    shot01) echo $A/最初两个示例/shot01/car_boxes_draft.csv ;;
    single_lap|overtaking) echo $A/new_video_annotations_20261016/$1/boxes_ai_draft.csv ;;
    hua2) echo $MV/truth/航拍赛车画面2_truth_for_eval.csv ;;
    hua3) echo $MV/truth/航拍赛车画面3_truth_for_eval.csv ;;
    truck) echo $MV/truth/航拍卡车比赛_truth_for_eval.csv ;;
  esac
}
frames_of() {
  case $1 in
    shot01) echo $A/最初两个示例/shot01/frames ;;
    single_lap|overtaking) echo $A/new_video_annotations_20261016/$1/frames ;;
    hua2) echo $A/航拍赛车画面2/frames ;; hua3) echo $A/航拍赛车画面3/frames ;; truck) echo $A/航拍卡车比赛/frames ;;
  esac
}
detect_raw() {  # video weights out-dir: nms detections (explicit: the old default) + raw_boxes.csv
  local v=$1 w=$2 out=$3
  [ -f $out/raw_boxes.csv ] && { echo "skip detect $out (done)"; return; }
  echo "=== detect $v -> $out $(date +%H:%M)"
  .venv/bin/python scripts/detect_frames.py --truth $(truth_of $v) --frames-dir $(frames_of $v) \
      --from-jpg --weights $w --out-dir $out --save-raw --tile-merge nms 2>&1 | grep -v "^  frame"
}
matrix() {  # video run-dir [score]: the fixed scoring matrix (+ reviews)
  local v=$1 d=$2 s=${3:-0.3}
  [ -f $d/review_vehicle/causes.json ] && { echo "skip matrix $d (done)"; return; }
  .venv/bin/python scripts/eval_detector_matrix.py --truth $(truth_of $v) --run-dir $d \
      --frames-dir $(frames_of $v) --score $s > $d/matrix_stdout.txt 2>&1 && sed -n 2p $d/matrix_stdout.txt
}
