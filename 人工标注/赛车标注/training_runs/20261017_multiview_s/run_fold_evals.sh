#!/bin/bash
# Each multi-view fold model on the video(s) it did not train on (waits for each training run).
cd "$(dirname "$0")/../../.." && source 人工标注/training_runs/20261017_multiview_s/eval_lib.sh
job() {  # run-name video...
  local name=$1; shift
  until grep -q onnx_sha256 "$RUN/runs/$name/train_config.json" 2>/dev/null; do sleep 30; done
  for v in "$@"; do evaluate $v "mv_${name}" $RUN/runs/$name/model.onnx; done
}
job lovo_hua2 hua2
job lovo_single_lap single_lap
job lovo_overtaking overtaking
job lovo_shot01 shot01
job lovo_hua3 hua3
job venue_ims_out shot01 hua3
job final truck
job lovo_hua2_norot hua2
echo "FOLD EVALS DONE $(date +%H:%M)"
