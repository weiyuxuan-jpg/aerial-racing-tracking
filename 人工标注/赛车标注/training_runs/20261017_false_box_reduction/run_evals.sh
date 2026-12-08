#!/bin/bash
# Detection runs of this experiment, one at a time on the CPU (run from anywhere).
#  1) variant 1: each 2026-10-17 multi-view model on its held-out video again, now with
#     --save-raw; the nms output must equal the earlier detections.csv; the "contained" merge is
#     re-made offline (eval_tile_merge.py) and scored with eval_detector_matrix.py.
#  2) variant 3: each inner model on its inner validation video(s), raw boxes saved (waits for
#     each training run). Thresholds are chosen afterwards by select_thresholds.py.
cd "$(dirname "$0")/../../.."
source 人工标注/training_runs/20261017_false_box_reduction/lib.sh
contained_row() {  # video multi-view-eval-name run-name
  local v=$1 name=$2 r=$3 d=$OUT/v1_contained/$1/$2
  detect_raw $v $MV/runs/$r/model.onnx $d
  if cmp -s $d/detections.csv $MV/eval/$v/$name/detections.csv; then
    echo "  same detections as $MV/eval/$v/$name"
  else
    echo "  DIFFERENT detections from $MV/eval/$v/$name"
  fi
  [ -f $d/tile_merge.csv ] || .venv/bin/python scripts/eval_tile_merge.py --truth $(truth_of $v) \
      --run-dir $d --merges nms,contained | tail -3
  .venv/bin/python - "$d" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
meta = json.loads((d / "run.json").read_text(encoding="utf-8"))
meta["inference"]["tile_merge"] = "contained"
meta["inference"]["merge"] += "; then contained 0.8 (re-merged offline from raw_boxes.csv by eval_tile_merge.py)"
(d / "merge_contained" / "run.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), "utf-8")
PY
  matrix $v $d/merge_contained
}
contained_row shot01 mv_lovo_shot01 lovo_shot01
contained_row shot01 mv_venue_ims_out venue_ims_out
contained_row single_lap mv_lovo_single_lap lovo_single_lap
contained_row overtaking mv_lovo_overtaking lovo_overtaking
contained_row hua2 mv_lovo_hua2 lovo_hua2
contained_row hua2 mv_lovo_hua2_norot lovo_hua2_norot
contained_row hua3 mv_lovo_hua3 lovo_hua3
contained_row hua3 mv_venue_ims_out venue_ims_out
contained_row truck mv_final final
echo "VARIANT 1 DONE $(date +%H:%M)"

inner() {  # run-name video...
  local name=$1; shift
  until [ -f $OUT/inner_runs/$name/model.onnx ] && grep -q onnx_sha256 $OUT/inner_runs/$name/train_config.json 2>/dev/null; do sleep 30; done
  for v in "$@"; do
    local d=$OUT/inner_eval/$v/$name
    detect_raw $v $OUT/inner_runs/$name/model.onnx $d
    [ -f $d/tile_merge.csv ] || .venv/bin/python scripts/eval_tile_merge.py --truth $(truth_of $v) \
        --run-dir $d --merges nms,contained | tail -3
  done
}
inner l2o_shot01_single_lap shot01 single_lap
inner l2o_shot01_overtaking shot01 overtaking
inner l2o_shot01_hua2 shot01 hua2
inner l2o_single_lap_overtaking single_lap overtaking
inner l2o_single_lap_hua2 single_lap hua2
inner l2o_single_lap_hua3 single_lap hua3
inner l2o_overtaking_hua2 overtaking hua2
inner l2o_overtaking_hua3 overtaking hua3
inner l2o_hua2_hua3 hua2 hua3
inner l3o_single_lap single_lap
inner l3o_overtaking overtaking
inner l3o_hua2 hua2
echo "INNER EVALS DONE $(date +%H:%M)"
