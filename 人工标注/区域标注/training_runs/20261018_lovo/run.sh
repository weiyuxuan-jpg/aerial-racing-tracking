#!/bin/bash
# Leave-one-video-out (LOVO) runs of the scene-region segmenter, 2026-10-18. Run from the project root.
# Folds: each of the 6 reviewed videos held out alone, plus hua3 + shot01 together (probably IMS).
# Each fold: inner run (fold's training videos minus the inner-validation video; that video
# alone picks the iteration) -> refit on all the fold's training videos to that iteration -> test
# on each held-out video separately. The confirmed split file is not used or changed.
# Two queues run side by side on MPS (about 20% more throughput than one).
set -e
RUN=人工标注/region_segmentation/training_runs/20261018_lovo
PY=.venv/bin/python
queue() {
  for v in "$@"; do
    $PY scripts/lovo_region_seg.py train --run-dir $RUN --variant $v --patience 6
    $PY scripts/lovo_region_seg.py eval --run-dir $RUN --variant $v
  done
}
step=${1:-all}
if [ "$step" = all ] || [ "$step" = plan ]; then $PY scripts/lovo_region_seg.py plan --run-dir $RUN; fi
if [ "$step" = all ] || [ "$step" = queue_a ]; then queue baseline strong_aug; fi
if [ "$step" = all ] || [ "$step" = queue_b ]; then queue weighted_ce whole_frame; fi
if [ "$step" = all ] || [ "$step" = summary ]; then $PY scripts/lovo_region_seg.py summary --run-dir $RUN; fi
