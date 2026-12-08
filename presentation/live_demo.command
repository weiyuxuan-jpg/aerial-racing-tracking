#!/bin/bash
# Live demo of the aerial racing-car tracking pipeline on shot01 (EECE 5639).
#
# Double-click to run it on its own, or let presentation/record_demo.py open and record it.
# Nothing is cached: outputs/demo/ is deleted first and every number on screen is computed by
# this run. presentation/demo.yaml is configs/default.yaml with outputs under outputs/demo/,
# so the demo never touches the files behind the reported tables; at the end it compares its
# files with those files.

cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
CFG=presentation/demo.yaml
CTL=outputs/demo_ctl # control files of record_demo.py; absent when run on its own
OUT=outputs/demo

if [ -f "$CTL/armed" ]; then
  read -r TX TY COLS ROWS <"$CTL/terminal"
  printf '\e[8;%s;%st' "$ROWS" "$COLS"
  printf '\e[3;%s;%st' "$TX" "$TY"
fi
printf '\e]0;live demo\a'
clear
if [ -f "$CTL/armed" ]; then
  touch "$CTL/ready"
  while [ ! -f "$CTL/go" ]; do sleep 0.2; done
fi

B=$'\e[1m'
C=$'\e[1;36m'
Y=$'\e[1;33m'
G=$'\e[1;32m'
N=$'\e[0m'
say() { printf '\n%s%s%s\n' "$C" "$*" "$N"; }
run() {
  printf '%s$ %s%s\n' "$Y" "$*" "$N"
  "$@"
}

START=$(date +%s)
printf '%sAerial racing-car tracking under a moving camera: live demo%s\n' "$B" "$N"
echo "EECE 5639 · Yuxuan Wei · $(date '+%Y-%m-%d %H:%M:%S')"
if [ -z "$(git status --porcelain)" ]; then tree="clean"; else tree="has local changes"; fi
echo "Code: commit $(git rev-parse --short HEAD), working tree $tree"
echo "Shot: shot01, IMS infield road course (Pexels 9737825), 3840x2160, 24 fps, 557 frames (23.2 s)"
echo "Nothing is cached: $OUT/ is deleted first, and every number below is computed now, in one take."
sleep 4
run rm -rf "$OUT"

say "[1/3] Register every frame to frame 0 under four conditions (RQ1)"
echo "      C0 no compensation · C1 frame-to-frame chain · C2 keyframe chain (our method) · C3 anchored to frame 0"
sleep 2
run "$PY" scripts/compare_registration.py --config "$CFG" --shot shot01

say "[2/3] Score the four registrations against the annotated landmark keyframes"
echo "      ground truth: landmark keyframes drafted and reviewed by AI (Claude, delegated review)"
sleep 2
run "$PY" scripts/rq1_real.py --config "$CFG" --shot shot01

say "[3/3] Track the target car, smooth it (Kalman + RTS), look for stops, write the review video"
sleep 2
run "$PY" scripts/run_real_shot.py --config "$CFG" --shot shot01

say "Check: this live run against the files behind the reported tables (SHA-256)"
same=0
total=0
for f in rq1/shot01/homographies.npz rq1/shot01/per_frame.csv rq1_real/shot01/per_keyframe.csv \
  real/shot01/tracker.csv real/shot01/trajectory_C0.csv real/shot01/trajectory_C2.csv \
  real/shot01/stops.json real/shot01/review.mp4; do
  a=$(shasum -a 256 "$OUT/$f" | cut -c1-12)
  b=$(shasum -a 256 "outputs/$f" 2>/dev/null | cut -c1-12)
  total=$((total + 1))
  if [ "$a" = "$b" ]; then
    same=$((same + 1))
    printf '  %-34s %s  =  %s  %sidentical%s\n' "$f" "$a" "$b" "$G" "$N"
  else
    printf '  %-34s %s  vs %s  differs\n' "$f" "$a" "${b:-missing}"
  fi
done
read -r C0 C2 < <("$PY" -c "
import csv
rows = {r['condition']: r for r in csv.DictReader(open('$OUT/rq1_real/shots.csv')) if r['shot'] == 'shot01'}
print(f\"{float(rows['C0']['median_px']):.1f} {float(rows['C2']['median_px']):.2f}\")")
ELAPSED=$(($(date +%s) - START))
echo
echo "${B}Median landmark error on shot01: C0 $C0 px -> C2 $C2 px.  $same of $total files identical.  Pipeline time: ${ELAPSED} s.${N}"
sleep 3

say "Playing the review video this run just wrote: $OUT/real/shot01/review.mp4"
if [ -f "$CTL/player" ]; then
  read -r PX PYP PW PH <"$CTL/player"
  UNTIL="$CTL/stop"
  HOLD=0
else
  PX=80 PYP=40 PW=1200 PH=700
  UNTIL="$OUT/.never"
  HOLD=10
fi
"$PY" presentation/demo_window.py play --geometry "$PX" "$PYP" "$PW" "$PH" --until "$UNTIL" --hold "$HOLD" \
  --video "$OUT/real/shot01/review.mp4" \
  --video-label "review.mp4 from this run: target box, C2 trajectory, speed curve" \
  --image "$OUT/real/shot01/trajectory_frame0.png" \
  --image-label "trajectory_frame0.png from this run: C0 (no compensation) vs C1-C3 in frame 0" \
  --end-card "Live demo finished" \
    "shot01, one take, nothing cached, pipeline time ${ELAPSED} s" \
    "median landmark error: C0 $C0 px -> C2 $C2 px" \
    "$same of $total output files identical to the reported run"
echo
echo "Done. You can close this window."
