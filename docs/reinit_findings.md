# Fewer manual re-inits in the real-footage front end

Date: 2026-10-15. Code: `src/aerialrace/tracking/guided.py` (background-guided CSRT),
`src/aerialrace/tracking/monitor.py` (lock-on / occlusion / overlay checks, local coordinates),
`src/aerialrace/pipeline/real.py` (`run_real_front_end`), `src/aerialrace/evaluation/review.py`
(simulated reviewer), `scripts/eval_reinit.py` (the measurement). Config: `real.tracker`,
`real.monitor`. Results: `outputs/reinit_eval/report.md` (and `summary.json`, `synthetic.csv`).
Automatic re-acquisition after a hard loss (section 7): `src/aerialrace/tracking/reacquire.py`,
config `real.reacquire`; its held-out RQ4 run is `outputs/reinit_eval_heldout_reacquire/`.

solberg_crash is an **unlicensed** broadcast recording and its reference is a **draft annotation by
Claude** (`人工标注/专项事件标注/solberg_crash/`): every number on it is a pipeline check on one clip,
not evidence of reliability.

**Final conclusions and where they apply: section 9.** Section 8 audits the runs behind them.

## 1. What changed

| Piece | What it does | Default |
|---|---|---|
| Lock-on check (`parked`) | The box centres of the last 0.7 s are carried into the current frame by the background's frame-to-frame homography H_{t<-t-1}; their speed against the background is in car sizes/s (sqrt(w h) of the init box times the zoom since, larger singular value). Flag when the median speed over the last 0.2 s falls below 0.25 x the median over the 0.5 s before, faster than 9 car sizes/s² (~2.7 g for a 3 m box): the box moves with the scenery although the car was moving. A braking car cannot do that. The speed drop (signal `speed_drop`) is 12, 25 and 49 car sizes/s² at the solberg_crash lock-ons; it reaches 6.0-6.8 on the synthetic car braking at 2 g into its second stop, where a first limit of 6 cost one re-init on 3 of the 6 RQ4 test shots. | on (hard) |
| Occlusion check (`occluded`) | Colour histogram of the box vs the recent appearance (average over 1 s of unflagged frames) above 0.6 for 0.12 s | on (hard) |
| Overlays | `overlay_boxes` are painted flat in CSRT's input; a box > 30 % on one is flagged (`on_overlay`) | on (hard) |
| Hard flags | end the track like a reviewer's hidden span (no measurement until a re-init, or since section 7 an automatic re-acquisition); for `parked` / `occluded` the measurements from the flag's onset on are withdrawn | |
| Monitor thresholds | `jump` = CV-fit residual in local coordinates, in car sizes (0.5; was 20 px_ref in frame 0, meaningless once the frame-0 chain degenerates); `size_change` against the zoom-predicted size | on |
| Box rescaling | restart CSRT on its centre with the start size times the background's zoom at the box, once that zoom exceeds 15 % since the last start; zoom = larger singular value of the local Jacobian (`max_sv`) or sqrt det (`area`) | **off** (section 4) |
| Scale refinement | restart size = best template match between CSRT's own and the zoom's scale | off |
| Coasting | while CSRT fails, carry the box with the background plus the car's last velocity and restart there every 3 failures | off |

The old front end is the same code with the new pieces off (`eval_reinit.py`'s `baseline`). With
the reviewer's inputs on solberg_crash it reproduces the old run's boxes, states, CSRT output and
homographies bit for bit.

## 2. How it is measured

`evaluation.review.simulate` replays the review: run the front end, go through the check frames in
order, fix the first error, run again, until nothing is wrong. Errors per check frame: the measured
box is off the reference box (centre > 0.5 x its larger side, or size beyond 3x either way: the RQ4
oracle's criterion), the car is visible and boxed but the pipeline has lost it, or the car is hidden
yet measured and the pipeline does not end the track within 0.2 s. A wrong or lost box gets a re-init
from the reference box at that frame; a measured hidden car gets a hidden span up to the next frame
on which the car is visible. Interventions = re-inits + hidden spans.

References: solberg_crash: visibility on 79 frames and 27 boxes of the draft annotation, 5 boxes in
`check_boxes.csv` (checked on 3x crops), and the reviewer's 9 re-init boxes. shot01 and its two
stress targets: the old front end's measured boxes every 0.5 s (checked by eye before; copied to
`outputs/reinit_eval/reference/`), car not visible after it left the frame. RQ4: exact truth every
0.25 s on the bridge-occlusion levels 1-3 s and the zoom rates 0.2 and 0.4 /s (test seeds 0-1 and
the dev shot).

A second count on solberg_crash (`evaluation.review.eliminate`): start from the reviewer's own 11
interventions, drop each in turn (spans first, then re-inits in frame order) and keep it dropped if
no check frame becomes wrong that was not wrong with all of them.

## 3. solberg_crash

| | old front end | new front end |
|---|---|---|
| Simulated reviewer: interventions | **9** (7 re-inits + 2 hidden spans) | **7** (7 re-inits + 0 hidden spans) |
| Re-init frames | 40, 160, 208, 228, 258, 270, 290 | 40, 160, 208, 228, 258, 270, 290 |
| Hidden spans the reviewer must add | 165-207, 259-269 | none |
| Of the reviewer's own 11 interventions, still needed | **7** (re-inits 40, 160, 208, 256, 272; both spans) | **5** (re-inits 40, 160, 208, 256, 272) |
| No review at all: check frames with a wrong measurement / measured | 15 / 17 (of 35 boxed) | 1 / 3 (the track ends at the lock-on at 44) |

(The real reviewer used 9 re-inits + 2 spans = 11. Even with all 11, the simulated judge still finds
three errors, at 228 and 258 (box off) and 270 (car lost); both front ends share them.)

**Automatic flags vs the reviewer's spans** (run with the reviewer's 9 re-inits, no hidden spans):
the new front end loses the car at **166** (`parked`, fired at 170; the reviewer's span starts at
165) and at **259** (`occluded`, fired at 262; the reviewer's first frame). Of the 53 frames in the
two spans, 52 are flagged. Flagged outside them: 269-271 (still under foliage until the reviewer's
box at 272). Against the draft annotation's visibility on labelled frames: 13 hidden flagged,
1 hidden missed, 1 visible flagged, 64 visible not flagged. The old front end flags nothing. The vegetation onset depends on how CSRT
behaves in 165-177. In one variant it parked only at 177, 12 frames late: on 3x crops the roof is
still glimpsed through the vines at 165, 171 and 174, CSRT's box moves with it at the car's speed
(6-9 car sizes/s), and the car is fully hidden from ~178. The draft annotation marks 165-175 as
hidden; "partly visible" would be closer.

**Lock-on signals** (old front end's boxes, reviewer-assisted run): speed against the background is
3-18 car sizes/s on the car, a spike of 19-33 as CSRT jumps off it, then < 1.2 once parked on the
bushes (165-207) or the foliage (262-271). The stationary car after the impact reads 0.03-0.7, but
it decelerated while hidden, so no abrupt drop is ever seen there. The colour distance to the
recent appearance is 0.23-0.57 on the car and 0.80-0.85 on the foliage. Neither the old appearance
check (vs the init box: 0.40-0.47 in the vegetation, the same as on the car) nor the old jump
check (in frame-0 px: fired on 112 frames) separates these cases. In car sizes and local
coordinates, the jump check fires on 4 tracked frames of the reviewed run.

**Overlays:** without review, the old front end's shadow CSRT sits > 30 % on a broadcast logo for
157 frames after it lost the car, the new one for 29. No measurement was ever taken on a logo:
the old guard already stopped measuring once the car was lost. On this clip, painting the logos
out changes no count (ablation "overlays not painted": 7).

**What is left.** 40: in the zoom-out the box is twice the car and drifts onto the roadside. The
new monitor catches it (`parked` at 44 without review), but someone must redraw the box. 160: lost
during the fast camera swing 136-150. 208 and 270: the car reappears after the vegetation and the
foliage. 228, 258 and 290: CSRT lags the car in the zoomed-in oblique part (centre errors 0.4-0.5
box, just past the 0.5 limit). An offline test of template re-acquisition (the last good patch,
multi-scale, searched around the background-carried position) finds the car after the camera
swing (frame 148: NCC 0.88, 0.28 box from it) but not after the vegetation or the foliage (best
match 2.5-3.2 boxes off). There the car comes back 2-4x larger in an oblique view. Fewer re-inits
there need a detector, not a better tracker.

## 4. Why box rescaling stays off

| Frame | car length by eye | zoom at the car since 11, area (sqrt det J) | same, larger singular value | old CSRT box, no review (frame) |
|---|---|---|---|---|
| 11 | ~150 px (with motion-blur ghost; init box 176x114) | 1 | 1 | 176x114 (11) |
| 20 | ~100 | 0.79 | 0.91 | 166x107 (19) |
| 30 | ~75 | 0.62 | 0.85 | 176x114 (31) |
| 40 | ~70 | 0.49 | 0.80 | 169x110 (39) |
| 80 | ~80 (heading down) | 0.25 | 0.68 | 223x145 (79) |
| 130 | ~80 | 0.16 | 0.66 | 198x128 (131) |

The ground around the car keeps shrinking after frame 30 while the car does not: it drives towards
the camera through a strongly oblique, hilly view. The area scale also loses the foreshortening:
its smaller singular value drops to 0.04 by frame 130. Rescaling by the area keeps the box on the
car until ~115, but at 0.3x the car's size (simulated reviewer: 10 interventions). The larger
singular value is closer, and the template refinement helps only when the patch is sharp: in the
blurred frames 11-30 it matched at 0.94 where the car had shrunk to ~0.6. CSRT's own scale filter
does not follow either (scale learning rate 0.025-0.3 and step 1.02-1.04 tried): every variant
drifted off the car by frame ~50. The local-reference session found the same zoom bias at the car
(~-1 %/frame over 40-148).

The init box at frame 11 includes the car's motion-blur ghost. A tighter box would help the
zoom-out phase as much as any rescaling.

## 5. RQ4 synthetic shots and shot01: not worse

shot01 and its stress targets (shot01_pack, shot01_green_pair): **0 interventions** for both front
ends, all 29 / 11 / 7 boxed check frames measured and right. In a whole `run_real_shot.py` run,
shot01 is unchanged: 346 frames measured, lost at 346 at the frame edge, no new flag.

RQ4 (`outputs/reinit_eval/report.md` has every shot):

| shots | old front end: interventions / wrong check frames without review / false stops | new front end |
|---|---|---|
| test seeds, bridge 1-3 s (6 shots) | 7 / 0 / 0 | **7 / 0 / 0**, every shot identical |
| dev shot, bridge 1-3 s (3 shots) | 5 / 17 / 2 | **4 / 1 / 0** |
| test seeds, zoom 0.2 and 0.4 /s (4 shots) | 2 / 57 / 0 | 2 / 57 / 0, identical |
| dev shot, zoom (2 shots) | 0 / 0 / 0 | 0 / 0 / 0 |

On the test seeds CSRT reports failure under the bridge and the old guard already ends the track:
the new checks never fire there. On the dev shot CSRT parks on the static deck while reporting
success; the new front end flags it (`parked`, car 100 % hidden). That removes the false stop
behind the bridge (the RQ4 follow-up) and, at 3 s, the reviewer's hidden span. Missed stops: 0 for
both front ends, with and without review. With rescaling on (`guided + rescale (max_sv)`) the zoom
shots change in both directions, shot by shot (interventions / wrong check frames without review,
guided -> rescale): 0.2 /s seed 0 1 / 40 -> 0 / 0, seed 1 0 / 0 -> 2 / 6; 0.4 /s seed 0
1 / 17 -> 1 / 1, seed 1 0 / 0 -> 0 / 0; with 25 (0.2 /s) or 61 (0.4 /s) automatic restarts per
shot. Nothing else changes. Seeds 2-4 are in section 8.

Two corrections were needed on the way. Each needs reporting, because both changed conclusions:

- The first lock-on limit, 6 car sizes/s², fired at a real stop. The synthetic car brakes at
  2 g (20 m/s²) into its second stop, and CSRT overshoots it. That cost one re-init on 3 of the 6
  test seeds and would end the track at a real stop, the output Stage D needs. The parent session
  found this independently. The limit is now 9, between 6.8 (the synthetic stop) and 12 (the
  smallest solberg_crash lock-on). A car sized by sqrt(w h) is shorter than its length, so a ~2 g
  stop already reads ~6.6 car sizes/s².
- An earlier run compared the two front ends on different synthetic frames. `SyntheticSequence`
  draws its sensor noise from one generator for the whole sequence, so every re-render saw new
  noise. `eval_reinit.py` now reseeds before each pass. Every pass then sees exactly the frames
  that rq4_sweep.py renders once.

Held-out check of the limit of 9, which was chosen on test seeds 0-1: the same shots on seeds 2-4,
never looked at before (`eval_reinit.py --shots --synthetic --test-seeds 2 3 4`,
`outputs/reinit_eval_heldout/`; its five dev shots reproduce the run above exactly). On all 15
held-out test shots the new front end equals the old one, shot by shot: bridge 9 / 0 / 0
(interventions / wrong check frames without review / false stops), zoom 7 / 177 / 0, and 0 false
stops after review. `parked`, `occluded` and `on_overlay` never fire on a test shot in any review
round. The only such losses are on the dev bridge shots (1 s and 3 s, `parked`, car 100 % hidden
at the onset and when flagged). The reviewed runs track the car through both stops, so `parked`
does not fire on a fully visible car, also not at the second stop (standstill from frame 528).
How close it came: in a replay of the review with the check's inputs logged
(`outputs/reinit_eval_heldout/parked_margin.json`), the drop with the
speed-ratio condition met peaks at that stop at 3.7-6.5 car sizes/s² on the held-out seeds
(frames 526-531, at most 6.52) and 5.0-6.3 on seeds 0-1. Away from the stops the ratio condition
is never met on a live track. The old limit of 6 would have fired on 5 of the 15 held-out shots.
9 leaves 2.5 car sizes/s² above the hardest synthetic stop and 3 below the smallest solberg_crash
lock-on. Braking harder than the synthetic 2 g is untested.

## 6. Limits

- **In-sample.** The lock-on and occlusion thresholds were chosen by looking at solberg_crash, and
  the deceleration limit also at the RQ4 test seeds' second stop. No held-out real clip is left:
  9 -> 7 on solberg_crash is the fit, not a test. The next licensed clips with occlusions are the
  test (data/SOURCES.md).
- One unlicensed clip, a draft reference by Claude, sparse check frames: a box can be wrong
  between check frames without being counted, and the count resolves about +-1 intervention
  (in one variant the vegetation span's onset moved by 12 frames and added a hidden span).
- A hard flag ends the track until a reviewer's box, even when CSRT would have found the car
  again. On these shots that never cost a re-init. Section 7 adds automatic re-acquisition.
- The `occluded` check also fires when motion blur changes the box's colours (the camera swing at
  136-147 with rescaling on). It is counted in the flag table above.
- **Synthetic is not a substitute for real footage.** The RQ4 shots have exact truth but one
  background, one car sprite and programmed occluders. They cannot replace an independent test on
  licensed real race footage, and every real-footage count here comes from one unlicensed clip.
- **The solberg_crash reference still needs a human.** `frames.csv`, `events.csv`,
  `check_boxes.csv` and `visibility_corrections.csv` are drafts by Claude. Until a person has
  checked them, every solberg_crash count is a pipeline check, not a measurement.
- **Candidates, not verdicts.** A stop candidate, a flagged loss or an automatic resume is an item
  for human review. None of them is a verified incident, and nothing here judges an accident.
- **Registration parameters are not in the result files** (section 8): which registration settings
  a run used is known from the code and config only.

## 7. Automatic re-acquisition after a hard loss

Code: `src/aerialrace/tracking/reacquire.py` (`Reacquirer`), wired into `run_real_front_end`
(`reacquire=`), config `real.reacquire` (on), tests `tests/test_reacquire.py` plus new cases in
`tests/test_real.py` and `tests/test_monitor.py`. In `scripts/eval_reinit.py`, `guided` is now the
front end of sections 1-6 (no re-acquisition) and `guided + reacquire` the configured one. Every
automatic resume is counted (`reacquired`, `reacquired_frames`, `reacquired_detected`,
`reacquired_sources` in the front end; a column in `report.md`), apart from the interventions.

The reference on solberg_crash changed slightly for this section:
`人工标注/专项事件标注/solberg_crash/visibility_corrections.csv` marks frames 200, 205 and 207 as
partly visible. On 2x crops the front of the car and its white roof are out of the bushes from
about 198, while the draft `frames.csv` (left unchanged) calls them hidden. The baseline's first
hidden span now ends at 199 instead of 207, and every count of the earlier front ends is the same
with and without the correction (`outputs/reinit_eval/no_corrections/`). Re-acquisition finds the
car there, so the correction matters for it: see the last row of the table in 7.3.

### 7.1 What it does

| Piece | What it does |
|---|---|
| Trigger | a loss by `csrt_fail`, `parked`, `occluded` or `on_overlay`, and the end of a reviewer's hidden span. Not `at_border` (the car left the view), unless the box jumped there (`at_border` and `jump` on one frame: CSRT lost the car, it did not drive out) |
| Prior | the last good box before the loss onset (withdrawn frames do not count), carried by H_{t<-t-1} plus the car's last velocity against the background (constant-velocity fit over 0.3 s); its size follows the background's zoom. Candidates within 2 + 12 car sizes per second lost (template matches: 2 + 4) |
| Template candidates | the last good grey patch at 0.6-2x the expected size, NCC >= 0.6 |
| Motion candidates | frame t against t-3 and t-6, warped by the background's homographies; the per-pixel minimum of the two Lab differences; overlays masked in every frame (a warped logo leaves a ghost otherwise); blobs above 4x the median difference; box from the moments of the strong part (above 2x the threshold); size 0.85-3.5x the expected |
| Probe | its own CSRT on the candidate (up to 5 at a time). It dies on a CSRT failure, at the frame edge or on an overlay, when it is slower than 1.5 car sizes/s against the background on more than one of 4 updates, or when less than 20 % of its box has colours more typical of the target (its recent appearance) than of a ring around the box |
| Winner | the confirmed probe with the most motion energy per box pixel, unless a younger probe that moves and looks right has more |
| Resume | the probe's boxes since its start are back-filled as measurements (the decision comes 4 frames late), CSRT restarts on its last box, and the monitor gets the probe's speeds, so that its lock-on check fires at once if the box stops moving right after the resume |

A car that is stationary when it comes back is never re-acquired, by design: a resume on a box that
does not move against the background is indistinguishable from a resume on static scenery, which
would make a false stop.

### 7.2 How it got there (in-sample, on solberg_crash)

The task asked to try a template with a motion prior first, then motion-compensated frame
differencing, then a pretrained detector. No detector is available offline (no torch,
ultralytics or weights in the venv or the caches; `uv sync --extra detector` would download one),
so the third step was not tried. On the way:

- **The motion prior is only good for short gaps.** Carried from the last good box, it is 0.40
  car sizes off at frame 148 after the camera swing, but 1.45 car sizes off after the 43 frames
  in the vegetation and 3.7 after the 11 frames under the tree (there the tree crown dominates
  the homography). So motion candidates are searched over most of the frame.
- **Template matching alone** re-acquires once after the swing (frame 159) and never after the
  vegetation or the foliage, where the car comes back larger and oblique (as section 3 found
  offline). Ablation "template only": 7 interventions, the same as without re-acquisition,
  because the car's entry into the vegetation then goes unflagged (a hidden span 165-199).
- **Frame differencing finds the car in all three gaps**, as the strongest blob at 200-210 and
  at 270. It also finds leaves dragged along by the car (268-269), the tree crown and
  spectators. Every resume on solberg_crash came from a motion blob ("motion only": 5, the
  same as both sources together).
- **Speed separates the car from static scenery, but not from shaken vegetation.** CSRT probes
  on bushes, the tree crown and spectators move at 0.0-0.7 car sizes/s against the background.
  The vegetation that the hidden car pushes through moves at 1-31, while the car itself, braking
  on the grass, moves at only 1.6-2.6 after the swing and after the vegetation.
- **Colour distance to the recent appearance does not separate them either.** The monitor's
  occlusion test reads 0.62-0.86 on the car after the swing (motion blur, grass in the box) and
  0.85-0.92 on the bushes over the hidden car. After one resume on a loose box, the reference
  itself turns grass-coloured and the bushes read 0.44-0.65. What does separate them is the share
  of box pixels whose colour is more typical of the target than of the box's surroundings: 0.29-0.47
  on the car after the swing and after the vegetation (one tight box on the blurred car: 0.11),
  0.01-0.16 on bushes and foliage over the hidden car. That share is the colour test now (limit 0.2), and the target's colours are kept across a
  resume until the resumed track has lasted 1 s. Ablation "no colour check": 6 (a resume into
  the vegetation at 175 needs a hidden span 175-199).
- **A resume onto a box that then parks went unflagged.** The monitor's reset cleared its speed
  history, so the lock-on check had no "moving before" to compare with. The probe's speeds are
  now handed over. With them the resume at 172-176 is caught: the car's roof is glimpsed through
  the vines, the box parks on the bushes at 177, `parked` fires at 180, and the frames from 177
  on are withdrawn. It costs nothing.
- **A box that sits still and then jumps is not a moving car.** A probe on the edge of the
  vegetation read 1.0, 0.9, 6.7, 5.0 car sizes/s and passed a median test. It also ended in a
  box parked on the bushes that `parked` missed: the drop was 7.05 against the limit of 9. A
  probe may now be slow on at most one of its 4 updates.
- **A box smaller than the car reads every speed too high.** On held-out RQ4 seed 2 (2 s bridge) a
  probe started when 60 % of the car was out: its box was 0.75 of the car, every later speed
  read 1.36x high, and `parked` fired at the 2 g stop (drop 9.3-9.9 > 9). That cost back the
  re-init the resume had saved. The synthetic 2 g stop reads at most 6.8 car sizes/s² with a box
  of the right size, so a box below ~0.76 of the car crosses the limit; the minimum candidate
  size went from 0.7 to 0.85 of the expected size. Because this was found on seed 2, seeds 2-4
  are no longer held out for this one parameter. Nothing else was changed after seeing them.
- Tried and dropped: making the resumed size at least the size carried by the background's zoom.
  On solberg_crash that size is biased at the car (section 4): it was 1.5x too large after the swing,
  and the car's entry into the vegetation went unflagged. Also dropped: refining the box to the
  target-coloured pixels, which made boxes larger.

### 7.3 Results

**solberg_crash** (simulated reviewer, `outputs/reinit_eval/report.md`):

| | baseline | guided | guided + reacquire |
|---|---|---|---|
| Interventions | 9 (7 re-inits + 2 hidden spans) | 7 (7 + 0) | **5 (4 + 1)** |
| Re-init frames | 40, 160, 208, 228, 258, 270, 290 | 40, 160, 208, 228, 258, 270, 290 | **40, 225, 270, 290** |
| Hidden spans | 165-199, 259-269 | none | 259-269 |
| Automatic resumes in the reviewed run (first frame) | none | none | 3 (158, 172, 201) |
| Of the reviewer's own 11, still needed | 7 | 5 (re-inits 40, 160, 208, 256, 272) | 5 (re-inits 40, 208, 256, 272; span 165-207) |
| No review: wrong / measured, of 35 boxed check frames | 15 / 17 | 1 / 3 | 13 / 26 |
| Without `visibility_corrections.csv` | 9 | 7 | 6 (re-inits 40, 208, 228, 258, 290; span 205-207) |

Where the guided front end's 7 went:

- **160** (camera swing): re-acquired. CSRT fails from 137 and the track is lost at 150; a motion
  probe starts at 158 and is confirmed at 162. At check frame 160 the box is 0.28 box sizes off,
  at 0.82x the size.
- **208** (vegetation): re-acquired. A probe starts at 201 as the car comes out, confirmed at 205;
  at 208-222 the box is 0.10-0.24 off.
- **228 and 258** (CSRT lagging the car in the oblique part): replaced by one re-init at 225.
- **New hidden span 259-269:** after the re-init at 225 the box drifts onto the foliage at 258-263
  before the occlusion check fires (colour distance 0.43-0.65, above 0.6 only at 263). It is
  measured at 259-260.
- **270:** still needed. After the reviewer's span the car is braking into the tree (impact at
  ~275, stationary from 276), and no probe is confirmed by 270.
- **290:** still needed: the car has been stationary since 276.

So two of the three reappearances named in the task (160, 208) are re-acquired. The third (270)
is not: the car comes back from under the foliage within 0.25 s of stopping. The test with the
reviewer's own 11 interventions comes out level (5 of 11 for both): re-acquisition saves the
re-init at 160 but needs the hidden span 165-207 there. With the reviewer's box at 160, the
track resumes on the car glimpsed through the vines at ~171 and then follows the bushes; the
monitor does not catch it in that variant. Without any review, re-acquisition measures far more
(26 of 35 boxed check frames instead of 3), and half of it is wrong: CSRT lagging after the
resume at 72 (0.45-0.56 box sizes off at 114-134), and in the oblique part and under the foliage
(256-272).

**Stage D on solberg_crash** (`run_real_shot.py`, local reference, guarded, smoothed; the stop is
annotated at 11.04 s). No review, re-acquisition off: no stop candidate (the track ends at 44).
No review, re-acquisition on: one candidate, 10.44-13.16 s, the real stop. The simulated
reviewer's 5 interventions, re-acquisition on: 11.12-13.16 s. The reviewer's own 11 with the old
front end gave 10.92-13.16 s. No false stop in any of these.

**shot01, shot01_pack, shot01_green_pair:** 0 interventions for every front end, and no
automatic resume (the only loss is the car leaving the view at 346).

**RQ4 synthetic shots** (interventions per shot; every cell below is per shot, totals only for
reading):

| shots | guided | guided + reacquire |
|---|---|---|
| test seeds 0-1, bridge 1-3 s (6 shots) | 1, 2, 1, 1, 1, 1 = 7 | **0 on every shot** (one motion resume each) |
| test seeds 0-1, zoom 0.2 / 0.4 (4 shots) | 1, 0, 1, 0 | 1, 0, 1, 0 (identical; no loss, no resume) |
| dev shot, bridge 1 / 2 / 3 s | 2, 1, 1 | 2, 0, 0 |
| dev shot, zoom (2 shots) | 0, 0 | 0, 0 |
| held-out test seeds 2-4, bridge (9 shots) | 1 on every shot = 9 | **0 on every shot** |
| held-out test seeds 2-4, zoom (6 shots) | 1, 1, 0, 2, 2, 1 | identical |

On every RQ4 shot the re-acquiring front end has no more interventions and no more wrong check
frames than guided (unreviewed: 0 / 57 / 1 on test bridge / test zoom / dev bridge, the same as
guided). It also measures the car no more often while it is mostly under the bridge, and has no
false or missed stop, with or without review. The held-out seeds 2-4 for guided are the other
session's run (`outputs/reinit_eval_heldout/`). On the dev 1 s bridge the count stays at 2. The
hidden span from 258 remains (the car is under the deck before `parked` fires at 266), and the
re-init after the bridge (282) is saved by a resume, but a new re-init is needed at 390 (not
investigated). "Template only" never resumes on the test bridge shots. On the dev bridge shots it
resumes on a wrong box (13 and 22 wrong check frames without review).

Cost: one front-end pass over solberg_crash takes about 2-4x as long with re-acquisition
(35-80 s against 15-20 s, multi-threaded OpenCV, with other runs in parallel): the motion map and
up to 5 full-resolution CSRT probes run on every lost frame. shot01 takes as long as before.

### 7.4 Limits

- **In-sample.** Every threshold was chosen on solberg_crash's three gaps (min_speed equals the
  monitor's moving_speed; min_foreground 0.2 sits between 0.16 and 0.29). The minimum candidate
  size was also fixed after a held-out RQ4 seed showed the problem. 7 -> 5 on solberg_crash is
  the fit, not a test, and the count resolves about +-1 (the reviewer's own interventions give
  a tie). The test is the next licensed clip with occlusions.
- The reference was corrected on three frames (see the start of this section), by Claude, on
  crops. Without the correction the result is 6, not 5. On 2026-10-15 the project member decided
  to keep applying the corrections inside the confirmed occlusion span 165-207
  (`solberg_annotation_review.md`, section 6, decision 6). That keeps them in use; it is not an
  independent check of those three frames.
- A stationary car is never re-acquired: after the crash (276-329) a reviewer still has to draw
  the box (290).
- Without review the front end now measures much more, and about half of the extra measurements
  are off the car by more than half a box (CSRT lag after loose resumes). Stage D found no false
  stop on these shots, but the review step stays necessary.
- Another moving car near the target can be resumed. No evaluated shot has one in the search
  area (the RQ4 rival-car factor was not run with re-acquisition). In wide shots like shot01,
  with many look-alike cars, the global motion search would be risky. There the only loss is the
  car leaving the view, which does not trigger a search.
- The colour test needs the target's colours from before the loss. A car whose colours change
  completely (lighting, dust) will not be re-acquired.
- Back-filled frames have no monitor checks of their own.
- With OpenCV's default threads the pipeline is not bit-for-bit repeatable on solberg_crash
  (RANSAC draws per thread): `run_real_shot.py` resumed at 155 where the single-threaded
  evaluation resumed at 212 (no review). `eval_reinit.py` runs single-threaded and repeats exactly.

## 8. Audit of the full evaluation (run of 17:41-19:31, 2026-10-15)

A read-only check of `outputs/reinit_eval/` (written 19:31:47) and the two held-out folders against
the code and config. For this section no evaluation was rerun and no output was changed.

### 8.1 Which run, on which code

- `eval_reinit.py --synthetic --ablations --workers 10` started at 17:41:35 and finished at
  19:31:47. The last edit to `src/`, `scripts/` or `configs/` was at 17:39:31 (`reacquire.py`,
  `monitor.py`, `real.py`, `default.yaml`), and nothing there changed while the run was going.
- `outputs/reinit_eval_heldout_reacquire/` (finished 18:36) and `outputs/reinit_eval/no_corrections/`
  (finished 18:25) were started together with the main run, on the same code. The `run.log` files
  in those two folders are leftovers from an earlier start at 16:31 (they end at 17:26 and
  17:28). They are not the logs of these results; the relaunch logged elsewhere.
- `outputs/reinit_eval_heldout/` (seeds 2-4, 16:17) predates re-acquisition. Its baseline, guided
  and rescale front ends match today's on the same frames: its five dev shots equal the main run's
  in every column (8.2).

### 8.2 Every method gets the same frames

- **The code.** At the start of every pass (`eval_reinit.py:425`), `synthetic_job` reseeds the
  renderer's noise generator with the shot's seed: `seed + 1`, the same value `SyntheticSequence`
  uses at construction. So every review round and every front end renders the same frames. The
  camera path and the occluders are built once per shot from their own seeds. The front-end code
  draws no random numbers, and every job runs OpenCV single-threaded (`cv2.setNumThreads(1)`,
  lines 279 and 390), so RANSAC repeats exactly.
- **The records.**
  - An independent rerun of the unreviewed baseline and guided passes, on all 15 shots with the
    13:02 code (verification scripts, not project code), hashed every frame each front end
    received. The frames were identical between the two front ends on every shot.
  - That rerun's unreviewed counts equal the main run's for both front ends on all 15 shots
    (30 of 30). The counts compared: wrong check frames, measured check frames, hidden car
    measured, automatic restarts, and Stage D TP / FP.
  - The 15 dev rows of `outputs/reinit_eval_heldout/` (baseline, guided and rescale, run at 16:17)
    equal the main run's in all 19 compared columns.
- **Runtimes are not results.** Runtimes differ between methods and between runs, because other
  jobs ran in parallel.

### 8.3 Completeness

| file | rows | shots x methods | missing / duplicate |
|---|---|---|---|
| `reinit_eval/synthetic.csv` (19:31) | 105 | 15 x 7: baseline, guided, guided + rescale (max_sv), guided + reacquire and the 3 re-acquisition ablations | none / none |
| `reinit_eval/summary.json` (19:31), real shots | 21 | solberg_crash x 12, shot01 / _pack / _green_pair x 3 | none / none |
| `reinit_eval_heldout/synthetic.csv` (16:17) | 60 | 20 x 3: baseline, guided, guided + rescale (max_sv) | none / none |
| `reinit_eval_heldout_reacquire/synthetic.csv` (18:36) | 20 | 20 x 1: guided + reacquire | none / none |

The main run's 15 shots are 5 conditions (bridge 1, 2 and 3 s; zoom 0.2 and 0.4 /s), each with
test seeds 0 and 1 plus the dev shot. The held-out runs use seeds 2-4 plus the dev shot.

### 8.4 What the result files record, and what only the code shows

- **Recorded in `summary.json`, per method (`front_ends`).** Every recorded value equals today's
  `configs/default.yaml`:
  - The monitor: `zoom: max_sv`, `max_decel: 9.0`, and `moving_speed` / `max_recent_dist` /
    `max_overlay_overlap` (null in baseline and in "rescale only, no new checks").
  - The tracker: `zoom: max_sv`, and `rescale`, `refine_scale`, `coast_restart_frames` and
    `fill_overlays` as each ablation sets them.
  - Re-acquisition: `enabled` is true only for guided + reacquire and its three ablations;
    `sources` is template-only or motion-only in two of them; `min_foreground` is null for "no
    colour check".
  - Also recorded: `test_seeds` [0, 1] and `visibility_corrections` true.
- **Not recorded anywhere in the outputs: the registration parameters.** Section 8.8 lists the
  effective values per shot type and what they act on, all inferred from the code and config.
- **`reinit_eval_heldout/summary.json` is incomplete.** It records baseline and guided but not
  its third method, guided + rescale (max_sv). That method's settings are known only from the code
  as it was at 16:17.

### 8.5 Which shots are still held out

| data | role | chosen on it, so not held out for these |
|---|---|---|
| solberg_crash | development | every lock-on, occlusion and re-acquisition threshold. Its reference is Claude's draft plus Claude's three visibility corrections |
| RQ4 dev shot (5 conditions) | development | nothing in particular |
| RQ4 test seeds 0-1 | test, partly used | `max_decel`, raised from 6 to 9 after the false `parked` at the second stop |
| RQ4 test seeds 2-4 | test, partly used | re-acquisition `min_size`, raised from 0.7 to 0.85 after seed 2. Still held out for `max_decel` and the other checks |
| licensed real clips with occlusions | none yet | nothing |

### 8.6 Per shot

Each cell reads baseline / guided / guided + rescale (max_sv) / guided + reacquire.

- **interventions:** re-inits plus hidden spans added by the simulated reviewer.
- **wrong, no review:** wrong check frames in the unreviewed run, meaning a wrong box or a hidden
  car that is measured.
- **false stops, no review:** Stage D (C2, smoothed) on the unreviewed run. After review there are
  0 false stops everywhere.
- **resumes:** automatic re-acquisitions in the unreviewed run.
- **restarts:** rescaling's automatic box restarts.

Missed stops read 0 in every cell, with and without review, but Stage D counts only the true
stops the track covers. Without review on the bridge shots, baseline, guided and rescale cover
neither of the 2 stops (the track ends under the bridge), while guided + reacquire covers and
finds both (section 9.2). Seeds 0-1 and dev come from the main run. Seeds 2-4 come from the two
held-out folders.

Test seeds 0-1:

| shot | interventions | wrong, no review | false stops, no review | resumes (reacquire) | restarts (rescale) |
|---|---|---|---|---|---|
| bridge 1 s, seed 0 | 1 / 1 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 | 0 |
| bridge 1 s, seed 1 | 2 / 2 / 2 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 | 0 |
| bridge 2 s, seed 0 | 1 / 1 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 | 0 |
| bridge 2 s, seed 1 | 1 / 1 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 | 0 |
| bridge 3 s, seed 0 | 1 / 1 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 | 0 |
| bridge 3 s, seed 1 | 1 / 1 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 | 0 |
| zoom 0.2 /s, seed 0 | 1 / 1 / 0 / 1 | 40 / 40 / 0 / 40 | 0 / 0 / 0 / 0 | 0 | 25 |
| zoom 0.2 /s, seed 1 | 0 / 0 / 2 / 0 | 0 / 0 / 6 / 0 | 0 / 0 / 0 / 0 | 0 | 25 |
| zoom 0.4 /s, seed 0 | 1 / 1 / 1 / 1 | 17 / 17 / 1 / 17 | 0 / 0 / 0 / 0 | 0 | 61 |
| zoom 0.4 /s, seed 1 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 | 61 |

Test seeds 2-4:

| shot | interventions | wrong, no review | false stops, no review | resumes (reacquire) | restarts (rescale) |
|---|---|---|---|---|---|
| bridge 1 s, seed 2 | 1 / 1 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 | 0 |
| bridge 1 s, seed 3 | 1 / 1 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 | 0 |
| bridge 1 s, seed 4 | 1 / 1 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 | 0 |
| bridge 2 s, seed 2 | 1 / 1 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 | 0 |
| bridge 2 s, seed 3 | 1 / 1 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 | 0 |
| bridge 2 s, seed 4 | 1 / 1 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 | 0 |
| bridge 3 s, seed 2 | 1 / 1 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 | 0 |
| bridge 3 s, seed 3 | 1 / 1 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 | 0 |
| bridge 3 s, seed 4 | 1 / 1 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 | 0 |
| zoom 0.2 /s, seed 2 | 1 / 1 / 0 / 1 | 42 / 42 / 0 / 42 | 0 / 0 / 0 / 0 | 0 | 25 |
| zoom 0.2 /s, seed 3 | 1 / 1 / 0 / 1 | 42 / 42 / 0 / 42 | 0 / 0 / 0 / 0 | 0 | 25 |
| zoom 0.2 /s, seed 4 | 0 / 0 / 1 / 0 | 0 / 0 / 5 / 0 | 0 / 0 / 0 / 0 | 0 | 25 |
| zoom 0.4 /s, seed 2 | 2 / 2 / 1 / 2 | 32 / 32 / 1 / 32 | 0 / 0 / 0 / 0 | 0 | 61 |
| zoom 0.4 /s, seed 3 | 2 / 2 / 1 / 2 | 47 / 47 / 1 / 47 | 0 / 0 / 0 / 0 | 0 | 61 |
| zoom 0.4 /s, seed 4 | 1 / 1 / 0 / 1 | 14 / 14 / 0 / 14 | 0 / 0 / 0 / 0 | 0 | 61 |

Dev shot (development data):

| shot | interventions | wrong, no review | false stops, no review | resumes (reacquire) | restarts (rescale) |
|---|---|---|---|---|---|
| bridge 1 s | 2 / 2 / 2 / 2 | 9 / 1 / 1 / 1 | 1 / 0 / 0 / 0 | 1 | 0 |
| bridge 2 s | 1 / 1 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 | 0 |
| bridge 3 s | 2 / 1 / 1 / 0 | 8 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 | 0 |
| zoom 0.2 /s | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 | 25 |
| zoom 0.4 /s | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 | 61 |

Reading the tables shot by shot:

- **baseline vs guided.** They are identical on all 25 test shots (seeds 0-4, bridge and zoom).
  On the zoom shots they match in every column, and the frame-hash check shows both front ends
  received the same frames, so no difference is left to explain. Guided differs only on the dev
  bridge shots at 1 s and 3 s. There `parked` catches CSRT parked on the deck while the car is
  100 % hidden: wrong check frames fall from 9 to 1 and from 8 to 0, and the false stop goes on
  each.
- **guided + rescale (max_sv).** It matches guided on every bridge shot. On the 10 test zoom
  shots it cuts wrong check frames on 7, raises them on 2 (0.2 /s seeds 1 and 4) and leaves 1
  unchanged. It cuts interventions on 6, raises them on 2 and leaves 2 unchanged. It always pays
  25 or 61 automatic restarts per shot. It stays off because on solberg_crash the zoom measured
  at the car is biased (section 4; 8 interventions there instead of 7).
- **guided + reacquire.**
  - On all 15 test bridge shots (seeds 0-4) it needs 0 interventions instead of 1-2, with one
    motion resume per shot.
  - Wrong check frames stay at 0 while the measured check frames rise from 25 to all 108-116
    boxed ones.
  - Hidden-car measurements are unchanged (2-3, inside the 0.2 s grace), and there is no false
    stop.
  - On the zoom shots it is identical to guided: no loss, so no resume.
  - On the dev bridge shots it goes 2 / 1 / 1 -> 2 / 0 / 0.
  - The one synthetic case where a resume gave bad data is the "template only" ablation on the
    dev bridge at 2 s and 3 s: 13 and 22 wrong check frames without review. The configured motion
    source had 0 on the same shots.

### 8.7 Does re-acquisition trade interventions for wrong boxes?

- **On RQ4 it does not.** It adds no wrong box, no measurement of the hidden car and no false
  stop, on any shot, with the configured sources. But these bridge shots are the easy case: no
  other moving car is near the target, and the car comes back moving, at the same size and
  undamaged.
- **On solberg_crash it does.**
  - Interventions fall from 7 to 5. Without review, though, wrong check frames rise from 1 to 13
    of 35 boxed ones: measured 3 -> 26, missed 32 -> 9.
  - The unreviewed run resumes at 72 and 212. After the resume at 72, CSRT lags behind the car
    (0.45-0.56 box sizes off at 114-134, section 7.3). The later wrong frames fall in the oblique
    part and under the foliage (256-272).
  - In the reviewed run, the resume at 172 lands on the car glimpsed through the vines and parks
    on the bushes. `parked` withdraws it from 177, so there it costs nothing.
  - With the reviewer's own re-inits, the same kind of resume goes uncaught. The automatic "car
    not visible" spans then cover 15 of the reviewer's 53 hidden frames instead of 52.
  - Of the reviewer's own interventions, 5 of 11 are still needed either way: the hidden span
    165-207 replaces the re-init at 160.
  - Without Claude's three visibility corrections the count is 6, not 5.
- **So re-acquisition turns re-inits into boxes that someone must check.** The lower intervention
  count holds only if a reviewer still looks at every resumed track.
- **Stage D on solberg_crash is not in these outputs.** Section 7.3 reports no false stop, but
  those figures come from `run_real_shot.py` runs with temporary configs, not from these result
  files.
- **Untested risks:** another moving car near the target, and a car whose colours change during
  the loss (section 7.4).

### 8.8 Scale and registration parameters

Each statement below carries one of two labels:

- **[result file]** means it is read from `outputs/reinit_eval/summary.json` of the 19:31:47 run.
- **[inferred]** means it is inferred from the current code and `configs/default.yaml`; no result
  file contains it.

**Is this the right run?** [inferred] The audit reads the outputs written at 19:31:47.

- The run was started at 17:41:35 with the default config: there was no `--config`, according to
  the launch command in the re-acquisition session's log.
- `configs/default.yaml` and every file under `src/` and `scripts/` were last changed before that
  start (17:39:31 at the latest) and not since. So the current files are the ones the run read.
- This rests on file times and the launch log, not on the results. `summary.json` has no time
  stamp, config path or code version. Its recorded front-end settings do all equal today's config,
  which fits.

**Scale.**

- [result file] All 12 methods use `monitor.zoom = max_sv`.
- [result file] `tracker.zoom` is `max_sv` for 11 methods and `area` for "guided + rescale (area)",
  as intended. `rescale` is true only in the four rescale methods, and `max_scale_change` is 0.15
  everywhere.
- The config agrees: `real.monitor.zoom: max_sv`, and `real.tracker.zoom: max_sv` with
  `rescale: false`.
- [inferred] What each zoom acts on:
  - `monitor.zoom` sets the car size that the monitor's local-coordinate checks use
    (`monitor.py:242`).
  - `tracker.zoom` scales the box when rescaling and the tracker's carried velocity
    (`guided.py:211-217`).
  - Re-acquisition's expected size always uses the larger singular value. That is hard-coded
    (`_carry`, `reacquire.py:584`), not a setting, and not recorded.

**Registration, solberg_crash.** [inferred]

- **The merge reaches the run.** `real_setup()` computes
  `deep_merge(cfg["registration"], shot["registration"])` (`eval_reinit.py:156`), the same call as
  `run_real_shot.py:1485`. `deep_merge` merges nested dicts key by key (`config.py:20`), so
  `direct` keeps its other keys. `review_job` hands this `setup` to `real_run` for the review, the
  flag check and the elimination test (lines 287, 306 and 310). `real_run` passes `setup["reg"]` to
  `run_real_front_end`, which builds `ChainedRegistrar(reg, fps)` (`real.py:127`).
- **Effective values that differ from the global config:**

  | key | global | solberg_crash | |
  |---|---|---|---|
  | `direct.max_rms_px` | 2.0 | 3.0 | overridden |
  | `keyframe_max_zoom` | not set (off) | 0.1 | added |
  | `keyframe_max_rotation_deg` | not set (off) | 5 | added |
  | `keyframe_min_overlap` | not set (off) | 0.8 | added |

- **Every other key keeps its global value:**
  - Corners and KLT: `work_scale` 0.5, `grid` 8 x 6, `max_corners` 1500,
    `min_corners_per_frame` 1000, `quality_level` 0.01, `min_distance` 8, `klt_win_size` 21,
    `klt_max_level` 3, `klt_fb_max_err_px` 1.0.
  - RANSAC: `ransac_reproj_threshold_px` 2.0, `ransac_confidence` 0.99.
  - Other top-level keys: `redetect` every_frame, `keyframe_interval_s` 2.0,
    `car_mask_dilation_px` 20.
  - `quality`: max_rms_px 2.0, min_inliers 100, min_inlier_ratio 0.5, max_scale_change 0.05,
    max_rotation_deg 2.0.
  - The rest of `direct`: min_overlap 0.3, min_inliers 100, min_inlier_ratio 0.5,
    max_correction_px 50.
- **What the overrides reach.**
  - Only the C2 keyframe links and the C3 anchor: the direct registration and the adaptive keyframe
    test in `chains.py:108-131`.
  - The tracker, the monitor's track-ending checks and re-acquisition use the frame-to-frame
    homography (`real.py:178-180`, `chains.py:105`), which uses only global values.
  - C2 enters the monitor only through its Kalman gate (`p_ref`, `real.py:188`). The gate's
    `gated` flag ends no track and withdraws no measurement (`real.py:205-211`).
  - So by the code, the overrides change the stored C2 / C3 homographies and the gate signal. They
    cannot change the counted interventions, wrong check frames or "car not visible" flags.
- **Other real shots.** shot01, shot01_pack and shot01_green_pair have no override and use the
  global values.

**Registration, RQ4 synthetic shots.** [inferred]

- `synthetic_job` uses `cfg["registration"] | cfg["stage_c"]["registration"]`
  (`eval_reinit.py:404`): the global values, but with `work_scale` 1.0 instead of 0.5, so it runs
  at full resolution. The merge is shallow, which is fine because `stage_c.registration` holds
  only that key.
- No per-shot override applies. `synthetic_job` never reads `real_shots`, and neither `rq4` nor
  the scenarios contain registration keys.
- Adaptive keyframes are therefore off: keyframes come every 2 s, which is what the Stage D C2
  trajectories in 8.6 use.
- `synthetic.registration` (also `work_scale` 1.0) is in the config, but `eval_reinit.py` does not
  read it.

**Limits.**

- **No registration values in the results.** None of this run's result files contains one:
  `summary.json`, `synthetic.csv`, `losses.csv`, `interventions.csv`, `report.md` or `run.log`.
  Every registration statement above is inferred from the current code and config, and is tied to
  the run only by file times and the launch command.
- **Settings tied to code only by file times.** `summary.json` has no time stamp, config path or
  code version. Even the front-end settings it does record are linked to a code version only that
  way.
- **Per-frame registration validity is missing.** The eval outputs do not say whether a stored C2
  or C3 homography was valid on a given frame. `run_real_shot.py` saves registration quality per
  frame; `eval_reinit.py` does not.

## 9. Final conclusions and where they apply (2026-10-15)

The conclusions below come from comparisons within each shot. Each method is compared with the
others on the same shot and seed, and only then are the results counted by group. Test, held-out
and dev shots stay apart. Labels as in 8.8: **[result file]** = read from the outputs;
**[inferred]** = from the code, config, file times or session logs.

### 9.1 Can the results be compared?

| folder | written | started | code | methods | shots | settings recorded |
|---|---|---|---|---|---|---|
| `reinit_eval/` | 19:31:47 | 17:41:35 | as of 17:39:31, unchanged since | real: 12 on solberg_crash, 3 on each shot01 target; RQ4: 7 | seeds 0-1 + dev (15) | all 12 methods, `test_seeds`, `visibility_corrections` |
| `reinit_eval/no_corrections/` | 18:25:54 | 17:41:35 | same | baseline, guided, guided + reacquire on solberg_crash without the visibility corrections | none | those 3 methods |
| `reinit_eval_heldout/` | 16:17:20 | 15:20:49 | older (see below) | baseline, guided, guided + rescale (max_sv) | seeds 2-4 + dev (20) | baseline and guided only |
| `reinit_eval_heldout_reacquire/` | 18:36:02 | 17:41:35 | same as `reinit_eval/` | guided + reacquire | seeds 2-4 + dev (20) | that method, `test_seeds` [2, 3, 4] |

- **Code version of the held-out run.** [inferred] `eval_reinit.py`, `real.py`, `monitor.py`,
  `reacquire.py` and the config all changed after its launch. The only file whose last change
  falls inside the run is `scripts/run_real_shot.py`, which the evaluation does not import. File
  times cannot show a file that was edited during the run and again later. The worker processes
  load the code when the run starts, so the run used one version: the code at its launch.
- **Complete.** [result file] Every table has every method on every shot, with no duplicate rows
  and no missing key metric. Every row of each `losses.csv` belongs to a result row.
- **Seeds.** [inferred] The shot names carry only the seed index (`s0`-`s4`). The random seeds
  themselves follow from `rq4` in the config and `synthetic_shots()`: 4, 1004, 2004, 3004 and 4004
  for the test seeds, and 5 for the dev shot.
- **Run identity.** [inferred] No result file names a code version, a config path or a start time.
  Start times come from the session logs and code versions from file times. The `run.log` in
  `no_corrections/` and in `reinit_eval_heldout_reacquire/` is left over from an earlier start
  (16:31) and does not describe these results.
- **Same frames within a run.** Every method on a shot renders through the same `frames()`
  closure, reseeded before each pass.
  - Baseline vs guided: the frame hashes were identical on all 15 shots in the 13:02 check, and
    the counts were reproduced 30 of 30 (8.2).
  - Rescale and re-acquisition: the same frames are inferred from the code; their frames were
    not hashed.
- **Across runs.** On seeds 2-4, baseline / guided / rescale come from the 16:17 run and
  re-acquisition from the 18:36 run, so two code versions are paired.
  - [result file] The 5 dev shots match exactly between the runs: 19 columns for baseline,
    guided and rescale; 23 for re-acquisition.
  - [inferred] On the 15 held-out test shots, that the old run's baseline / guided / rescale
    behave like today's code is inferred, not shown.
- **Settings.** [result file] The recorded settings equal today's config, including the held-out
  run's baseline and guided monitor and tracker settings. Gaps:
  - The held-out run's rescale settings and every re-acquisition setting of that run are not
    recorded. Its rows also lack `reinit_frames` and the resume columns.
  - [inferred] The registration settings are known only from the code and config (8.8).
- **So:** the results support comparisons within a shot in the main run. The held-out shots
  support them too, with the cross-run caveat above. Nothing below compares across shots or seeds.

### 9.2 Per-shot evidence (adds to 8.6)

Cells read baseline / guided / guided + rescale (max_sv) / guided + reacquire.

- **composition:** re-inits + hidden spans added by the simulated reviewer.
- **measured:** boxed check frames measured without review, with the number of boxed check frames
  after "of".
- **hidden car measured:** frames with the car more than 50 % hidden that are still measured,
  without review -> after review.
- **true stops:** true stops found, out of those Stage D counts (it counts only stops the track
  covers), without review. After review, every method finds 2 of 2 on every shot.

8.6 has interventions, wrong check frames, false stops, resumes and rescale restarts. Wrong
check frames are 0 on every bridge shot with re-acquisition, while all boxed check frames are
measured. So every resumed box was within 0.5 box of the truth, at 1/3-3x its size, on every
check frame.

Test seeds 0-1:

| shot | composition | measured, no review | hidden car measured | true stops, no review |
|---|---|---|---|---|
| bridge 1 s, seed 0 | 1+0 / 1+0 / 1+0 / 0+0 | 25 / 25 / 25 / 116 of 116 | 3->3 / 3->3 / 3->3 / 3->3 | 0 of 0 / 0 of 0 / 0 of 0 / 2 of 2 |
| bridge 1 s, seed 1 | 2+0 / 2+0 / 2+0 / 0+0 | 25 / 25 / 25 / 116 of 116 | 2->2 / 2->2 / 2->2 / 2->2 | 0 of 0 / 0 of 0 / 0 of 0 / 2 of 2 |
| bridge 2 s, seed 0 | 1+0 / 1+0 / 1+0 / 0+0 | 25 / 25 / 25 / 112 of 112 | 3->3 / 3->3 / 3->3 / 3->3 | 0 of 0 / 0 of 0 / 0 of 0 / 2 of 2 |
| bridge 2 s, seed 1 | 1+0 / 1+0 / 1+0 / 0+0 | 25 / 25 / 25 / 112 of 112 | 3->3 / 3->3 / 3->3 / 3->3 | 0 of 0 / 0 of 0 / 0 of 0 / 2 of 2 |
| bridge 3 s, seed 0 | 1+0 / 1+0 / 1+0 / 0+0 | 25 / 25 / 25 / 108 of 108 | 2->2 / 2->2 / 2->2 / 2->2 | 0 of 0 / 0 of 0 / 0 of 0 / 2 of 2 |
| bridge 3 s, seed 1 | 1+0 / 1+0 / 1+0 / 0+0 | 25 / 25 / 25 / 108 of 108 | 3->3 / 3->3 / 3->3 / 3->3 | 0 of 0 / 0 of 0 / 0 of 0 / 2 of 2 |
| zoom 0.2 /s, seed 0 | 1+0 / 1+0 / 0+0 / 1+0 | 120 / 120 / 120 / 120 of 120 | 0->0 everywhere | 2 of 2 everywhere |
| zoom 0.2 /s, seed 1 | 0+0 / 0+0 / 2+0 / 0+0 | 120 / 120 / 120 / 120 of 120 | 0->0 everywhere | 2 of 2 everywhere |
| zoom 0.4 /s, seed 0 | 1+0 / 1+0 / 1+0 / 1+0 | 120 / 120 / 120 / 120 of 120 | 0->0 everywhere | 2 of 2 everywhere |
| zoom 0.4 /s, seed 1 | 0+0 / 0+0 / 0+0 / 0+0 | 120 / 120 / 120 / 120 of 120 | 0->0 everywhere | 2 of 2 everywhere |

Test seeds 2-4 (baseline / guided / rescale from the 16:17 run, re-acquisition from the 18:36
run):

| shot | composition | measured, no review | hidden car measured | true stops, no review |
|---|---|---|---|---|
| bridge 1 s, seed 2 | 1+0 / 1+0 / 1+0 / 0+0 | 25 / 25 / 25 / 116 of 116 | 3->3 / 3->3 / 3->3 / 3->3 | 0 of 0 / 0 of 0 / 0 of 0 / 2 of 2 |
| bridge 1 s, seed 3 | 1+0 / 1+0 / 1+0 / 0+0 | 25 / 25 / 25 / 116 of 116 | 3->3 / 3->3 / 3->3 / 3->3 | 0 of 0 / 0 of 0 / 0 of 0 / 2 of 2 |
| bridge 1 s, seed 4 | 1+0 / 1+0 / 1+0 / 0+0 | 25 / 25 / 25 / 116 of 116 | 2->2 / 2->2 / 2->2 / 2->2 | 0 of 0 / 0 of 0 / 0 of 0 / 2 of 2 |
| bridge 2 s, seed 2 | 1+0 / 1+0 / 1+0 / 0+0 | 25 / 25 / 25 / 112 of 112 | 3->3 / 3->3 / 3->3 / 3->3 | 0 of 0 / 0 of 0 / 0 of 0 / 2 of 2 |
| bridge 2 s, seed 3 | 1+0 / 1+0 / 1+0 / 0+0 | 25 / 25 / 25 / 112 of 112 | 3->3 / 3->3 / 3->3 / 3->3 | 0 of 0 / 0 of 0 / 0 of 0 / 2 of 2 |
| bridge 2 s, seed 4 | 1+0 / 1+0 / 1+0 / 0+0 | 25 / 25 / 25 / 112 of 112 | 2->2 / 2->2 / 2->2 / 2->2 | 0 of 0 / 0 of 0 / 0 of 0 / 2 of 2 |
| bridge 3 s, seed 2 | 1+0 / 1+0 / 1+0 / 0+0 | 25 / 25 / 25 / 108 of 108 | 3->3 / 3->3 / 3->3 / 3->3 | 0 of 0 / 0 of 0 / 0 of 0 / 2 of 2 |
| bridge 3 s, seed 3 | 1+0 / 1+0 / 1+0 / 0+0 | 25 / 25 / 25 / 108 of 108 | 3->3 / 3->3 / 3->3 / 3->3 | 0 of 0 / 0 of 0 / 0 of 0 / 2 of 2 |
| bridge 3 s, seed 4 | 1+0 / 1+0 / 1+0 / 0+0 | 25 / 25 / 25 / 108 of 108 | 2->2 / 2->2 / 2->2 / 2->2 | 0 of 0 / 0 of 0 / 0 of 0 / 2 of 2 |
| zoom 0.2 /s, seed 2 | 1+0 / 1+0 / 0+0 / 1+0 | 120 / 120 / 120 / 120 of 120 | 0->0 everywhere | 2 of 2 everywhere |
| zoom 0.2 /s, seed 3 | 1+0 / 1+0 / 0+0 / 1+0 | 120 / 120 / 120 / 120 of 120 | 0->0 everywhere | 2 of 2 everywhere |
| zoom 0.2 /s, seed 4 | 0+0 / 0+0 / 1+0 / 0+0 | 120 / 120 / 120 / 120 of 120 | 0->0 everywhere | 2 of 2 everywhere |
| zoom 0.4 /s, seed 2 | 2+0 / 2+0 / 1+0 / 2+0 | 120 / 120 / 120 / 120 of 120 | 0->0 everywhere | 2 of 2 everywhere |
| zoom 0.4 /s, seed 3 | 2+0 / 2+0 / 1+0 / 2+0 | 120 / 120 / 120 / 120 of 120 | 0->0 everywhere | 2 of 2 everywhere |
| zoom 0.4 /s, seed 4 | 1+0 / 1+0 / 0+0 / 1+0 | 120 / 120 / 120 / 120 of 120 | 0->0 everywhere | 2 of 2 everywhere |

Dev shot (development data):

| shot | composition | measured, no review | hidden car measured | true stops, no review |
|---|---|---|---|---|
| bridge 1 s | 1+1 / 1+1 / 1+1 / 1+1 | 48 / 43 / 43 / 116 of 116 | 24->5 / 11->5 / 11->5 / 11->5 | 1 of 1 / 1 of 1 / 1 of 1 / 2 of 2 |
| bridge 2 s | 1+0 / 1+0 / 1+0 / 0+0 | 43 / 43 / 43 / 112 of 112 | 3->3 / 3->3 / 3->3 / 3->3 | 1 of 1 / 1 of 1 / 1 of 1 / 2 of 2 |
| bridge 3 s | 1+1 / 1+0 / 1+0 / 0+0 | 43 / 43 / 43 / 108 of 108 | 55->5 / 4->4 / 4->4 / 4->4 | 1 of 1 / 1 of 1 / 1 of 1 / 2 of 2 |
| zoom 0.2 /s | 0+0 everywhere | 120 / 120 / 120 / 120 of 120 | 0->0 everywhere | 2 of 2 everywhere |
| zoom 0.4 /s | 0+0 everywhere | 120 / 120 / 120 / 120 of 120 | 0->0 everywhere | 2 of 2 everywhere |

On the dev bridge at 1 s, re-acquisition keeps 2 interventions but moves the re-init from 282 to
390.

Re-acquisition ablations, seeds 0-1 and dev only (not run on seeds 2-4). Cells read
guided + reacquire / template only / motion only / no colour check:

| shot | interventions | wrong / measured, no review | resumes, no review |
|---|---|---|---|
| bridge 1 s, seed 0 | 0 / 1 / 0 / 0 | 0/116 / 0/25 / 0/116 / 0/116 | 1 / 0 / 1 / 1 |
| bridge 1 s, seed 1 | 0 / 2 / 0 / 0 | 0/116 / 0/25 / 0/116 / 0/116 | 1 / 0 / 1 / 1 |
| bridge 2 s, seed 0 | 0 / 1 / 0 / 0 | 0/112 / 0/25 / 0/112 / 0/112 | 1 / 0 / 1 / 1 |
| bridge 2 s, seed 1 | 0 / 1 / 0 / 0 | 0/112 / 0/25 / 0/112 / 0/112 | 1 / 0 / 1 / 1 |
| bridge 3 s, seed 0 | 0 / 1 / 0 / 0 | 0/108 / 0/25 / 0/108 / 0/108 | 1 / 0 / 1 / 1 |
| bridge 3 s, seed 1 | 0 / 1 / 0 / 0 | 0/108 / 0/25 / 0/108 / 0/108 | 1 / 0 / 1 / 1 |
| zoom, 4 test shots | equal to guided in every column | | 0 |
| dev bridge 1 s | 2 / 2 / 2 / 2 | 1/116 / 1/43 / 1/116 / 1/116 | 1 / 0 / 1 / 1 |
| dev bridge 2 s | 0 / 1 / 0 / 0 | 0/112 / **13/106** / 0/112 / 0/112 | 1 / 1 / 1 / 1 |
| dev bridge 3 s | 0 / 1 / 0 / 0 | 0/108 / **22/108** / 0/108 / 0/108 | 1 / 1 / 1 / 1 |
| dev zoom, 2 shots | equal to guided in every column | | 0 |

Real shots ([result file] `reinit_eval/summary.json`; the reference is Claude's draft):

| shot, method | interventions (re-inits + spans) | wrong / measured / boxed, no review | missed checks, no review | resumes, no review / reviewed (first frames) | rescale restarts | reviewer's own 11 still needed | reviewer-hidden frames flagged (TP / FP / FN of 53) |
|---|---|---|---|---|---|---|---|
| solberg, baseline | 9 (7 + 2) | 15 / 17 / 35 | 18 | none / none | 0 | 7 | 0 / 0 / 53 |
| solberg, guided | 7 (7 + 0) | 1 / 3 / 35 | 32 | none / none | 0 | 5 | 52 / 3 / 1 |
| solberg, guided + reacquire | 5 (4 + 1) | 13 / 26 / 35 | 9 | 72, 212 / 158, 172, 201 | 0 | 5 | 15 / 3 / 38 |
| solberg, guided + rescale (max_sv) | 8 (7 + 1) | 1 / 3 / 35 | 32 | none / none | 1 | n/a | 52 / 15 / 1 |
| solberg, guided + rescale (area) | 10 (9 + 1) | 4 / 13 / 35 | 19 | none / none | 12 | n/a | 52 / 22 / 1 |
| solberg, rescale + refinement | 7 (7 + 0) | 1 / 3 / 35 | 32 | none / none | 2 | n/a | 52 / 15 / 1 |
| solberg, guided + coasting | 8 (7 + 1) | 1 / 3 / 35 | 32 | none / none | 0 | n/a | 52 / 15 / 1 |
| solberg, overlays not painted | 7 (7 + 0) | 1 / 3 / 35 | 32 | none / none | 0 | n/a | 52 / 3 / 1 |
| solberg, rescale only, no new checks | 9 (7 + 2) | 15 / 17 / 35 | 18 | none / none | 4 | n/a | 0 / 0 / 53 |
| solberg, reacquire: template only | 7 (6 + 1) | 1 / 3 / 35 | 32 | none / 159 | 0 | n/a | 52 / 3 / 1 |
| solberg, reacquire: motion only | 5 (4 + 1) | 13 / 26 / 35 | 9 | 72, 212 / 158, 172, 201 | 0 | n/a | 15 / 3 / 38 |
| solberg, reacquire, no colour check | 6 (4 + 2) | 13 / 26 / 35 | 9 | 72, 212 / 157, 201 | 0 | n/a | 8 / 0 / 45 |
| solberg without the visibility corrections: baseline / guided / reacquire | 9 / 7 / 6 (5 + 1) | | | | | | |
| shot01, shot01_pack, shot01_green_pair: baseline / guided / reacquire | 0 everywhere | 0 / all of 29, 11, 7 | 0 | none | 0 | n/a | n/a |

How accurate the resumed boxes are on solberg_crash cannot be read from the result files, which
store no per-frame box errors. Section 7.3 has the re-acquisition session's own measurements:
- 0.28 box off at frame 160, and 0.10-0.24 at 208-222, in the reviewed run;
- the box lagging 0.45-0.56 behind the car after the unreviewed resume at 72;
- the resume at 172 landing on the vegetation, withdrawn from 177 by `parked`.

### 9.3 By group

Each cell gives the per-shot outcome: better, worse, the same, or not enough evidence. The
comparisons are guided against baseline, rescale against guided, and reacquire against guided.

| group | role | guided vs baseline | rescale vs guided | reacquire vs guided |
|---|---|---|---|---|
| test seeds 0-1 (10 shots) | test; `max_decel` was chosen on these seeds, so they are not independent for it | the same on all 10 | bridge: the same on 6. Zoom: better on 2 (0.2 /s seed 0: 1 / 40 -> 0 / 0; 0.4 /s seed 0: 17 -> 1 wrong), worse on 1 (0.2 /s seed 1: 0 / 0 -> 2 / 6), the same on 1 | bridge: better on 6 (1-2 -> 0 interventions; 25 -> all measured, none wrong; stops covered 0 -> 2, both found). Zoom: the same on 4 |
| test seeds 2-4 (15 shots) | held out for `max_decel` and the other monitor checks; not for re-acquisition's `min_size`, chosen on seed 2 | the same on all 15 | bridge: the same on 9. Zoom: better on 5, worse on 1 (0.2 /s seed 4: 0 / 0 -> 1 / 5) | bridge: better on 9 (as above). Zoom: the same on 6 |
| dev shot (5 shots) | development | better on bridge 1 s (wrong 9 -> 1, hidden measured 24 -> 11, false stop 1 -> 0, interventions 2 = 2) and bridge 3 s (2 -> 1; 8 -> 0; 55 -> 4; 1 -> 0); the same on 3 | the same on 5, plus 25 or 61 restarts on the zoom shots | better on bridge 2 s and 3 s (1 -> 0); bridge 1 s the same (2 = 2); zoom the same |
| solberg_crash | development, in-sample, draft reference | better on interventions (9 -> 7) and wrong boxes (15 -> 1), but far fewer frames measured without review (17 -> 3) | worse (7 -> 8; flagged frames outside the spans 3 -> 15) | not enough evidence: 7 -> 5 interventions, but wrong boxes without review 1 -> 13 and hidden-frame flags 52 -> 15 of 53; tied on the reviewer's own 11 (5 = 5); 6 without the corrections |
| shot01 x3 | regression check; reference = the old front end's boxes; no occlusion | the same (0) | not run | the same (0, no resume) |

### 9.4 Answers

1. **Which improvements hold shot by shot?**
   - Only re-acquisition on the synthetic bridge occlusion. All 15 test bridge shots (seeds 0-4)
     drop from 1-2 interventions to 0, and so do 2 of the 3 dev bridge shots.
   - On each of them, every boxed check frame is measured without review and none is wrong. The
     unreviewed run then covers and finds both true stops.
   - Motion differencing carries this: "motion only" equals the full method on every shot, and
     "template only" never resumes on a test shot.
   - Nothing else holds across shots. Guided's checks change nothing on the 25 test shots and help
     only on 2 dev shots and on solberg_crash, where the thresholds were designed. Rescaling has
     fewer wrong boxes on 7 of the 10 test zoom shots, but more on 2, and it is worse on
     solberg_crash.
2. **Do the gains cost something?**
   - Re-acquisition on the RQ4 shots: no more wrong boxes, hidden-car measurements or false stops
     on any shot.
   - Re-acquisition on solberg_crash, without review:
     - wrong boxes rise from 1 to 13 of 35;
     - the automatic "car not visible" spans cover 15 of the reviewer's 53 hidden frames instead
       of 52;
     - the resume into the vegetation at 172 is withdrawn only by the lock-on check.
   - The template-only ablation resumes on the wrong box on 2 dev shots (13 and 22 wrong check
     frames).
   - Guided on solberg_crash: fewer wrong boxes, but also far fewer measurements without review.
   - Rescaling: 25 or 61 automatic restarts per zoom shot, more wrong boxes on 2 test zoom shots,
     and on solberg_crash one more intervention and 12 more flagged frames outside the spans.
   - **Runtime: not established by these files.** Each row's runtime covers all of its review
     rounds while other jobs ran, and re-acquisition rows run faster largely because they need
     fewer rounds. The 2-4x slower pass on solberg_crash in 7.3 comes from separate runs.
3. **Does re-acquisition save work, or turn re-inits into boxes to check?**
   - On the synthetic bridge it saves work: the re-init goes, and the resumed box is right on
     every check frame.
   - On solberg_crash it partly converts work: 3 fewer re-inits but one more hidden span, and 13
     wrong check frames without review. With the reviewer's own interventions it is a tie (5 of
     11 for both), and without Claude's three visibility corrections the count is 6.
   - On real footage, then, the saving holds only if someone still checks every resumed track.
     The work moves from drawing boxes to checking automatic ones.
4. **Which conclusions hold only on synthetic data or on one development clip?**
   - Synthetic only: re-acquisition's clean gain and rescaling's gains on zoom.
   - Development data only: the lock-on check's gains (the dev bridge shots and solberg_crash) and
     every solberg_crash count (9 -> 7 -> 5).
5. **Is there enough evidence to claim the method generalises to other race footage? No.**
   - The real-footage evidence is one unlicensed clip, with the thresholds fitted to it and a
     draft reference.
   - shot01 has no occlusion and needs no intervention from any method.
   - The synthetic shots share one background and one car sprite, use programmed occluders, and
     have no other car near the target.
   - A claim needs an independent evaluation on licensed race footage, with occlusions, look-alike
     cars and references checked by people.

### 9.5 Where this applies

- **Candidates, not verdicts.** Stop candidates, flagged losses and automatic resumes are items for
  human review. None of them is a verified incident, and nothing here judges an accident.
- **The solberg_crash reference is a draft.** `frames.csv`, `events.csv`, `check_boxes.csv` and
  `visibility_corrections.csv` are Claude's drafts and still need human review. The
  re-acquisition count depends on the corrections (5 with them, 6 without). The project member
  decided to keep applying them (2026-10-15).
- **Synthetic tests do not stand in for real ones.** They cannot replace an independent
  evaluation on licensed real race footage.
- **The held-out files are incomplete.** `reinit_eval_heldout/summary.json` records neither the
  rescale method's settings nor any re-acquisition setting, and its rows lack `reinit_frames`
  and the resume columns. No result file records a code version, config path, start time or
  registration setting. Two folders hold stale `run.log` files (9.1).
- **Some test seeds were used for tuning.** Seeds 0-1 chose `max_decel`, and seed 2 chose
  re-acquisition's `min_size`. They are not strictly independent checks of those two settings.
- **Coarse counts.** Synthetic check frames come every 0.25 s and solberg_crash check frames are
  sparse, so counts on solberg_crash resolve only about +-1 intervention.
