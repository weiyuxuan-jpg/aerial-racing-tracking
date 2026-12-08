# solberg_crash: what the pipeline did, and what to change next

Date: 2026-10-15. Clip: `素材/航拍冲出赛道.mp4`, a screen recording of a WRC broadcast (RTBF,
Dailymotion player). **Not licensed** for this project (see `data/SOURCES.md`): use it as a
pipeline demonstration and fault finder only, never as evidence of reliability or in published
figures. One accident clip can show how the pipeline breaks; it cannot show that it works.

## 1. Reading the video (step 1)

- The recording is 2940x1912 at 34.13 Hz, 735 frames (21.5 s). It contains a paused start
  (0-3.75 s), a paused end (from 20.4 s), and repeated captures. The screen recorder runs at 34 Hz
  while the player shows the source unevenly, so many frames are copies of the previous one.
- Time base: each source frame moves the scene by the same amount whether it was captured 1, 2 or
  3 times, so the source frames are evenly spaced in real time. The player's time label (read on 16
  frames) fits **25 fps exactly** once near-identical captures (< 5 % of pixels changed) are
  treated as repeats: 330 source frames = 13.2 s of footage.
- `scripts/make_analysis_copy.py` writes `data/raw/solberg_crash.mp4`: each source frame once (the
  last capture of each, never a half-updated one), re-timed at 25 fps, with player chrome and time
  labels cropped (rows 156-1780). `data/raw/solberg_crash_frames.csv` maps every frame back to the
  recording. Original 4.5 s = analysis frame 11 (not 24: the task assumed the 34 fps recording
  without removing repeats). Original 11.5-15 s = frames 114-194.

## 2. Tracking (step 2)

- Init at frame 11 (original 4.5 s), box [1568, 888, 176, 114] (drawn from zoomed frames with the
  same config writer as `pick_box.py --write`, since its OpenCV window cannot be driven here).
- Without help, CSRT drifts within 1 s and moves onto the spectators by 2.4 s: the camera zooms
  out ~2.4x and CSRT never shrinks its box. Later its shadow locks onto the RTBF logo.
- Same car followed through the whole clip with **9 reviewer re-inits** (frames 20, 40, 148, 160,
  208, 240, 256, 272, 290: ~41 per minute) and **2 hidden spans** (165-207 behind vegetation,
  259-268 under foliage), where CSRT kept reporting success on bushes. `hidden_spans` is a new
  reviewer input (frames where the target is not visible: nothing is measured there).
- Stop rule: exactly one candidate (C1/C2, smoothed), 11.68-13.16 s, the car standing under the
  trees after the crash. It is a candidate, not an accident verdict; the background check could not
  tell (no empty view of that place).
- **Registration into frame 0 breaks down:** the C1 chain reaches scale 6.7, rotation -133 deg and
  shifts of 76,000 px; C2 keyframe links fall to 0.1-0.4 inlier ratio when the camera zooms 2.4x
  within 2 s; C3 loses its anchor after ~2 s. Frame-to-frame registration itself is fine (inlier
  ratio 0.65-0.99, ~1.5-2 px residual). So trajectories and speeds in frame-0 coordinates
  (`trajectory_C2.csv`, `speed_curves.png`) are meaningless for most of this clip, and the Kalman
  gate rejects them (144 frames).

## 3. Annotation (step 3)

`人工标注/专项事件标注/solberg_crash/` holds a **draft made by Claude**, not an independent human
annotation: 79 sample frames (states; 27 with car box and ground point), road polygons on 7
keyframes (semi-automatic from seed points, reviewed, uncertain edges flagged), and an events
table. The car leaves the road twice:

| Event | Frames | Analysis s | Recording s |
|---|---|---|---|
| E1 first departure (outer edge of a left-hander) | 113-213 | 4.52-8.52 | 11.37-15.53 |
| E2 back across the road (~0.3 s on tarmac) | 214-221 | 8.56-8.84 | 15.56-15.76 |
| E3 second departure into the vine rows | 224-329 | 8.96-13.16 | 15.85-20.36 |
| E4 impact, hidden under foliage (approx.) | 259-272 | 10.36-10.88 | 16.90-17.29 |
| E5 stationary after the impact | 276-329 | 11.04-13.16 | 17.40-20.36 |

Review, 2026-10-15: Claude reviewed this draft against the video, and the annotation files were
not changed. Everything is in [solberg_annotation_review.md](solberg_annotation_review.md) and
`人工标注/专项事件标注/solberg_crash/annotation_review.csv`.

The project member then confirmed five points (review section 6):
- the road boundaries;
- the recorded occlusion spans 165-207 and 259-268;
- **a brief return to the road splits the off-road event in two** (E1 and E3 are separate; A1 must
  not merge them);
- the stop-frame standard;
- the classification principle for lost tracks.

They also decided that `visibility_corrections.csv` (200, 205 and 207 partly visible) stays applied
inside the confirmed span 165-207 (review section 6, decision 6).

Still pending: the exact event bounds, and the re-measured stop frames (contact probably 269-271,
lasting stillness from 275-280, both uncertain). The vanishing-car alert rule draft is in
[vanishing_car_alert_rule.md](vanishing_car_alert_rule.md).

## 4. Road-departure candidates (step 4)

`events/offtrack_rule.py` + `pipeline/offtrack.py` + `scripts/eval_offtrack.py`. The road is
annotated on keyframes and mapped into each frame through a short frame-to-frame chain (not
through frame 0, see 2). The tracked ground point's signed distance to the road, in car sizes,
goes through a hysteresis rule (enter > 0.15 outside for 0.2 s; leave < 0.15 inside for 0.4 s;
>= 80 % valid frames; tracker-lost / hidden / unmapped frames ignored).

Result against the draft annotation (a pipeline check, not an independent evaluation):

- One candidate, frames 112-329, still open at the end. It starts **1 frame (0.04 s) before** the
  annotated first departure (3 frames before with the box bottom-centre as ground point).
- The 0.3 s crossing of the road (E2) does not end it: the rule needs 0.4 s back on the road. So it
  matches the merged accident (IoU 0.995) but, per episode, only E3; the 6 frames of the crossing
  are the only frame-level disagreements (36 TP / 6 FP / 0 FN / 7 TN on labelled frames). With 0.2
  s it splits into E1 (-1 frame) and E3 (-3 frames). Which is right is a definition to fix with
  more data, not a threshold to fit to this clip. **Decided 2026-10-15 by the project member: two
  events.** A brief return to the road ends the first off-road event, so the merged candidate at
  0.4 s does not follow the confirmed definition. The config was not changed
  (`solberg_annotation_review.md` section 6).
- No flicker near the edge: the signal crosses the hysteresis band once per transition.
- 74 % of the frames in the annotated window could be judged; the rest are hidden or lost.
- Geometry: tracked ground point within 0.2 car sizes (median 22 px) of the annotated one;
  annotated on-road points all inside the mapped road (4/4), off-road points all outside (16/16).

## 5. What to change next (step 5)

| Observation | Branch of the plan | Change |
|---|---|---|
| Chain into frame 0 degenerates; C2 keyframe links fail on fast zoom; C3 unanchored | registration / road mapping | Done for the road test: local keyframe mapping. Done for speeds and stops: local reference (section 7); adaptive C2 keyframes (section 7). The frame-0 map itself stays unusable on this clip |
| CSRT box never follows the 6x zoom; drifts onto spectators; locks onto bushes / the logo when the car is hidden | tracking and re-init | Done, see `docs/reinit_findings.md`: lock-on (`parked`) and occlusion checks, overlays painted out of CSRT's input, monitor thresholds in car sizes in local coordinates. Simulated reviewer: 9 -> 7 interventions; both hidden spans are now flagged automatically (onsets +1 and +0 frames); 5 of the reviewer's 11 interventions are still needed (7 with the old front end). Rescaling by the background's zoom is implemented but off: here the zoom at the car does not predict the car's size (oblique view, the car drives towards the camera). Still open: re-acquiring the car after it reappears (needs a detector) |
| Edge flicker | not observed | Keep the hysteresis. Decided 2026-10-15: a brief return to the road ends the event (two events), so the rule's `min_back_s` (0.4 s) does not match the definition yet; the config is unchanged |
| Stop candidate after the crash | found | Do not tune the stop rule to this clip |
| Hard braking ("急停") | separate task | Needs a reliable time base and scale; this recording is re-timed and unscaled, so no deceleration estimate from it |

## 6. Data needed before claiming anything (step 6)

At least a few licensed clips per category, split by whole clip / event (never adjacent frames of
one clip on both sides): normal cornering, running along the edge without leaving, leaving the
road and driving on, stopping without an accident. Every run of `scripts/eval_offtrack.py` appends
to `outputs/offtrack/experiment_log.csv`: accident detected, false alarms, start / end error,
share of frames judged, unclear frames, frame-level counts, parameters and annotator.

## 7. Speeds and stops in a local reference (2026-10-15)

`reference: local` in `real_shots.solberg_crash` (code: `reference/local.py`, `pipeline/real.py`
`local_results`; outputs in `outputs/real/solberg_crash/local/`). Each frame is its own reference:
the ground point of frame t-1 goes into frame t through the frame-to-frame homography
H_{t<-t-1} = H_{0<-t}^-1 . H_{0<-t-1} (the common frame 0 cancels: the steps from the stored chain
equal fresh registrations to machine precision), and displacements are divided by the car's size
in frame t, sqrt(w h) of its box. A constant-velocity Kalman filter + RTS runs on that locally
re-based track (state carried into each frame through the step's Jacobian), with q and R from
Stage C tuning relative to the car's size; the track restarts at each reviewer re-init (the box
jump there corrects CSRT's drift, it is not motion). Speeds are in car sizes / s; ~km/h use a
2.7 m car size (sqrt(3.95 x 1.82 m), DS3 WRC). The stop rule is unchanged (it only uses ratios).

Run on the front end of section 2 (plain CSRT, 9 re-inits; the zoom-aware tracker being built in
parallel changes the boxes, see below):

| | frame 0 (C2) | local (C1) |
|---|---|---|
| valid frames / segments | 150 / 48 | 235 / 13 (9 re-inits, 2 hidden spans) |
| gated measurements (back end) | 10, plus 34 filter restarts in frames 0-112 | 10 of 252 |
| measured frames before the first departure (0-112) | 0 % | 88 % |
| speed on the road, 1-2 s | none | ~155 km/h (15-16 car sizes / s) |
| braking into the bend | none | 155 -> 40 km/h, minimum at frames ~95-105 (3.8-4.2 s) |
| first departure E1 (113-213) | 41 km/h median (13 % measured) | 60 km/h median, min 29 (36 % measured) |
| road crossing E2 (214-221) | 42 km/h | 39 km/h |
| stationary E5 (276-329) | 0.6 km/h | 0.7 km/h |
| stop candidate (guarded, RTS) | 11.68-13.16 s | 10.92-13.16 s (v_min 0.012 vs v_ref 3.8 car sizes / s) |

So the local speeds are continuous wherever the car is measured and follow the visible behaviour:
fast on the road, braking into the left-hander, slower through the field and vine rows, and
standing from ~11.0 s. Where the camera is steady again (E2, E5) the frame-0 speeds agree with
the local ones; before that frame 0 has no estimate at all. The stop candidate starts 0.12 s
before the annotated stop (E5, 11.04 s, +-0.2 s). Without the restart at re-inits it started at
11.72 s: the re-init at frame 290 moves the box from CSRT's drifted spot onto the car, a jump
small enough to pass the gate, which the smoother read as a ~20 km/h blip. The background check
again finds no empty-scene view of that place (it is outside the image in every earlier frame
within reach of the frame-to-frame chain).

On shot01, where frame 0 is fine, the local speed in px/s agrees with the frame-0 speed to 0.1 %
(median ratio 0.999, RMS 10.6 px/s). The frame-0 back end is unchanged: on the same front end
shot01's trajectories, stops and summaries are byte-identical, and so is its registration.

Car size is the weak part. The registration's zoom at the car is biased on this clip: carried
from the reviewer box at frame 40 (57 px) to frame 148 it predicts 22 px, while the reviewer box
there is 44 px and, by eye, the car stays ~54 x 42 px from 70 to 130 (the frame-centre zoom is as
far off). One homography for an oblique, hilly scene follows the dominant plane, not the slope
the car is on. The car-size track (Kalman + RTS on log size) therefore treats a slowly varying
zoom bias as a state that the boxes, above all the reviewer's, estimate. A tracker that rescales
its own box by that zoom (the zoom-aware CSRT being developed) feeds the same bias back in: with
it the size at 4-5 s reads ~30 px instead of ~45 px and speeds there read ~1.5x higher (65 vs
43 km/h at 4 s). Other limits: an axis-aligned box of a diagonal car is up to 1.5x larger, and motion
towards the camera is foreshortened in this oblique view, so part of the braking (heading down
the image into the bend) may be foreshortening; km/h are +-30 %.

Adaptive C2 keyframes (`registration.keyframe_max_zoom: 0.1`, `keyframe_max_rotation_deg: 5`,
`keyframe_min_overlap: 0.8`, per shot; `direct.max_rms_px: 3.0` for this broadcast, whose
frame-to-frame residual floor is 1.5-2.3 px): 51 keyframes instead of 7, frame -> keyframe inlier
ratio median 0.42 -> 0.73 (p10 0.15 -> 0.42), frames below 0.5 204 -> 55, invalid links 260 -> 55
(low inlier ratio, few inliers; no more large corrections, low overlap or failed fits). So C2's
links recover; the chain into frame 0 does not (still 44 segments; C3 never anchors), because
after a ~130 deg orbit with a 6x zoom over an oblique plane frame 0 has no sensible coordinates
for the later frames. Steps taken from C2 are noisier than C1's (two independent registrations
per step: p95 corner difference 8 px vs C1), so C1 stays the core local condition.
