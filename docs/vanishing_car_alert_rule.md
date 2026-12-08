# Vanishing-car alert: rule draft

Date: 2026-10-15. Status: **draft for discussion, not implemented.** No code, configuration or
threshold was changed for it and nothing was run. Every threshold below is a starting value taken
from existing modules; it must be set on development clips only.

**Confirmed by the project member (Yuxuan Wei), 2026-10-15: the classification principle.**
A lost track is one of:
- class A: still on the road and leaving at the frame edge;
- class B: vanishing inside the picture after the car had left the road;
- class C: cause unclear, from occlusion, a cut or tracker failure. It is marked "uncertain" and is
  never called an accident.

**Still a draft, not confirmed:** the evidence fields (section 3), the test order and the
conditions (section 4), every threshold, and class D ("out of sight on the road"). Recorded as row
R33 of `人工标注/专项事件标注/solberg_crash/annotation_review.csv`.

**An alert is a candidate risk for human review, not an accident verdict.** A lost track or a car
that is temporarily out of sight is a fact about the tracker and the picture. It does not establish
that an accident happened. A confirmed accident needs a person who has looked at the footage.
Related: the Solberg annotation review ([solberg_annotation_review.md](solberg_annotation_review.md),
table `人工标注/专项事件标注/solberg_crash/annotation_review.csv`) and the off-road rule
([solberg_crash_findings.md](solberg_crash_findings.md), section 4).

## 1. What the project already provides

| Input | Where | What it gives the rule |
|---|---|---|
| Loss of the track and its reason | `tracking/monitor.py` (`real.monitor`) | `csrt_fail` (after `lost_after_s` 0.5 s of failures), `at_border` (box within `border_margin_px` 3 px of the frame edge), `parked` (box moves with the scenery), `occluded` (colours change against the recent appearance), `on_overlay` (box on a broadcast graphic), and `hidden` (a reviewer's span). The soft flags `size_change`, `jump`, `appearance` and `gated` are logged only. |
| Local motion and car size | `tracking/monitor.py`, `tracking/guided.py` | Box centres carried into the current frame by H_{t<-t-1}; distances in car sizes, sqrt(w h) times the background zoom (`max_sv`) |
| Position against the road | `pipeline/offtrack.py`, `events/offtrack_rule.py` (`offtrack`) | Signed distance `d` of the ground point to the mapped road, in car sizes (> 0 outside). Valid only when a road keyframe serves the frame (within `max_chain_frames` 120) and the registration chain is sound (`min_chain_quality` 0.7). Hysteresis rule with `tol_out` / `tol_back` 0.15, `min_out_s` 0.2 and `min_back_s` 0.4. |
| Re-acquisition | `tracking/reacquire.py` (`real.reacquire`) | Searches again after `csrt_fail`, `parked`, `occluded`, `on_overlay` and `hidden`, but not after `at_border`. Gives up after `max_lost_s` 4 s. Never resumes on a stationary car. |
| Registration quality | front end (`q_c1_*`) | Frame-to-frame inlier ratio and residual: the only signals for a camera cut or a degraded picture |

**What is missing.** No module detects a shot change or measures image quality directly. The road
exists only where a person annotated keyframes. Without a road map, the rule cannot say whether a
car was on the road.

## 2. Definitions

- **Loss episode.** Starts at the loss onset `f_loss`: the first frame in the LOST state, or the
  flag's onset for `parked` / `occluded`, whose measurements are withdrawn from there. It ends at
  the next re-acquisition (automatic or by a reviewer) or at the end of the clip.
- **Last reliable frame `f_r`.** The latest frame before `f_loss` that meets all of these:
  - the car is measured (TRACKING) and CSRT reports success;
  - no soft flag fired in `[f_r - 2, f_r]`;
  - the frame-to-frame registration step is sound (inlier ratio >= 0.5).

  The search goes back at most 0.5 s. If no frame qualifies, the episode has no reliable last
  position.
- **Car size `s`.** sqrt(w h) of the box at `f_r`. All distances below are in car sizes.

## 3. Evidence recorded for every loss episode

| Field | Meaning | Source |
|---|---|---|
| `f_loss`, `t_loss`, `loss_reason` | onset and the monitor's reason, plus soft flags fired in the last 0.5 s | monitor |
| `f_r`, `box_r`, `ground_r`, `gap_s` | last reliable frame, its box and ground point (`lower_centre`), and the time from `f_r` to `f_loss` | front end |
| `edge_distance`, `edge_side` | shortest distance from the box at `f_r` to the frame boundary, and which side | geometry |
| `exit_predicted`, `time_to_edge_s` | whether the box, extrapolated with its image-plane velocity (car plus camera), crosses the frame boundary by `t_loss + 0.2 s`; and the time it needs to reach that edge | front end, last 0.3 s |
| `road_valid`, `d_road` | whether a road keyframe serves `f_r` with a sound chain, and the signed distance of `ground_r` to the road (> 0 outside) | offtrack |
| `road_trend`, `crossing_frame` | slope of `d` over the last 0.5 s (car sizes/s), and the frame where `d` crossed 0 outwards, if it did | offtrack |
| `offtrack_open` | whether an off-road candidate is open at `f_r` | offtrack rule |
| `velocity`, `heading_vs_road`, `speed_ratio` | velocity against the background (car sizes/s), angle between the heading and the local road direction, and median speed over the last 0.2 s / over the 0.5 s before | monitor |
| `quality` | high / medium / low, from: the lowest registration inlier ratio in `[f_r, f_loss]`, chain quality, the share of the box on an overlay, the CSRT success streak before `f_r`, and a cut suspected (registration fit failed, or inlier ratio < 0.3 within 2 frames of `f_loss`) | front end |
| `outcome` | re-acquired at (frame), on or off the road, moving or stationary; or `open` | re-acquisition, reviewer |
| `reviewer_label`, `reviewer` | the person's class and notes; empty until reviewed | review |

## 4. Classes and the order they are tested in

The tests run in this order, and the first one that matches decides.

1. **C, cause uncertain (evidence gate).** Any one of these sends the episode to C:
   - no reliable last position within 0.5 s;
   - a cut suspected, or the registration fit failed in `[f_r, f_loss]`;
   - `loss_reason = on_overlay`;
   - `quality = low`.

   C means the picture does not allow a judgement. It goes to a reviewer at low priority.
2. **A, ordinary exit from view.** All of:
   - the car reached the edge: `loss_reason = at_border`, or `exit_predicted`;
   - it was moving towards that edge: positive velocity component towards `edge_side`;
   - it was on the road: `road_valid` and `d_road <= tol_out` (inside, or at most at the edge);
   - no soft flag in the last 0.5 s.

   A raises **no alert**; the episode is logged. If the road is unknown (`road_valid` false), the
   episode goes to C instead. It must not be assumed to be on the road.
3. **B, suspected abnormal disappearance: ALERT.** Both of:
   - the loss happened in the interior: `edge_distance >= 1.0` car size and no `exit_predicted`;
   - the car was leaving or had left the road (`road_valid` holds): `d_road > tol_out` at `f_r`;
     or `offtrack_open`; or an outward crossing within the last 0.5 s (`d` rose from below
     `-tol_back` to above 0, or `road_trend > 0` with `d_road > -tol_back`).

   Priority:
   - **high** when the speed dropped sharply (`speed_ratio < 0.25`) or the reason is `parked` /
     `occluded` right after an outward crossing;
   - **medium** otherwise.
4. **D, out of sight on the road: no alert.** The loss is in the interior, `d_road <= -tol_back`
   and there is no outward trend. This is a bridge, a tree over the road, or the tracker losing a
   car that is still on the road. The episode is watched. If the car is not re-acquired within
   `max_lost_s` (4 s), it moves to C for a reviewer, not to B: a car that vanishes on the road is
   not evidence that it left the road.
5. **C, otherwise.** For example:
   - the ground point sits inside the hysteresis band (`|d_road| <= 0.15`) with no clear trend;
   - the box at `f_r` is between 0.5 and 1.0 car sizes from the edge and its direction is unclear;
   - the reason and the trajectory contradict each other.

**After an alert.** A B alert stays a candidate until a person reviews it. The outcome updates it
but never confirms it:
- re-acquired moving on the road: "temporary disappearance";
- re-acquired off the road, or stationary: link it to the off-road and stop candidates;
- not re-acquired: "open".

Alerts that fall inside one open off-road candidate count as one incident.

**Starting values.** These are not tuned; set them on development clips only, never on test clips.

| Parameter | Start | Taken from |
|---|---|---|
| interior margin | 1.0 car size | new; about 2.7 m for a WRC car |
| exit horizon | 0.2 s | new; one `min_out_s` |
| last-reliable look-back | 0.5 s | `lost_after_s` |
| `tol_out`, `tol_back` | 0.15 car sizes | `offtrack` |
| trend window | 0.5 s | new |
| chain quality / step inlier ratio | 0.7 / 0.5 | `offtrack` |
| cut suspected | fit failure or inlier ratio < 0.3 | new; the lowest step on solberg_crash is 0.58 |
| watch time for D | 4 s | `real.reacquire.max_lost_s` |

## 5. How to evaluate it (plan; not run)

- **Unit:** the loss episode.
- **Reference:** a person labels each episode without seeing the rule's output. The labels are
  ordinary exit, left the road / crash, out of sight on the road, or cause unclear, plus the
  visibility and road context. A second person labels a subset, to measure agreement (Cohen's
  kappa).
- **Metrics:**
  - the confusion matrix of A / B / C / D against the reference;
  - B's precision and recall per episode and per incident (after merging);
  - false alerts per hour of footage;
  - the delay from the reference departure, or the loss, to the alert;
  - the share of episodes sent to C, reported against the quality thresholds, so that abstaining
    is visible rather than hidden.
- **Data:**
  - licensed clips, split by clip and by event, never by frame;
  - thresholds chosen on development clips; test clips not looked at until the end;
  - results reported per clip as well as pooled;
  - the set must contain ordinary exits on the road, cars out of sight on the road (bridges,
    trees), off-road excursions that continue, crashes, cuts, overlays and screen-recording
    artefacts.
- **What must not happen:** tuning on the clip being reported; describing a B alert as an
  accident.

## 6. A walk-through on the existing material (by hand; not a measurement)

| Episode | Last reliable frame and position | Reason | Edge distance | Road | Rule | What the frames show (Claude's review) |
|---|---|---|---|---|---|---|
| shot01, frame 346 (14.42 s) | 345, on the straight, moving right at 26 px/frame (about 16 car sizes/s) | `at_border` | 22 px (about 0.6 car sizes) at 345; 251 px at 336 | **no road map for shot01** | **C** (road unknown), although it looks like A | The tracked car drives out of the right edge on the track |
| solberg_crash, frames 137-144 | 136, on the field, off the road | `csrt_fail` (declared lost at about 150) | 718 px = 15 car sizes | off-road candidate open since 112 | **B** | The car passes a dark band of vines and is seen again at 145 (review R06) |
| solberg_crash, frames 166-197 | 164, on the field | `parked` (onset 166) | 779 px = 9 car sizes | off-road candidate open | **B** | Hidden in vegetation; it comes out at the lower bend from 198 |
| solberg_crash, frames 260-266 | 257 (the box at 258 is wrong, review R18) | `occluded` (onset 260) | 477 px = 2.1 car sizes | off-road candidate open | **B** | Under foliage; seen again at the tree trunk from about 267 |

The three Solberg alerts fall inside one off-road candidate, so they make one incident. Every one of
them is right about the context: the car was off the road. But each disappearance was caused by
vegetation, and the car came back each time. The alert says "the car vanished off the road, have a
look", not "it crashed".

This material has gaps:
- The Solberg clip has no ordinary edge exit, no D and no cut (review R27 and R28), so it cannot
  test those branches.
- shot01 shows that class A needs a road map: without one the rule must abstain.
- shot01's licence is still to be confirmed (`data/SOURCES.md`).
- solberg_crash is unlicensed, the thresholds of its modules were fitted on it, and its annotation
  is a draft.

## 7. Limits of this draft

- Not implemented and not tested. The starting values come from other modules and are untested
  for this purpose.
- **The road map is manual.** The road comes from annotated keyframes. A deployed system would need
  road segmentation, with its own error, and the rule would inherit that error.
- **Edge prediction is noisy.** It uses image-plane motion, which includes the camera's own motion.
  On a camera that follows the car, the time to the edge is short-lived and noisy.
- **The ground point is approximate,** to about +-0.2 car widths. Near the road edge, the B / D / C
  decision therefore falls inside the hysteresis band (see Solberg review R13 to R16).
- **No labelled data exists yet.** There are no labels per loss episode, so the evaluation plan in
  section 5 cannot run.
