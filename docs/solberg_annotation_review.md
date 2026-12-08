# solberg_crash: review of the off-road annotation

Date: 2026-10-15. **Reviewer: Claude (AI assistant), from the video frames.** This is a second look
by the same assistant that drew the draft, **not an independent human annotation and not ground
truth.**

On the same day the project member (Yuxuan Wei) confirmed five points and then settled one
follow-up question (decision 6). They are recorded as decisions in section 6, and the stop frames re-reviewed under their standard are in section 7.
Everything else is still a suggestion pending confirmation. Each row of the table says which is
which (`human_status`, `human_decision`).

The source annotation is unchanged: `frames.csv`, `events.csv`, `visibility_corrections.csv`,
`check_boxes.csv`, `road.json` and `road_seeds.json` are as they were.

- **The review table:** [`人工标注/专项事件标注/solberg_crash/annotation_review.csv`](../人工标注/专项事件标注/solberg_crash/annotation_review.csv),
  34 rows. R01-R28 are Claude's first review; R29-R34 are the recorded decisions and the
  re-reviewed stop frames.
- **The rule they feed:** [vanishing_car_alert_rule.md](vanishing_car_alert_rule.md).

The footage is an **unlicensed** broadcast recording (`data/SOURCES.md`). No frame of it is saved in
the project: the review images stayed in a temporary folder, and spectators were not analysed.

## 1. What was checked, and how

**Materials:**
- `data/raw/solberg_crash.mp4` (analysis copy, 330 frames at 25 fps) and
  `data/raw/solberg_crash_frames.csv`. The recording times in `frames.csv` equal the map's
  `first_capture_time_s` on every row.
- `人工标注/专项事件标注/solberg_crash/`: `frames.csv`, `events.csv`, `visibility_corrections.csv`,
  `check_boxes.csv`, `road.json`, `road_seeds.json`, `road_review.jpg`, `README.md`.
- `outputs/offtrack/solberg_crash/annotation_check/` (sheets A-D).
- `outputs/real/solberg_crash/front_end.npz`: tracker boxes, frame-to-frame homographies and
  registration quality, used to place crops and map the road.
- `docs/solberg_crash_findings.md` and `docs/reinit_findings.md`.

The original screen recording (`素材/航拍冲出赛道.mp4`) was not re-read: the analysis copy and its
frame map were checked instead.

**Method:**
- **Crops:** frames read from the analysis copy and cropped along the tracker's boxes, or at fixed
  regions where the tracker had locked onto scenery. Every frame was checked at 103-121, 135-149,
  164-167, 196-199, 208-229 and 257-278; others were sampled.
- **Road:** the keyframe road polygons were drawn into each frame through the frame-to-frame chain
  (`pipeline.offtrack.road_in_frame`), with the annotated boxes and ground points on top.
- **Registration:** frame-to-frame statistics (inlier ratio, step shift and zoom) were used to check
  camera motion and cuts.
- **Edge distance:** the distance from each tracker box to the frame edge was computed.

## 2. Fields of `annotation_review.csv`

| Field | Meaning |
|---|---|
| `review_id` | R01-R28: the first review, in frame order (R26-R28 cover the whole clip). R29-R34: added 2026-10-15 after the project member's decisions |
| `item` | what is reviewed: `state`, `visibility`, `visibility_and_cause`, `box`, `road_polygon`, `event_boundary`, `event_duration`, `event_naming`, `edge_vs_interior`, `shot_change`, `recording_artefact`, `visibility_and_artefact`; and, from R29 on, `event_split`, `contact_frame`, `deceleration_onset`, `stop_frame`, `classification_principle`, `visibility_corrections` |
| `frame_start`, `frame_end` | analysis-copy frames the row covers (25 fps) |
| `analysis_s_start`, `analysis_s_end` | the same in analysis seconds (frame / 25) |
| `recording_s_start`, `recording_s_end` | time in the original screen recording (`first_capture_time_s` of the frame map) |
| `source_file` | the annotation file, or output, the row refers to |
| `current_label` | what that file says now (`none` / `not annotated` if it says nothing) |
| `suggested_label` | Claude's suggestion; `(confirm)` = agrees with the current label; `uncertain` = cannot be decided from the frames |
| `evidence` | what is seen in the frames, or measured, that supports the suggestion |
| `confidence` | `high` / `medium` / `low` for the suggestion; `uncertain` = no suggestion is made |
| `still_uncertain` | what the frames cannot settle |
| `reviewer` | who made the row: Claude's review or measurement, or `project member decision, recorded by Claude` |
| `human_status` | one of the values below |
| `human_decision` | what the project member decided for this row, in words; empty if nothing was decided |
| `decided_by`, `decision_date` | who decided and when; empty if nothing was decided |

`human_status` values:

| Value | Meaning |
|---|---|
| `pending human confirmation` | Claude's suggestion or measurement; nobody has confirmed it |
| `pending human confirmation (observation)` | the same, for an observation about the clip |
| `decided by project member` | the project member decided this point |
| `decided: suggestion not adopted` | the project member kept the existing annotation, so Claude's suggestion is not used |
| `decided: recorded span kept` | the project member confirmed the recorded span; the row agreed with it |
| `superseded by R30-R32` | replaced by the re-reviewed rows |

## 3. Findings

**Road boundaries.**
- The polygons that matter for the car follow the visible road edges well: keyframes 180, 200 and
  240, mapped into frames 158-229.
- Keyframe 130, at the first bend, has a lobe on the outer side that reaches about one car width
  into grass and dust (R03). The departure point itself follows the surface edge.
- Keyframe 150 has a spur along the spectators (R08). It is far from the car and changes nothing.
- **Decided 2026-10-15:** the project member confirmed the road boundaries as they are, so
  `road.json` stays unchanged and R03 / R08 are not adopted.

**Ground points and boxes.**
- The annotated ground points sit on the car.
- At the road crossing the ground point is good to about +-0.2 car widths, which is about +-2 frames
  of boundary timing (R13, R15).
- The box at 258 covers only the left part of the car and needs redrawing (R18). The boxes at 290
  and 300 are approximate because the car is partly behind a tree (R24).

**States.**
- 104 is already over the edge (R02).
- 116-118 are fully off the road (R05).
- 214-221: in this zoomed, oblique view the car is about as long as the road is wide, so it overlaps
  an edge on almost every frame. By the README's own definition these are `near_edge`, not
  `on_road` (R14).
- 208-209 and 225-227 are `near_edge`, and 228 is the first frame fully off the road (R12, R17).

**Visibility and last visible frames:**

| Draft | Review |
|---|---|
| 139-147 unclear, "fast camera swing" | Not a swing. The camera moves at the clip's median speed and the frames are sharp. The car passes a dark band of vines: partly visible 137-138, not visible 139-144, back at 145 (R06) |
| hidden from 165 | 165 still shows the roof (R09). Not visible 166-197 (R10) |
| corrections: 200, 205, 207 partly visible | The front of the car is partly visible from 198 (R11) |
| hidden 259-268 | 259 partly visible (R19). Not visible 260-266 (R20). Partly visible at the trunk from about 267 (R21, low confidence) |

- **Decided 2026-10-15:** the project member confirmed the recorded occlusion start and end frames.
  The spans stay **165-207** and **259-268** (`frames.csv`; `real_shots.solberg_crash.hidden_spans`).
  The frame-level notes above (R09, R11, R19, R21) are kept as observations but are not adopted
  as span changes. `visibility_corrections.csv` stays applied inside the span 165-207 (decision 6,
  R34).
- **R06 (137-147) is not one of the recorded occlusion spans,** so the decision does not cover it.
  It stays a pending suggestion.
- **Last frame before each loss of sight:** 136, 165 and 259.
- **Last visible frame of the clip:** 329. The car is still in view, stationary, when the clip ends
  (R25).

**Events E1, E2 and E3.**
- **E1 onset:** the ground point reaches the mapped edge at 110 and is outside from 111, so the
  onset is 111 (range 110-113). The annotated 113 lies inside that range (R04).
- **The crossing, by ground point:** it enters the road at about 212 and leaves at about 225. The
  suggested bounds are E1 end 211, E2 212-224 and E3 start 225, each +-2 (R13, R15).
- **E2 duration:** about 0.5 s (anywhere from 0.36 to 0.68 s), not the annotated 0.3 s (R16).
- **E4 contact and E5 stop:** the first review's by-eye estimates (R22, R23) are superseded by the
  measurements in section 7 (R30-R32).

**Does the short return to the road end the off-road event?** **Decided 2026-10-15: yes. These are
two off-road events** (R16, R29). The project member defined that a car leaving the road,
returning briefly and leaving again makes two separate off-road events, however short the return.
The frames could not settle this on their own: the crossing lasts 0.36-0.68 s by ground point,
which straddles the off-road rule's `min_back_s` of 0.4 s. Section 6 gives the two events.

**Leaving at the frame edge vs disappearing inside the picture.** On this clip they can be told
apart reliably, but only one of the two ever happens.
- Whenever the car is tracked, its box is at least 281 px from every frame edge.
- The three losses of sight (137-144, 166-197, 260-266) all happen well inside the picture (R27).
- The analysis copy has no camera cut: the frame-to-frame inlier ratio is at least 0.58 on every
  step, and the zoom is continuous (R28).
- Every disappearance here is an occlusion inside the picture after the car had left the road, and
  the car always reappears. The clip has **no ordinary edge exit**, so the edge criterion cannot be
  tested on it (see the rule's walk-through, which uses shot01 for that).

**Recording artefacts.**
- The player's pause / next icons appear over the picture at 142-143, near the car's path (R07).
- A cursor circle appears above the stationary car from about 320 (R25).
- These belong to the screen recording, not the broadcast, and should be excluded from
  appearance-based checks.

**Event names.**
- `accident_merged`, `collision_approx` and `stopped_after_collision` read as verdicts, although
  the impact is not seen.
- Neutral names would suit an evaluation of candidates better (R26). The times are not affected.

## 4. What is still pending

These are Claude's suggestions or measurements that nobody has confirmed, in order of effect on
results. The decided points are in section 6.

1. **The bounds of the two off-road events (R04, R13, R15).** The split is decided, but the bounds
   stay as recorded until confirmed. The suggestions are:
   - E1 onset 111 (110-113);
   - E1 end 211;
   - E3 start 225, each +-2.
2. **The meaning of `on_road` (R14):** ground point on the road, or the whole car? At 214-221 the
   car overlaps an edge on almost every frame.
3. **The stop frames (R30-R32, section 7):**
   - contact most likely at 269-271;
   - braking began in 258-269;
   - final stillness starts in 275-280.

   All three are uncertain.
4. **States at the departure and the crossing (R02, R05, R12, R17).**
5. **The box at 258 (R18):** redraw it.
6. **Cause at 137-147 (R06):** the vine band rather than a camera swing. The README timeline,
   `solberg_crash_findings.md` and `reinit_findings.md` still say "fast camera swing" there; they
   were not edited.
7. **Event names (R26).** Undecided, except that A1 must not be used as one off-road event.
8. **Remaining rows:** observations and confirmations (R01, R07, R24, R25, R27, R28).

Once confirmed, a person should apply the changes in a new file or a new version of the annotation,
keeping the draft and this review for traceability. Ideally a second person labels the same frames
independently.

## 5. Limits of this review

- **Not independent.** The same assistant drew the draft and reviewed it, so shared errors are
  likely. The review is a list of things to check, not a correction.
- **Resolution.** The car is 40-120 px in the wide part. Visibility calls at 166-197 and 260-268
  rest on a few pixels.
- **The road map.** Polygons mapped through the frame-to-frame chain inherit its error. The
  dust-covered edge at the first bend is not visible at all.
- **Stop frames measured with one method only.** The stop frames in section 7 use the stored
  registration and template matching against nearby background, without a second method or
  annotator. The first review's by-eye estimates (R22, R23) are superseded by section 7.
- **The original recording was not re-read.** A cut or a repeated capture removed while making the
  analysis copy would not be visible here.

## 6. Decisions by the project member (2026-10-15)

Confirmed by the project member (Yuxuan Wei) in chat and recorded here by Claude. Rows: R03, R08,
R09-R11, R16, R19-R21 and R29-R34 of the table.

| # | Decision | Effect on the record |
|---|---|---|
| 1 | **Road boundaries confirmed** | `road.json` unchanged; R03 and R08 not adopted |
| 2 | **Occlusion start and end frames confirmed** | The spans stay 165-207 and 259-268. R09, R11, R19 and R21 are not adopted as span changes; R10 and R20 agree with the spans |
| 3 | **A brief return to the road splits the off-road event in two** | E1 and E3 are separate off-road events. A1 (`accident_merged`) must not be used to merge them (R16, R29) |
| 4 | **Stop frame = first frame of the final interval in which the car shows no noticeable displacement against fixed background for about 0.5 s** | Not the impact frame, and not the start of braking. Contact, start of braking and stop are recorded separately; the results are in section 7 (R30-R32) |
| 5 | **Classification principle for lost tracks confirmed** | Three classes: (1) still on the road, leaving at the frame edge; (2) vanishing inside the picture after leaving the road; (3) cause unclear (occlusion, cut, tracker failure), marked "uncertain" and never called an accident. Recorded in `vanishing_car_alert_rule.md` (R33) |
| 6 | **Keep applying `visibility_corrections.csv` inside the confirmed span 165-207** (decided after decision 2) | Frames 200, 205 and 207 count as partly visible within the occlusion span (R34; R11 updated) |

**The two off-road events (decision 3).**

| Event | Recorded in `events.csv` | Analysis s | Recording s | Suggested bounds (pending, +-2) |
|---|---|---|---|---|
| E1, first departure | 113-213 | 4.52-8.52 | 11.37-15.53 | 111 (110-113) to 211 |
| E3, second departure | 224-329 (open at the clip end) | 8.96-13.16 | 15.85-20.36 | 225 to 329 |

- **Why they split.** Between the two, the car's ground point is back on the road surface:
  recorded E2 214-221, or about 212-224 by ground point (R13-R16). Under the confirmed definition,
  any return to the road ends the first event.
- **Bounds.** The bounds in `events.csv` stay as they are until a person confirms R04, R13 and R15.
- **Consequence for the off-road pipeline.** With `min_back_s` = 0.4 s, `scripts/eval_offtrack.py`
  reports one merged candidate (112-329), which does not follow the confirmed definition. With 0.2 s
  it splits into E1 (-1 frame) and E3 (-3 frames) (`solberg_crash_findings.md` section 4).
- **Matching against A1** is not meaningful under the confirmed definition.
- No configuration was changed.

**Decision 6: `visibility_corrections.csv` stays applied.** The file (Claude's reading of 2x crops,
2026-10-15) marks frames 200, 205 and 207 as partly visible, inside the confirmed span 165-207. The
project member decided to keep applying it there.
- **The span itself** stays 165-207 in `frames.csv` and in `real_shots.solberg_crash.hidden_spans`.
- **The evaluation** (`scripts/eval_reinit.py`) applies the corrections by default, as before. Its
  reference therefore treats those frames as visible, and the first span ends at 199 for the
  evaluation's judge. With them, re-acquisition needs 5 interventions; without them (the
  `--no-corrections` run), 6 (`reinit_findings.md` 7.3). Both stay reported.
- **The contents** of the corrections are still Claude's reading. The decision keeps them in use;
  it is not an independent check of those three frames.
- The file itself is unchanged.

## 7. Stop frames re-reviewed under the confirmed standard (R30-R32)

**Frame rate.**
- The analysis copy is 25 fps: each source frame once, re-timed at the rate fitted to the player's
  time label. The screen recording itself runs at 34.13 Hz, with repeated captures removed.
- So 0.5 s = 12.5 frames, rounded to **13 frames** (12 frame intervals = 0.48 s).

**Method.** Claude's measurement; not confirmed.
- **Stabilising.** Frames 262-329 were warped into frame 290 with the stored frame-to-frame
  registration (`outputs/real/solberg_crash/front_end.npz`), a short local chain.
- **Measuring the car.** The car's shift was measured by template matching of three car patches: the
  right part, the left part, and a wider patch. Each was measured against two ground-level
  background patches on the vine row beside the car, which agree with each other within about
  +-3 px.
- **No trunk.** The tall tree trunk was not used as a reference: it shows parallax of tens of
  pixels as the camera moves.
- **Car size:** 335 px, the annotated box at 290.
- **Speed before the foliage:** from the tracked boxes and the local-reference speeds
  (`outputs/real/solberg_crash/local/trajectory_C1.csv`).

**Results.**

| Quantity | Result | Basis | Confidence |
|---|---|---|---|
| Contact / impact | **uncertain**; most likely 269-271 (range 266-271) | The car slows from about 3.4 to about 1.1 car sizes/s over 269-272, and a bright light appears at its front at 270 as it reaches the base of the trunk. The contact is not seen | low |
| Start of noticeable braking | **uncertain**; between 258 and 269 | Steady ~5 car sizes/s (~13 m/s) through 250-258; hidden 260-266; already slower (~3.4) at 269 | low |
| First frame of lasting stillness | **uncertain**; 275-280; **278** under a 0.05 car-size threshold | See the threshold table below | medium for the range, low for a single frame |

| "Noticeable displacement" = more than ... within 13 frames | First frame of the final still interval |
|---|---|
| 0.1 car size (33 px) | 275 |
| 0.05 car size (17 px) | 278 |
| 0.03 car size (10 px) | 279-280 |
| 0.015 car size (5 px, near the measurement noise) | none: a steady drift of about 0.7 px/frame after 295, the same in every patch, is treated as registration residue |

- **The large motion ends by 272.** A residual motion of 10-35 px (0.03-0.1 car size) follows at
  273-282 and fades out. The right part of the car moves more than the left, so it may be the car
  settling or rotating slightly, or dust and lighting after the flash.
- **By eye** the car looks still from about 272.
- **After 280 it does not move noticeably again before the clip ends (329).** The left patch jumps
  at 310 only because the canopy covers that part of the car from about 305.
- **Compared with `events.csv`:** E5 starts at 276 (+-5), inside this range. `events.csv` is
  unchanged.
- **Still uncertain:**
  - which threshold counts as "noticeable";
  - whether the residual motion at 273-282 is real;
  - everything that happened while the car was hidden at 259-268.
