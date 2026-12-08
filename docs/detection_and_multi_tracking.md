# Car detection and multi-car tracking

Date: 2026-10-16. This note covers what exists for finding and following **every** car in a
video: the detector interface, the multi-car tracker, and how to measure them. **No detection
model is available in the project**, so nothing here has been run on a real detector, and no
detection or tracking accuracy has been measured on either local video (未定量验证). Tracks are
not events: stops, departures from the road and vanishing cars stay with the event logic and a
person.

## 1. Inventory (checked 2026-10-16)

| What | State |
|---|---|
| Detection packages | None installed: torch, torchvision, ultralytics, onnx, onnxruntime, openvino, tensorflow are all absent from `.venv` |
| Model weights | None: no `*.onnx`, `*.pt`, `*.pth` (other than Python path files), `*.weights`, `*.caffemodel`, `*.tflite` or `*.engine` in the project, `~/.cache` or `~/Library/Caches` |
| What can run a model | OpenCV 5.0 (`cv2.dnn.readNetFromONNX`), already a dependency. scipy for the assignment step |
| Tracking packages | None of `lap`, `motmetrics`, `sahi` is installed; none is needed (section 6) |
| `pyproject.toml` | declares an extra `detector = ["ultralytics>=8.3"]` (AGPL-3.0, pulls in PyTorch). **Not installed, and not used by this code** |

**Annotations that exist, and what they can and cannot measure:**

- **`real_shots` boxes** (`configs/default.yaml`): one target per entry, an `init_box` plus
  `reinit_boxes`. They are drawn by a person, but who drew each one is not recorded. They cover
  one car per entry, never every car in the frame.
- **solberg_crash:**
  - `frames.csv` (27 boxes of the crashing car) and `check_boxes.csv`: drafts by Claude.
  - What a person confirmed (`docs/solberg_annotation_review.md`): road boundaries, occlusion
    spans and stop frames. The boxes themselves were not checked one by one.
- **`outputs/reinit_eval/reference/*.npz`:** outputs of the single-target tracker. They are
  re-initialised from the human boxes but are **not** ground truth.

**Consequence:** there is no table of boxes for *every* car on any frame of shot01 or
solberg_crash. Detection recall and precision, and multi-object metrics (MOTA, IDF1, HOTA),
cannot be computed on either video. Section 8 gives the template and script to make that
possible.

**prepare_video boxes, before and after this change:**

- **Before:** every target box was a **motion candidate**.
- **Now** (`scripts/prepare_video.py`), the previews and the report separate three sources:
  - `DET`: a model detection with its score, only when local weights are given;
  - `MOV`: a motion candidate;
  - `REF`: a box a person drew earlier, from `real_shots` or `人工标注/专项事件标注/<shot>/`, marked
    "draft" when the annotation README says so.

  With no weights, there are no `DET` boxes, and the report says so.

## 2. Candidate models, datasets and licences

Licences below are from the projects' published terms as known on 2026-10-16. **Re-check them at
the source when downloading**, and record the source URL, version, licence and SHA-256 in
`data/SOURCES.md`.

| Candidate | Licence (code / weights) | Runs here without new packages? | Notes |
|---|---|---|---|
| **YOLOX** (Megvii), official COCO weights exported to ONNX | Apache-2.0 / Apache-2.0 | **Yes**, `format: yolox` (raw grid, or `decoded: true`) | Exporting needs torch once, on another machine or a separate env. Classes are COCO "car" / "truck" |
| **OpenCV Model Zoo** `object_detection_yolox` ONNX | Apache-2.0 | **Yes**, `format: yolox` (raw grid output) | Ready-made ONNX, so no export needed. Same COCO domain gap |
| **RT-DETR** (lyuwenyu) | Apache-2.0 | **No**: its ONNX output (labels, boxes, scores) needs a third decoder | Strong small-object recall reported on COCO; not wired in |
| **torchvision** detectors (Faster R-CNN, RetinaNet, FCOS) | BSD-3 / weights from COCO | **No**: needs torch, or an export plus a new decoder | |
| **Ultralytics YOLOv8 / YOLO11** | **AGPL-3.0** (or a paid licence) | **Yes**, `format: yolov8`, if exported to ONNX | AGPL obligations apply to the whole program when distributed or served. Needs an explicit decision before use |
| "Aerial / VisDrone" YOLO weights (e.g. on Hugging Face) | usually AGPL (Ultralytics), **plus** the dataset's terms | `yolov8` layout | The weights inherit the training data's research-only terms. Check each upload; many have no licence stated |
| **VisDrone** dataset | academic / non-commercial research | n/a | Drone views of streets; class "car" exists, but road cars, not race cars |
| **UAVDT** dataset | academic research | n/a | Vehicles from drones |
| **DOTA** dataset | academic purposes only | n/a | Satellite / aerial oriented boxes; "small-vehicle" |
| **xView** dataset | CC BY-NC-SA 4.0 | n/a | Satellite; non-commercial, share-alike |
| **SAHI** (sliced inference) | MIT | not installed; **not needed** | The tiling in `aerialrace.detection` is our own |
| **ByteTrack** | MIT | not installed; **not needed** | Its two-round association is re-implemented (section 6); no code copied |
| OC-SORT / BoT-SORT | MIT | not used | Ideas only (camera-motion compensation is ours, from the registration) |
| SORT (abewley) / DeepSORT (nwojke) | **GPL-3.0** | not used | Avoided because of the copyleft licence |

**COCO itself:** annotations are CC BY 4.0; the images come from Flickr under several licences.
A COCO-trained "car" class sees road cars from the ground. From a drone or helicopter at 20-60 px,
a rally or race car is out of that domain. **Expect misses until a model is checked or
fine-tuned on aerial racing frames** (section 9).

**The preference for an aerial small-object model** conflicts with licences. The aerial models
that are easy to find are mostly Ultralytics (AGPL) trained on VisDrone (research only). They
fit internal coursework only if the team accepts both sets of terms in writing. None is
downloaded or recommended here without that decision.

## 3. What was implemented

| Piece | File | State |
|---|---|---|
| Detector interface | `src/aerialrace/detection.py` | `DetectorSpec` (config), `OnnxDetector` (OpenCV DNN), YOLOX (raw grid or decoded) and YOLOv8 output decoding, letterbox, class filter, NMS. Each detection carries box, score, class and source `detector:<name>`. Unit-tested on synthetic outputs only |
| Small cars | same | Tiled inference: 640 px tiles with 25 % overlap, plus the whole frame (both optional), merged by NMS. A 4K frame is 40 tiles + 1. A tile that cuts a large car leaves a partial box that NMS keeps; `tile_merge` (`border` / `size` / `contained`, or a `+` set) removes such boxes. The default is `contained` since 2026-10-17; `nms` (IoU only) is the setting of every earlier run and reproduces them. See `人工标注/赛车标注/training_runs/20261017_tile_merge/README.md` and `人工标注/赛车标注/training_runs/20261017_false_box_reduction/README.md` |
| Clear failures | same | No weights configured, file missing, unreadable, unknown format, or an output size that does not fit the input size each raises `DetectorUnavailable` with the reason and this document's section 5. Scripts print `NO DETECTOR: ...` and exit with code 2. **They never fall back to motion candidates silently** |
| New-video helper | `scripts/prepare_video.py` | `--detector-weights` etc. `DET` / `MOV` / `REF` drawn and reported separately, with scores. Targets come from detections when there are any, otherwise from motion candidates, and the report says which. Writes a `multi_shots.<shot>` block |
| Multi-car tracker | `src/aerialrace/tracking/multi.py` | ByteTrack-style two-round association with camera-motion compensation and identity-doubt flags (section 6) |
| Multi-car script | `scripts/track_cars.py` | `--source detector` or `--source motion`, one per run, never mixed. Outputs in `outputs/multi/<shot>/`. `--export ID` turns one track into a single-target `real_shots` draft |
| Box template | `scripts/make_box_template.py` | Frames plus an empty CSV for a person to box every car (section 8) |
| Per-video scoring | `scripts/eval_detections.py` | Recall / precision per video, by size and visibility. Refuses pooled videos. Warns if the truth has no annotator |
| Config for the two clips | `configs/generated/multi_local.yaml` | `multi_shots.shot01` and `multi_shots.solberg_crash`, motion source (no detector) |
| Tests | `tests/test_detection.py`, `tests/test_eval_detections.py` | Decoders, letterbox, error messages, tiles, tiled merge, tracker behaviour, scoring |

**Not implemented:**

- no detection weights;
- no fine-tuning or training code;
- no RT-DETR or torchvision decoder;
- no learned re-identification (appearance is a colour histogram);
- no MOT metrics (MOTA / IDF1 / HOTA);
- no quantitative evaluation on any real video;
- no automatic link from multi-car tracks to events.

## 4. Output sources, never mixed

| Label in previews / CSVs | Meaning | Drawn as |
|---|---|---|
| `detector:<name>` / `DET` | a model's box, with its score (model confidence after class filtering) | solid green, score printed |
| `motion` / `MOV` | a blob that moves against the camera-compensated background. **Not a car detection.** Its score `1 - 1/m` (m = motion over the threshold) is evidence of motion, not a probability of "car" | dashed orange |
| `REF` | a box a person drew earlier (or a draft, marked so) | dashed white |
| overlay | fixed logo candidates, masked | magenta |

`track_cars.py --source motion` labels its outputs "moving-object tracks (motion candidates, NOT
car detections)". `summary.json` always has `"validated": false`.

## 5. Adding a detector

1. **Choose and approve a model.** Use section 2 to pick one, and get the team's agreement on
   its licence. Download it **by hand** into `models/`. Git ignores that folder and `*.onnx`:
   weights are never committed.
2. **Record its provenance** in `data/SOURCES.md`: URL, version, licence, and the `sha256sum`.
   The scripts print the hash too.
3. **Point a config at it.**

   ```yaml
   multi_shots:
     <shot>:
       video: data/raw/<file>.mp4
       source: detector
       detector:
         weights: models/yolox_s.onnx   # local path; nothing is downloaded
         format: yolox                  # yolox | yolov8
         decoded: false                 # true if the YOLOX export already decodes its grid
         input_size: 640
         classes: [car]                 # COCO names; add truck only after checking false boxes
         names_file: null               # one class name per line for non-COCO models
         score_threshold: 0.3
         nms_iou: 0.5
         tile: 640                      # null / 0 = whole frame only
         tile_overlap: 0.25
         full_frame: true
         tile_merge: contained          # default; nms (runs before 2026-10-17) | border | size, or e.g. size+contained
       overlay_boxes: [...]
       registration: {...}              # optional per-shot overrides, as in real_shots
       tracker: {}                      # MultiTrackParams overrides
   ```

   Or pass it on the command line:
   `track_cars.py VIDEO --shot X --source detector --detector-weights models/m.onnx`.
4. **Check before trusting it.** Run `prepare_video.py --detector-weights ...` and look at
   `representative_frames.jpg`: green `DET` boxes, with scores, next to `MOV` and `REF`.
   Then score it against human boxes (section 8). Only then lower or raise thresholds, per video.

**Formats that are not supported** stop with a message, never with a wrong decode:

- exports with NMS built in;
- end-to-end (DETR-style) outputs;
- dynamic or batch inputs.

## 6. Multi-car design

**Compatibility:**

- `real_shots` is unchanged: one target per entry, read by `run_real_shot.py` and
  `pick_box.py` as before. `configs/default.yaml` was not edited.
- The new optional top-level `multi_shots.<shot>` section is read only by `track_cars.py`.
  Configs without it load exactly as before.
- `track_cars.py --export ID` writes `configs/generated/<shot>_track<ID>.yaml`, which
  `extends` the base. It holds one ordinary `real_shots` entry built from that track (init
  frame, box, `approx_px_per_m: null`, `car_size_m: null`), so one car can go through the full
  single-target pipeline: monitor, re-acquisition, Kalman + RTS, stop candidates. A person must
  check its box with `pick_box.py` first.

**Association** (`MultiTracker.step`), every frame:

1. **Predict.** Each track's box is carried into the new frame by the background registration:
   `H_{t<-t-1}`, applied locally at the box (position, scale, rotation), plus the track's own
   smoothed velocity. When `H` is unknown, the reason `no_motion` is recorded.
2. **First round.** Boxes with score >= `high` (0.5) are matched to all tracks by the Hungarian
   method (scipy). The similarity is `max(IoU, 1 - centre distance / (match_dist x box size))`,
   so small fast cars with zero IoU can still match.
3. **Second round.** Boxes with `low` (0.1) <= score < `high` are matched to the tracks still
   unmatched. This is ByteTrack's idea: a blurred or half-hidden car keeps its track.
4. **New tracks** start from unmatched boxes with score >= `new_track` (0.6). A track is
   confirmed after `min_hits` (3) matches and is dropped after `max_lost` (30) unmatched frames.

**Identity is marked uncertain** (`identity_uncertain`, `reasons`, and `identity_events.csv`)
when:

- `ambiguous`: the second-best candidate is within `ambiguity_margin` (0.15) of the best. Look-
  alike liveries, crossings and cars nose to tail cause this.
- `overlap`: two tracks overlap with IoU >= 0.3, as in crossings or one box covering two cars.
- `resumed`: matched again after more than `resume_frames` (5) frames unseen, after occlusion
  by trees, a bridge or dust.
- `resume_refused`: after a gap, the colour histogram differs by more than
  `appearance_max_dist` (0.6). A new ID is started rather than a silent swap.
- `no_motion`: the camera motion is unknown for the frame.

**Cuts.** A failed registration, or an inlier ratio below 0.3, is treated as a possible cut.
**Every track ends** there, so no ID ever crosses a cut, and the registration and motion buffer
restart.

The uncertainty flags make doubt visible; they do not resolve it. From a track's first uncertain
frame, its identity needs a person (`tracks_sheet.jpg`, `tracks.mp4`).

## 7. The two local clips: what the motion source does (未定量验证)

Both runs use `--source motion`, because no detector exists. They are therefore **moving-object
tracks, not car detections**. The comparisons below are against the single-target tracker's
outputs and Claude's draft boxes, **not against human ground truth**. They show where things go
wrong; they are not accuracy figures, and two clips say nothing about other videos.

```bash
python scripts/track_cars.py --config configs/generated/multi_local.yaml --shot shot01 --video-out
python scripts/track_cars.py --config configs/generated/multi_local.yaml --shot solberg_crash --video-out
```

### shot01 (licensed pilot, drone, no overlays, no cut)

**Numbers.** 557 frames at 24 fps. Median 11 motion boxes per frame (max 19). 26 confirmed tracks
(median length 114 frames, 16 tracks of 100 frames or more). Identity events: 18 ended,
4 ambiguous, 1 overlap; no cut.

**Coverage against the three single-target runs.** A track counts when its centre is within half
a car length of the reference.

| Reference car | Frames | Track within half a car | Track IDs on it | Motion box within half a car |
|---|---|---|---|---|
| `shot01` (orange car) | 0-345 | 304 (88 %) | 3, then 12 | 340 |
| `shot01_pack` | 432-556 | 59 (47 %) | 23 | 121 |
| `shot01_green_pair` | 480-556 | 0 (0 %) | none | 27 (but 73 have a box *containing* the car) |

**Problems seen:**

- **Late start.** No track for the first 13 frames: a track needs 3 matches, and motion needs 6
  frames of history.
- **Lost track and new ID.** At 229-257 the orange car's track 3 loses the car: its predicted box
  drifts up to 240 px away. It ends at 259, and the car continues as **a new ID, 12**. The two
  IDs are the same car, and nothing links them; a person must.
- **Tracks not started.** The motion boxes are there (121 of 125 frames for the pack car), but
  their scores sit around 0.52-0.60, below `new_track` 0.6, so no track starts until 498. This
  is a **motion-score scale problem**. Lowering `new_track` for the motion source would start
  these tracks, and more tracks on noise; that is untested without ground truth.
- **Merged cars.** The green pair runs nose to tail. Motion gives one box covering both, median
  3.8x a single car's area, so no track sits on either car. The same merging is visible at
  frames 240 and 432.
- **Not seen on this clip:** overlays, cursor, cuts.

### solberg_crash (unlicensed broadcast: internal use only)

**Numbers.** 330 frames at 25 fps. Logos masked, per-shot registration overrides applied. Median
123 motion boxes per frame (max 265): vineyard rows, vegetation and spectators all move against
the background. The boxes are not analysed per person, and must not be. 16 confirmed tracks
(median 38 frames). Identity events: 14 ended, 3 resumed, 1 ambiguous; no cut.

**Coverage against `frames.csv`** (27 draft boxes by Claude, not checked box by box): a track
within half a car on 14 of 27.

**Problems seen:**

- **Early stretch held well.** Track 2 follows the car from frame 8 to 137 (every draft box
  80-134 hit).
- **Vine band and vegetation (138-160).** The car is lost, and the track is predicted only. At
  156 it is matched again with the `resumed` flag, on something that is not certainly the car.
- **Large, uniform car (208-240).** As the car grows to 250-570 px with even paint, motion gives
  edge slivers, not a car box. No track is on it.
- **Short fragments (254-280).** Tracks 61 and 69 pick the car up briefly, with an `ambiguous`
  flag on 61.
- **Standing car (290, 300).** No motion, so no box and no track; this is expected for the
  motion source.
- **False tracks.** Many short tracks (1-2 s) on vegetation and the crowd.
- **Logos, cursor, cuts.** The two logos are masked, so they give no tracks. The screen
  recording's mouse cursor is in the picture at times: `prepare_video` found it as a motion
  candidate at frame 43, and the tracker treats it like any other moving object. No cut was
  detected.

### What a detector would have to show on these clips

Each item needs measuring with human boxes:

- the small car before frame 80 (solberg) and the 30-60 px cars on shot01;
- the large car at 208-240;
- the stopped car;
- the two green cars as two boxes;
- no boxes on spectators, logos or vine rows.

## 8. Ground truth: template and per-video scoring

```bash
python scripts/make_box_template.py data/raw/shot01_aerial.mp4 --shot shot01          # every 1 s
python scripts/make_box_template.py data/raw/solberg_crash.mp4 --shot solberg_crash --every-s 0.5
```

Each run writes `outputs/box_templates/<shot>/`. That folder is git-ignored, because the frames
are footage. It holds:

- `frames/`;
- an empty `boxes_template.csv`, with one placeholder row per frame;
- a `README.md` with instructions.

The table's columns are: `video, frame, car_id, x, y, w, h, visibility, occluded_by,
identity_certain, livery, annotator, checked_by, notes`.

**Filling it in:**

- **One row per car.** A placeholder row stays for a frame with no car.
- **Unsure identity:** leave `car_id` empty, with `identity_certain = no`.
- **No prefilled boxes,** so the annotator is not anchored to a detector.
- **Save the checked table** as `人工标注/赛车标注/<shot>/annotations/car_boxes.csv`.

Templates already made (2026-10-16): shot01, 24 frames every 1 s; solberg_crash, 14 frames every
1 s. Re-run solberg_crash with `--every-s 0.5 --force` if denser sampling around the crash is
wanted.

```bash
python scripts/eval_detections.py --truth 人工标注/赛车标注/<shot>/annotations/car_boxes.csv \
    --pred outputs/multi/<shot>/detections.csv --video data/raw/<file>.mp4 [--out result.json]
```

**How scoring works:**

- **One video per run.** A truth table with other videos is filtered, and a video that is not
  in it is refused, never pooled. Report each video on its own line.
- **Matching:** one-to-one, greedy by score, at IoU >= 0.5. For a small true box (shorter side
  < 32 px), the predicted centre inside the box also counts.
- **Reported:**
  - recall, precision, and false boxes per frame;
  - recall by size (small < 32 px, medium, large >= 96 px) and by `visibility`;
  - lists of misses and false boxes.
- **Sources:**
  - Only `detector*` predictions are scored by default.
  - `--source motion` scores motion candidates, and they are then reported as such.
  - It prints a warning, and sets `human_reference: false`, when a box or frame has no
    `annotator`.
- **Identity:** multi-object identity metrics need `car_id` filled with certainty; they are not
  implemented yet.

## 9. Fine-tuning: only with enough legal data

- **Data.** Fine-tune only on frames from videos whose licence allows it (`data/SOURCES.md`).
  solberg_crash does not qualify: it is unlicensed and for internal demonstration only.
- **Split by video, never by frame.** Neighbouring frames are near-copies, so a frame split would
  measure memory. Hold out at least one whole video per condition (drone or helicopter, tarmac
  or gravel, dust or no dust) for testing.
- **Size.** A few hundred boxed frames from several videos is the minimum for a meaningful check.
  Two videos cannot show that a model works on "any aerial racing video".
- **Dataset terms.** Pretraining on VisDrone, UAVDT or DOTA carries their research-only terms
  into the weights (section 2).

## 10. Before running any new video, a person must still confirm

1. **Licence.** The video's licence allows the intended use (`data/SOURCES.md`).
2. **Detector.** If one is used:
   - its licence is accepted by the team;
   - its hash is recorded;
   - its boxes look right on the sampled frames (`prepare_video.py` preview).
3. **Overlay boxes.** Logos and graphics are listed. Moving graphics and cursors are not found
   automatically.
4. **Cuts and replays.** Cut candidates are checked, and `start_frame` / `end_frame` keep a run
   inside one shot. Replays repeat cars with new IDs.
5. **Identity.** Every flagged identity (`identity_events.csv`) is checked on `tracks.mp4`.
   Tracks that are the same car (for example shot01 IDs 3 and 12) are linked by a person.
6. **Target box.** Before the single-target pipeline, the exported box is checked with
   `pick_box.py`.
7. **Scale.** km/h appear only after a person sets `approx_px_per_m` / `car_size_m`.
8. **Events.** Any stop, off-road or vanishing candidate goes to human review. MOT output is
   never an accident judgement.

## 11. First real detector check (2026-10-16)

**What was run.**

- **Models:** official YOLOX-S and YOLOX-L ONNX (Megvii, release 0.1.1rc0, Apache-2.0, COCO-trained). They are in `models/`, with provenance and SHA-256 in `data/SOURCES.md`.
- **Frames and settings:** both models ran on the annotated frames of each video. Tiles were 640 px with 25 % overlap, plus the full frame.
- **Reference:** the tables in `人工标注/赛车标注/<shot>/annotations/car_boxes_draft.csv`. The name says "draft" for historical reasons; the user reviewed both tables row by row on 2026-10-16 (`checked_by = Yuxuan Wei`). Only review metadata changed, so the scores below still hold.
- **Results:** `人工标注/赛车标注/evaluations/detector_eval_20261016/`. The README there is in Chinese.

**Main setting.** Class "car", score >= 0.3, IoU >= 0.5, with the centre rule for cars under 32 px. Each video was scored separately:

| Video | Model | Precision | Recall | F1 | AP (VOC all-point) |
|---|---|---|---|---|---|
| shot01 (464 boxes, 47 frames) | YOLOX-S | 0.195 | 0.196 | 0.195 | 0.103 |
| shot01 | YOLOX-L | 0.141 | 0.332 | 0.198 | 0.093 |
| solberg_crash (21 boxes, 21 frames) | YOLOX-S | 0.167 | 0.048 | 0.074 | 0.104 |
| solberg_crash | YOLOX-L | 0.364 | 0.190 | 0.250 | 0.183 |

**What it means.**

- **Not reliable on race cars.** The COCO models do not reliably detect aerial race cars.
- **Viewpoint is the main gap.** Cars seen straight from above (50-90 px, near the camera) are missed more often than small, oblique ones at the top of the frame.
- **Low precision on shot01 is mostly unlabelled road vehicles.** Parked and moving road cars in the paddock and car parks are real cars, but the race-car reference does not include them.
- **Thresholds and classes do not help enough.** Lowering the threshold to 0.1 raises recall to 0.51 (shot01) and 0.38 (solberg), but doubles the false boxes. Adding truck, bus and motorcycle does not help.
- **solberg_crash adds its own errors.** The RTBF logo becomes "car" on 3 frames, the cursor becomes "sports_ball"/"kite", and the crashed car in the trees is missed.

**Reference questions, resolved.** `人工标注/赛车标注/evaluations/detector_eval_20261016/review_notes/possible_reference_issues.csv` listed detector boxes without a reference on shot01 432 and 456, the position of solberg frame 0's box, the interpolated boxes on solberg 144 and 156, and loose boxes. The user checked each one on 2026-10-16: "用户复核，无需修改". The reference stays as it is.

**Recommendation.** Fine-tune, but only with more licensed videos and a split by video (at least 3 videos). One licensed clip (shot01, whose licence is still TODO) cannot give an independent validation.

**New scripts.**

- `scripts/detect_frames.py`: runs a model on the annotated frames and checks each one against the annotation JPG.
- `scripts/eval_detector_matrix.py`: the fixed scoring settings plus the error review.
- `scripts/review_detections.py`: assigns causes to misses and false boxes and draws them.
- `scripts/summarise_detector_eval.py`: one table, one row per video, model and setting, never pooled.

**Changed.**

- `scripts/eval_detections.py` gained F1, matched IoU, AP, `--classes`, cross-class NMS, best-IoU matching, BOM-safe reading and a `checked_by` count.
- `aerialrace.detection` gained optional per-class NMS (`class_aware_nms`; off by default).

## 12. Race area: excluding car parks and paddock vehicles (2026-10-16)

**Why.** Most of shot01's false boxes (YOLOX-L: 902 of 939 at car >= 0.3) are real road cars outside the race: parked in car parks and the paddock, or driving on a service road behind a wall. The race-car reference does not label them.

**The tool.**

- `aerialrace/race_area.py` reads an **optional, per-video** config that lists zones excluded from the race area. Without a config, nothing is filtered; a config that cannot be applied raises an error instead of dropping boxes.
- Polygons can be in image px (optionally per frame range), or in reference px carried into each frame by the stored homographies, for a moving camera.
- A box is outside when its centre is.
- `scripts/filter_race_area.py` writes the kept and removed boxes to separate files (removed: zone, centre, reference position) and draws the zones with the boxes. It stops (exit 3) if any truth box's centre would be excluded.

**shot01.** `configs/race_areas/shot01.yaml` (status **confirmed** by the user on 2026-10-16) excludes three zones beyond the walls:

- the left paddock and service road;
- the bottom paddock, apron and car parks;
- the car park beyond the top-right stands.

Track, run-off, grass, the oval and the stands stay in.

**Results.**

- **Truth:** all 464 truth boxes are fully inside.
- **YOLOX-L, car >= 0.3:** full frame P 0.141 / R 0.332 / F1 0.198 against race area P 0.806 / R 0.332 / F1 0.470. No true positive was removed, so recall is unchanged.
- **What the area numbers mean:** they describe detections inside the race area, not full-frame detection ability.
- **Details:** `人工标注/区域标注/race_area/race_area_review_20261016/README.md` (in Chinese).

**solberg_crash.** No area is set: its false boxes are a TV logo (better handled by the existing `overlay_boxes`) or boxes around the labelled car, and spectators beside the road are inside the possible crash zone.


## 13. First fine-tuning experiment (2026-10-17)

**Data and folds.** Two user-reviewed new videos were used:

- single_lap: 104 frames, 104 boxes;
- overtaking: 82 frames, 163 boxes.

F1 Start is not reviewed and was not used. Folds are by video: fold 1 trains on single_lap and validates on overtaking; fold 2 is the reverse. A final model was trained on both videos, so it has no held-out video.

**Models.** YOLOX-S and YOLOX-L, fine-tuned from the official COCO checkpoints (`models/yolox_{s,l}/*.pth`, downloaded with approval):

- backbone frozen, 500 iterations;
- Apple MPS, in a separate `.venv-train` with torch 2.14.1 and the YOLOX 0.3.0 source in `third_party/`;
- the 80-class head is kept and every box is trained as "car", so the exported ONNX loads with the existing interface unchanged.

**Results** (car, score 0.3, IoU 0.5, same tiles and frames as the baseline):

| Validation video | Model | Baseline recall / F1 | Fine-tuned recall / F1 |
|---|---|---|---|
| single_lap (fold 2) | S | 0.048 / 0.030 | 0.538 / 0.286 |
| single_lap (fold 2) | L | 0.038 / 0.020 | 0.500 / 0.305 |
| overtaking (fold 1) | S | 0.883 / 0.706 | 0.626 / 0.596 |
| overtaking (fold 1) | L | 0.975 / 0.761 | 0.515 / 0.538 |

- **No consistent improvement.** Training on the GT-car video helped on the formula-car video, but not the other way round.
- **Biased baseline on overtaking.** 160 of overtaking's 163 reviewed boxes started as YOLOX-L candidates, which favours the YOLOX baseline there.
- **Duplicate boxes.** Tiling yields partial duplicate boxes on these large cars. A supplementary post-processing variant (`eval_detections.py --suppress-contained`) shows how much precision they cost.
- **Frame numbers.** The screen-recorded videos' frame numbers depend on decoder seeking, so detection ran on the annotation JPGs (`detect_frames.py --from-jpg`).

**Where things are.**

- Report: `人工标注/赛车标注/training_runs/20261017_yolox_finetune/README.md` (in Chinese).
- Final models and card: `models/finetuned_racing/20261017/`.
- Scripts: `make_finetune_manifest.py`, `finetune_yolox.py` (runs in `.venv-train`), `compare_finetune.py`.


## 14. Race area as a tag, never a filter (2026-10-17)

**Principle.** Full-frame detection stays the main result. A race area only labels boxes, because a car that leaves the track is exactly what the project looks for. All new options are off by default.

**Code.**

- `scripts/filter_race_area.py --mode tag`:
  - keeps every box and adds `zone`, `in_area` and the centre;
  - tags every truth box too;
  - writes `deleted: 0` in the summary;
  - only lists a truth box outside the area (no exit 3).

  The old `split` mode is still the default.
- `scripts/eval_zones.py` (new):
  - matches the full frame once, exactly as `eval_detections.py` does;
  - attributes hits and misses to the truth box's zone and false boxes to the predicted box's zone, so in-area + outside = full frame (asserted);
  - marks every zone number from a candidate area as `provisional`.
- `aerialrace.race_area.left_area_events()`: a track seen in the area for at least N frames, then in one excluded zone for at least N frames, is a "left the race area" candidate.
- `scripts/track_cars.py --race-area` (optional):
  - adds a `zone` column to tracks and detections, without dropping a row;
  - writes `race_area_events.csv` and one before/after preview per candidate.

  The off-track flow (`run_real_shot.py`, `pipeline/offtrack.py`) uses the road polygon, not the race area, and deletes nothing; it was not changed.

**Results.**

- **shot01 (area confirmed), YOLOX-L, car >= 0.3:**
  - full frame: P 0.141 / R 0.332, 939 false boxes;
  - in the area: P 0.806, 37 false boxes;
  - outside: 902 false boxes and no truth box.

  So this video cannot test whether a car leaving the area is kept.
- **Candidate areas (status `candidate`, numbers provisional):**
  - 航拍赛车画面2: drawn from the frame layout. Whether to exclude the pit-box work area is a user decision, because cars stop there.
  - 航拍赛车画面3: drafted automatically from stationary false boxes.
  - 航拍卡车比赛: no config. The draft failed: car parks touch the track, and the sampled homographies degenerate. Grid sheets for drawing it by hand are provided.
- **Tracking demo (shot01, frames 0–120):** nothing deleted and no left-area candidate. That is expected, and it says nothing about accidents: no reviewed video has a car leaving the track.

**Details.** `人工标注/区域标注/race_area/race_area_review_20261017/README.md` (in Chinese).


## 15. One multi-view YOLOX-S model with rotation augmentation (2026-10-17)

**Question.** Before splitting into top-down and oblique detectors, does a **single** model, trained on every user-reviewed race-car video with rotation augmentation, beat the official checkpoint and the previous fine-tune on videos it has never seen?

**Data.** Five reviewed race-car videos:

| Video | Frames | Boxes |
|---|---|---|
| shot01 | 47 | 464 |
| single_lap | 104 | 104 |
| overtaking | 82 | 163 |
| hua2 (top-down) | 57 | 840 |
| hua3 | 32 | 336 |

- **Test only:** the truck video (26 frames, 200 boxes, class `race_truck`).
- **Excluded:** F1 Start (not reviewed) and Solberg (no licence); `make_finetune_manifest.py` now refuses both.

**Splits and code.**

- **Splits** are by whole video:
  - leave one video out, for each of the five;
  - shot01 + hua3 held out together, as they are probably the same venue;
  - a final model tested on the truck video;
  - a no-rotation control on hua2.
- **`make_finetune_manifest.py`** gained:
  - `--split NAME:train=...:val=...`;
  - `--group` (venue), which flags `same_group_in_train_and_val`;
  - `--table`;
  - frame size from the JPGs when `sampling.json` is missing.
- **`finetune_yolox.py`** gained rotation augmentation (`aerialrace/augment.py`):
  - `--rot90 P` turns by 90°, 180° or 270°, with exact boxes;
  - `--rotate-deg D --rotate-p P` adds random small angles, growing the canvas.

  With both off, no extra random numbers are drawn, so earlier training views are reproduced exactly.
- **Training:** YOLOX-S, backbone frozen, 1000 iterations, MPS, seed 0. The full config is in each run's `train_config.json`.

**Results** (car, score 0.3, IoU 0.5, same JPGs, tiles and scoring for every row; videos never pooled):

| Held-out video | Official S F1 / AP | Previous fine-tune F1 / AP | Multi-view F1 / AP |
|---|---|---|---|
| shot01 (whole venue held out) | 0.204 / 0.109 | 0.512 / 0.394 | 0.552 / 0.653 |
| single_lap | 0.030 / 0.003 | 0.286 / 0.282 | 0.203 / 0.315 |
| overtaking | 0.706 / 0.740 | 0.596 / 0.637 | 0.664 / 0.881 |
| hua2 (top-down, none in training) | 0.245 / 0.249 | 0.806 / 0.962 | 0.717 / 0.964 |
| hua3 | 0.468 / 0.562 | 0.712 / 0.714 | 0.809 / 0.860 |
| truck (not a race car) | 0.330 / 0.328 | 0.544 / 0.513 | 0.594 / 0.565 |

- **AP:** higher than the official checkpoint on all six videos, and at least equal to the previous fine-tune on all six.
- **F1 at the fixed threshold:** worse than the previous fine-tune on single_lap and hua2. Precision fell on four videos, from half-car duplicate boxes and static objects repeated on every sampled frame.
- **Rotation (hua2 only):** misses fell from 149 to 20, but false boxes rose from 316 to 628.
- **YOLOX-L:** not run. The agreed condition (a clear, stable gain on unseen videos) is met for AP but not for F1, and the remaining problem is false boxes, not model capacity.
- **Two view-specific models:** no evidence they are needed. The single model found 97.6 % of hua2's top-down cars without any top-down training video, and one top-down video cannot validate a specialist anyway.

**Details.** `人工标注/赛车标注/training_runs/20261017_multiview_s/README.md` (in Chinese, with per-video tables, zone splits, the timing run and the limits).


## 16. Scene regions per pixel: annotation workflow and interfaces (2026-10-17)

**Status: no automatic scene segmentation yet.** The project has no segmentation model, no weights and no promptable segmentation tool, and nothing was downloaded. What exists now:

- an annotation and review workflow;
- an optional per-pixel region interface that tags car boxes;
- training and evaluation scripts that refuse anything but reviewed masks.

Regions only tag and analyse: they never remove a detection, a truth box or a track.

**Classes.**

- `track`;
- `runoff_grass` (run-off, grass and other places a crashing car may end up);
- `pit`;
- `parking_paddock` (car parks, paddock, service roads, public roads outside the venue);
- `fixed_scene` (stands, buildings, boards, walls, distant trees, sky);
- `uncertain`;
- 255 = unlabelled, which is ignored and never a negative.

"Not asphalt" is never treated as "outside the race".

Class rules confirmed by the user (2026-10-17):

- public roads outside the venue → `parking_paddock`;
- walls themselves → `fixed_scene`;
- run-off beside a wall → by its actual ground, usually `runoff_grass`;
- distant trees and sky → `fixed_scene`;
- unclear boundaries → `uncertain`.

**Code.**

- `aerialrace/regions.py`: classes, rasterising polygon records, review rules, box tags at the bottom centre, IoU and Dice.
- `aerialrace/region_store.py`: the per-video work-directory layout, manifests and change log, plus the reviewed-frame and video-split checks.
- Scripts:
  - `make_region_templates.py`: representative frames (farthest-point sampling on thumbnails) and empty templates; race-area zones become drafts marked `draft_pending_review`;
  - `annotate_regions.py`: an OpenCV polygon tool; `--approve --reviewer` is the only way a mask becomes `reviewed`;
  - `segment_regions.py`: `onnx`, reviewed `masks` or a coarse `race-area` prior; writes label, confidence and overlay images and `<table>_regions.csv` with every input row kept;
  - `train_region_seg.py`, run in `.venv-train`: a YOLOX-S backbone and PAFPN from the local COCO weights plus a light head, split by whole video, ONNX export;
  - `eval_regions.py`: per-video, per-class IoU and Dice, comparison images, run-off-predicted-as-background and race-car-predicted-as-car-park checks.

**Data.** `人工标注/区域标注/` holds 38 frames from the six reviewed videos:

- 20 automatic drafts (shot01, hua2, hua3);
- 18 empty templates;
- 0 reviewed.

F1 Start and Solberg are not included.

**Checks run.**

- 7 unit tests pass.
- Training and evaluation stop with "BLOCKED" (exit 3), and the ONNX backend stops with "NO SEGMENTATION MODEL" (exit 2).
- On hua3 the race-area prior tagged all 4,898 detections and 336 truth boxes without changing a row.
- A synthetic smoke test trained 30 steps, exported ONNX and ran through `segment_regions.py` on a 4K frame. It only checks that the code runs, and that model is not kept.

**Details.** `人工标注/区域标注/README.md` (in Chinese).

