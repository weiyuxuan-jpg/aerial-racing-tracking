# New-video preparation (`scripts/prepare_video.py`)

Date: 2026-10-15. The tool prepares a config draft and target **candidates** for a new video. It
does not detect cars, and it does not judge accidents: the pipeline's outputs remain stop and
off-road *candidates* for human review.

## 1. What the project has for finding cars

Checked on 2026-10-15:

- **No detection framework is installed.** None of torch, torchvision, ultralytics, onnxruntime,
  tensorflow, openvino or mediapipe is in `.venv`.
- **No model files exist.** There is no `*.pt`, `*.pth`, `*.onnx`, `*.caffemodel`, `*.weights`
  or similar in the project or `.venv`, and no torch, Hugging Face or Ultralytics cache in the
  home folder.
- **OpenCV has no weights to run.** It ships a DNN module, but there are no weights for it and no
  Haar cascades (`cv2/data` is empty).
- **The `detector` extra is declared but not installed.** `pyproject.toml` lists
  `detector = ["ultralytics>=8.3"]`. Installing it pulls in PyTorch, and the first use downloads
  weights; neither was done.

So the tool has **no car detector**. **Update 2026-10-16:** it can now run local ONNX detector
weights if a person supplies them (`--detector-weights`). Previews and the report then keep model
detections (`DET`, with score), motion candidates (`MOV`) and earlier human boxes (`REF`) apart.
Inventory, models, licences and the multi-car tracker are in
`docs/detection_and_multi_tracking.md`. Without weights, target candidates come from
**motion-compensated frame differencing**: blobs that move against the camera-compensated background, the same idea as the
re-acquisition module's motion source (`tracking/reacquire.py`). A candidate may be a car, a
person, dust, smoke, shaken vegetation, a mouse cursor in a screen recording, or a registration
error. A car that stands still or is hidden yields no candidate. The `motion` score is evidence
of motion, not a probability that the blob is a car.

## 2. Usage and outputs

```bash
python scripts/prepare_video.py VIDEO --shot NAME
```

Optional flags: `--samples 8`, `--max-targets 4`, `--config BASE`, `--config-out FILE`,
`--out-dir DIR` and `--force`.

Detector flags, all off by default:

- `--detector-weights M.onnx` (a local file; nothing is downloaded);
- `--detector-format yolox|yolov8` and `--detector-decoded`;
- `--detector-classes car`, `--detector-names FILE`, `--detector-input 640`,
  `--detector-score 0.3`;
- `--tile 640` (0 = whole frame only) and `--no-full-frame`.

Missing or unreadable weights, or an output layout the decoders do not read, print
`NO DETECTOR: ...` and stop with exit code 2. The tool never falls back to motion candidates
silently. VS Code launchers: `New video: prepare a config draft ...`,
`New video: draw / correct a target box ...` and `New video: whole pipeline ...`.

| Output | Where | Contents |
|---|---|---|
| Config draft | `configs/generated/<shot>.yaml` | `extends: ../default.yaml`, then one `real_shots` entry per suggested target: `<shot>_t1`, `<shot>_t2`, and so on. Every line carries a comment: measured, estimate, suggestion, or needs a person. A `multi_shots.<shot>` block (source `detector` or `motion`) feeds `scripts/track_cars.py` |
| Report | `outputs/prepare/<shot>/report.md` | Video check, cuts and repeated frames, registration check, overlay and moving-object candidates, a field-status table, what is not generated, next steps, limits |
| Previews | `outputs/prepare/<shot>/representative_frames.jpg`, `targets.jpg` | Sampled frames, with a legend. `DET` model boxes are solid green with their score; `MOV` motion candidates are dashed orange (`P` = persistent); `REF` earlier human boxes are dashed white; overlays are magenta with confidence. Up to 3 frames with `REF` boxes are added to the samples. The start frame shows the suggested targets and their source, plus enlarged crops |
| Data | `outputs/prepare/<shot>/candidates.json` | Everything measured, for scripts |

- **Nothing is overwritten.** An existing draft or report needs `--force`, and
  `configs/default.yaml` is never written.
- **Names are checked.** A shot name that already exists in the base config is refused.
- **Previews stay local.** They contain frames of the footage and live under `outputs/`, which
  git ignores.
- **The draft is not ignored.** `configs/generated/` is not in `.gitignore`. Drafts hold local
  video paths, so decide whether to commit them.
- **Licences are not checked.** Check the licence (`data/SOURCES.md`) before using a video in
  the project.

Then:

```bash
python scripts/pick_box.py --config configs/generated/<shot>.yaml --shot <shot>_t1 --write
python scripts/run_real_shot.py --config configs/generated/<shot>.yaml --shot <shot>_t1
```

## 3. How it works

1. **Video check.** One decoding pass gives:
   - size, header and timestamp frame rates, header and decoded frame counts, duration;
   - per-frame picture change on 160 px grey thumbnails.

   A **possible cut** is a change of at least 6x the median (and at least 12 grey levels)
   together with a histogram-correlation drop below 0.7. A **repeated frame** differs from the
   previous one by less than 0.15 grey levels. The screen recording's repeats differ by 0-0.1;
   the pilot clip's slowest drone frames by at least 0.29.
2. **Overlay candidates.** In 24 frames spread over the clip (960 px wide), the tool looks for
   edges that sit at the same screen pixels in at least 80 % of them while the picture changes.
   - **Why edges:** they also find semi-transparent logos, whose pixels change with the
     background but whose letter outlines stay put.
   - **Confidence:** the edges' persistence, scaled down when the picture barely changes (a
     still camera).
   - **The draft** gets only candidates with a confidence of at least 0.9; the rest are only
     listed.
3. **Sampled frames.** The tool picks 8 frames spread over the segments between possible cuts.
   At each one:
   - **Registration check:** the configured frame-to-frame registration (`registration`) runs
     over the 7 frames before it, giving the inlier ratio, the residual, the failed quality
     checks and the camera's zoom, roll and shift per frame.
   - **Motion map:** frame t is differenced against t-3 and t-6, each warped into t, at up to
     1280 px wide. Overlays and a 25 % margin around them are masked.
   - **Blobs:** those above 4x the median difference (at least 12 Lab units), at least 0.4 % of
     the frame width.
   - **Persistent:** a blob also found at t-1, where the camera motion puts it. Its own speed
     against the background is reported.
4. **Suggestions.**
   - `init_frame`: the earliest sampled frame with a persistent candidate.
   - Targets: up to 4 non-overlapping candidates there, persistent first, then by motion.
   - `reference: local` when the median zoom exceeds 0.5 %/frame or the roll 0.2 deg/frame,
     since the chain into frame 0 then degenerates, as on solberg_crash; otherwise `frame0`.

## 4. Which fields are measured, suggested, or left to a person

| Field | Status |
|---|---|
| `video` | measured (the input path) |
| `init_frame` | suggestion |
| `init_box` | suggestion; **needs a person** (often loose, or on the wrong object) |
| `overlay_boxes` | suggestion; **needs a person** (fixed logos only; graphics that come and go are missed) |
| `reference` | suggestion, from sampled camera motion |
| `car_length_px` | estimate (longer side of the suggested box); only scales the Kalman noise |
| `reinit_boxes`, `hidden_spans` | reviewer inputs; empty |
| `end_frame` | null; set it before a cut |
| `approx_px_per_m`, `car_size_m` | **null = scale unknown**: no km/h anywhere |
| `registration` override | not set; the report gives the check, and only a test run can justify an override |
| road polygons, events, incident labels | **not generated** |

**The registration is checked, not tuned.** The pipeline computes the camera motion at run time.
That does not mean the parameters suit the new video; the report says how they did on the sampled
windows.

## 5. Changes to existing code (backward compatible)

- **`aerialrace.config.load_config`.** A top-level `extends: <file>` loads that config first and
  deep-merges this one over it. Configs without it load exactly as before; a test checks this
  for `configs/default.yaml`. `scripts/run_real_shot.py --config` and
  `scripts/pick_box.py --config` therefore work on a draft. `pick_box --write` edits the draft's
  text with the existing editor, keeping its comments.
- **Several targets need no new schema.** `real_shots` is already "one target per entry": shot01,
  shot01_pack and shot01_green_pair share one video. The draft simply has one entry per target,
  and `--shot <name>` works as before.
- **`scripts/run_real_shot.py`: unknown scale.** `approx_px_per_m: null` turns off frame-0 km/h,
  and `car_size_m: null` turns off local km/h. Speeds then stay in px_ref/s and car sizes/s in
  the summaries, timelines, plots, review video and reports, which say so. The frame-0-vs-local
  comparison plot, which needs km/h, is skipped.
- **`scripts/run_real_shot.py`: empty box.** An empty `init_box` stops with the `pick_box.py`
  command to run.
- **Existing shots are unchanged.** shot01 was run for 60 frames with the old and new
  `run_real_shot.py` (outputs in a temporary folder). Every trajectory, stop, report and
  local-reference file is byte-identical; only the runtime fields in `summary.json` differ.

## 6. How it connects to the existing pipeline

- **Tracking and stop candidates.** `run_real_shot.py --config <draft> --shot <shot>_t1` runs the
  full existing pipeline: registration C0-C3, guided CSRT, the track-health monitor,
  re-acquisition, Kalman + RTS, stop candidates in frame 0 and in the local reference, the review
  video and the reports. Speeds come in px/s and car sizes/s unless a scale is added.
- **Off-road candidates.** These need a road annotation for the shot: keyframe polygons, drafted
  with `scripts/draft_road_annotation.py` from seed points and checked by a person. The tool does
  not guess a road.
- **Vanishing-car alert.** It is a rule draft (`docs/vanishing_car_alert_rule.md`), not
  implemented.

## 7. Check on the two local clips (a sanity check, not an evaluation)

| | shot01 (pilot, drone, no overlays) | solberg_crash (unlicensed broadcast; internal use only) |
|---|---|---|
| Video check | 557 frames, 24 fps, no cut, 0 % repeated | analysis copy: 330 frames, 25 fps, no cut |
| Registration | all sampled links valid; suggests `frame0` (as configured) | 79 % valid (high residual); suggests `local` (as configured) |
| Overlays | none in the draft; three scene regions listed at 0.85-0.88 | RTBF and WRC logos found (0.96, 0.99), matching the hand-set boxes; nothing else |
| Moving-object candidates | the 4 suggested targets at frame 68 are all cars on the top straight; one box at 495 covers two cars in a row | car among the candidates at 4 of 8 sampled frames (79, 114, 150, 257); missed at 43 (small; rank 41 of 114) and 222 (large, uniform paint: no blob); hidden at 186, standing at 293 |
| Suggested targets | usable starting points (boxes loose) | at frame 43 **none is the car** (blobs on the field, the screen recording's cursor): a person must pick it |

## 8. Limits

- **No detector.** Only moving objects are found. People, dust, smoke, vegetation, cursors and
  replay graphics can all become candidates.
- **Several cars.** Candidates are blobs, not identities. Cars close together merge into one box,
  and nothing tells look-alike liveries apart. The same car on two sampled frames is not linked.
- **Occlusion.** A car under a bridge, trees or dust gives no blob on those frames.
- **Large, slow-looking cars.** A big car with uniform paint that moves little relative to its
  own size gives only edge slivers (solberg_crash 222).
- **Cuts.** They are found from picture changes only, as candidates. A missed cut can spoil a
  differencing window, and the pipeline has no cut handling.
- **Small cars.** At up to 1280 px wide, a car below ~15 px there can be missed in 4K wide shots.
- **Sampling.** Only 8 frames are analysed; the car may be missing from all of them.
- **Overlays.** Fixed logos only, with a threshold chosen on two clips. Graphics that come and go
  are missed.

## 9. A safe path to a real car detector

Steps 1 and 3 of the earlier plan are now in place, without any model:

- **Detector interface:** `aerialrace/detection.py`, local ONNX weights through OpenCV DNN,
  with tiling for small cars.
- **`DET` as a separate source:** in this tool and in `scripts/track_cars.py`.

Still open:

- choosing and approving a licensed model, and downloading it by hand;
- labelling every car on licensed frames (`scripts/make_box_template.py`);
- per-video scoring (`scripts/eval_detections.py`) before relying on it.

See `docs/detection_and_multi_tracking.md`, which also lists the models and licences (sections
2 and 5). A person still accepts each target; no box is confirmed automatically.
