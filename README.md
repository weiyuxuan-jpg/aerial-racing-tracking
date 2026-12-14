# Tracking race cars from a moving aerial camera

EECE 5639 Computer Vision, Fall 2026, Northeastern University.
Team: Yuxuan Wei (code, data and experiments) and Tong Xiaoxing (slides, recording and checks).

In an aerial follow shot, the camera pans and zooms with the car. Anything measured in image coordinates
therefore mixes the car's motion with the camera's: a car that stops while the camera stops still seems
to move, and a parked car seems to drive during a pan. This project registers every frame to one fixed
reference frame of the ground (one homography per frame). It then tracks the target car and measures its
trajectory, speed and stops in that frame.

The detailed working guide is in Chinese: [README.zh-CN.md](README.zh-CN.md). Most notes in `docs/` and
`人工标注/` ("manual annotations") are in Chinese too. The code, docstrings and this page are in English.

## Pipeline

| Stage | Method | Code |
|---|---|---|
| A. Registration | Grid-bucketed Shi–Tomasi corners and pyramidal KLT with a forward–backward check. A RANSAC homography is refined by least squares, with broadcast overlays masked. There are four conditions: C0 no compensation, C1 frame-to-frame chaining, C2 keyframe chaining (a keyframe every 2 s), C3 direct anchoring to the reference frame | `src/aerialrace/registration/` |
| B. Reference and units | Reference-frame pixels and car sizes (sqrt(w·h) of the initial box, shorter than a car length); the ground point is the box centre. There is no metric calibration | `src/aerialrace/reference/` |
| C. Tracking | CSRT guided by the background, with a health monitor and automatic re-acquisition. Smoothing uses a constant-velocity Kalman filter (Mahalanobis gate) and an RTS smoother | `src/aerialrace/tracking/`, `src/aerialrace/pipeline/stage_c.py` |
| D. Stop candidates | A stop is flagged when the speed stays below α × the preceding speed for at least T_d. Stops are matched one to one at a temporal IoU of at least 0.3 | `src/aerialrace/events/`, `src/aerialrace/pipeline/stage_d.py` |

## Data

- **Synthetic shots** have exact ground truth (`src/aerialrace/synthetic/`). They are 30 s follow shots at
  1080p and 24 fps. RQ3 uses 40 test shots with 44 stops plus decoys. RQ4 sweeps 7 difficulty factors
  over 5 levels.
- **Real shots** are registered in `configs/splits.yaml`:

  | Shot | Stratum | Role | Length | Venue |
  |---|---|---|---|---|
  | shot01 | full-size | dev | 23 s | Indianapolis Motor Speedway (IMS) |
  | hua3 | full-size | dev | 24 s | IMS |
  | bend_race | full-size | dev | 28 s | IMS |
  | hua2 | full-size | test (same venue as dev) | 46 s | IMS |
  | track_parking | full-size | test | 35 s | unseen |
  | karting | kart | test | 36 s | unseen |

  - Parameters were tuned on the dev shots only.
  - Test shots always run with frozen parameters. Every test run is logged in `data/test_runs.csv`.
- **Footage** is not in this repository. Sources and licences are listed in `data/SOURCES.md`.
- **Real-data ground truth** is in `data/annotations/<shot>/`: landmarks, tyre points, target boxes and
  stops. The protocol is `docs/annotation_protocol.md`.
- **AI use in the ground truth:** it was drafted and reviewed by AI (Claude); only shot01's reference
  frame was annotated by hand. The record is `docs/claude_annotation_20261207.md`.

## Results

These numbers come from the final full rerun on 2026-12-08. `docs/results_index.md` lists every result
table and the command that makes it.

- **RQ1, registration:**
  - On a synthetic 30 s follow shot, frame-to-frame chaining (C1) drifts to 13.9 px. Keyframe chaining
    (C2) and anchoring (C3) stay at 0.11 px.
  - C2 beats C1 on 6 of 6 real shots. C2's median error is 0.25–5.9 px, and C3 is at most 1.4 px
    wherever it can anchor.
  - On the near-static hua2, C1 drifts to 26.7 px, which is worse than no compensation (9.3 px).

  ![RQ1 on real shots](docs/figures/rq1_real_landmarks.png)
- **RQ2, position:**
  - The median position error falls from 2.2–3.1 car sizes (C0) to 0.29–0.36 car sizes (C2) on
    full-size shots with camera motion (a car size is sqrt(w·h) of the initial box).
  - With the annotated ground point, registration alone is 0.66 px on shot01 under C2, against 13.1 px
    for the full pipeline. What remains is tracking and the ground-point proxy.

  ![RQ2 on real shots](docs/figures/rq2_real_position.png)
- **RQ3, stops:**
  - C0 finds none of the 44 synthetic test stops, because the camera stops with the car. C1 and C2 find
    all 44, with no false alarm.
  - The real test shots hold no scorable target-car stops (10 were required), so real stops are reported
    as cases only. For example, Solberg's off-track stop is found by C1 and C2 and missed by C0.
- **RQ4, failures:**
  - In single-factor synthetic sweeps, C1 breaks much earlier than C2. For example, C1 breaks at a zoom
    rate of 0.05/s and C2 at 0.2/s. C3 never broke in the tested range.
  - On real shots, failures concentrate in pans, zoom and parallax.
  - The C2 residual flags registration failures with an AUC of 0.90 on synthetic data and 0.95 on the
    full-size test shots. The second figure rests on only 9 real failures from one shot, so it is
    directional evidence.

  ![RQ4 warning signals](docs/figures/rq4_signal_auc.png)

**Limitations:**
- The real ground truth was drafted and reviewed by AI, not checked point by point by a person.
- There are few test shots: 2 full-size (one at the dev venue) and 1 kart.
- There are no scorable real stops.
- There is no metric calibration.
- The ground is modelled as a plane, so parallax is measured, not modelled.

## Reproducing

```bash
uv sync                                       # Python 3.12 and the locked dependencies
uv run pytest                                 # the test suite
uv run python scripts/make_tables.py --list   # every result table and its status
uv run python scripts/make_synthetic.py       # synthetic shots with exact ground truth
uv run python scripts/synthetic_drift.py      # RQ1 on synthetic data
```

- The synthetic experiments need no footage.
- The real-footage experiments need the videos in `data/raw/` (see `data/SOURCES.md` and
  `data/README.md`).
- Each result-writing script leaves a `run_info.json` next to its outputs (`src/aerialrace/runinfo.py`).
  It records the SHA-256 of every output and the command line. It also holds a configuration snapshot,
  the code state, the library versions and the hashes of every input.
- `presentation/live_demo.command` runs the whole pipeline on shot01 in about 88 s on a laptop. It then
  checks its output files byte for byte against the reported run.

## Repository layout

| Path | Contents |
|---|---|
| `src/aerialrace/` | The library: registration, reference frame, tracking, events, pipeline, evaluation, synthetic data, run records |
| `scripts/` | One script per experiment or table; `make_tables.py` runs them in dependency order |
| `configs/` | `default.yaml`, the shot registry `splits.yaml`, experiment and race-area configs |
| `tests/` | pytest suite |
| `data/` | Real-data annotations, footage sources (`SOURCES.md`), the test-run log |
| `人工标注/` | Annotation workspace: car boxes, region masks, event labels, and the Level 3 detector and segmentation experiments |
| `docs/` | Annotation protocol, findings per task, results index, AI annotation record, figures |
| `presentation/` | Generators for the presentation deck and its figures, and the live-demo recorder |
| `tools/publish_snapshot.py` | Builds this public snapshot from the local repository |

## How AI was used

- Code, annotation drafts and their review were done with Claude (Anthropic) under Yuxuan Wei's
  direction.
- The slides and speaker notes were also drafted with Claude.
- Real-data ground truth is AI-drafted and AI-reviewed; every step is logged in the project records.

## What is not included

This repository is a curated snapshot of the local development repository. `tools/publish_snapshot.py`
lists what is left out and why. Commit hashes quoted in `docs/` refer to that local history.

The following are not included:
- videos, extracted frames and model weights (licences and size);
- generated outputs, apart from the figures in `docs/figures/`;
- the per-box prediction dumps of the Level 3 detector experiments (their reports and summaries are
  kept);
- course documents and the slide team's working notes.
