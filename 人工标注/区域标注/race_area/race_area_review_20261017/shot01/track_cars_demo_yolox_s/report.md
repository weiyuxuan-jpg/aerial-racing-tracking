# Multi-object tracks: `shot01_area_demo`

Generated 2026-10-17 15:20 by `scripts/track_cars.py` from `data/raw/shot01_aerial.mp4`, frames 0-120 (24.00 fps). These are **car tracks from the detector** `yolox_s.onnx`.

**Not measured:** no ground truth exists for this video, so detection and tracking quality are not quantified (未定量验证). Tracks are not events: a stop, a departure from the road or a vanishing car needs the event logic and a person.

## Detector

- weights `models/yolox_s/yolox_s.onnx` (sha256 `c5c2d13e59ae883e...`), format yolox, input 640, classes ['car'], score >= 0.3, tiles 640 px (overlap 0.25), whole frame too: True
- licence and origin of the weights: as recorded by the user (`data/SOURCES.md`); this tool cannot check them.

## Run

- boxes per frame: median 5.0, max 9
- possible cuts (registration failed or inlier ratio < 0.3; every track ends there): none
- tracks confirmed: 9; identity events: {'overlap': 11, 'ambiguous': 9, 'ended': 3, 'resumed': 1}

## Tracks

| track | frames | matched | duration s | uncertain frames | reasons | ended |
|---|---|---|---|---|---|---|
| 1 | 2-120 | 118 | 4.96 | 16 | ambiguous, overlap | video end |
| 2 | 2-47 | 6 | 1.92 | 11 | ambiguous, overlap | unmatched for 31 frames |
| 3 | 4-120 | 114 | 4.88 | 0 | - | video end |
| 5 | 8-120 | 110 | 4.71 | 0 | - | video end |
| 7 | 16-86 | 22 | 2.96 | 1 | resumed | unmatched for 31 frames |
| 8 | 31-109 | 42 | 3.29 | 0 | - | unmatched for 31 frames |
| 10 | 47-120 | 29 | 3.08 | 0 | - | video end |
| 13 | 73-120 | 37 | 2.0 | 0 | - | video end |
| 18 | 107-120 | 14 | 0.58 | 0 | - | video end |

## Reading the identity flags

- `ambiguous`: another box or track was almost as good a match: the ID may have jumped.
- `overlap`: two tracks overlap (crossing cars, or one box covering two cars).
- `resumed`: matched again after a gap: the same car is likely, not certain.
- `resume_refused`: colours differed after a gap, so a new ID was started instead.
- `no_motion`: camera motion unknown for the frame.

From the first uncertain frame on, treat a track's identity as unconfirmed until a person checks it (`tracks_sheet.jpg`, `tracks.mp4`).

## Next

To follow one car with the full single-target pipeline (monitor, re-acquisition, stop candidates):

```bash
python scripts/track_cars.py data/raw/shot01_aerial.mp4 --shot shot01_area_demo --out-dir 人工标注/race_area_review_20261017/shot01/track_cars_demo_yolox_s --export <track id>
python scripts/pick_box.py --config configs/generated/shot01_area_demo_track<id>.yaml --shot shot01_area_demo_track<id> --write
python scripts/run_real_shot.py --config configs/generated/shot01_area_demo_track<id>.yaml --shot shot01_area_demo_track<id>
```
