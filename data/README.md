# data/

| Folder | Contents | In git? |
|---|---|---|
| `raw/` | Licensed footage, one file per shot (ASCII names, e.g. `shot01_aerial.mp4`) | No |
| `annotations/` | Landmarks (estimation / evaluation split), tyre points, stop intervals. Since 2026-10-18 the human annotations live in `人工标注/`: car boxes in `人工标注/赛车标注/`, region masks in `人工标注/区域标注/`, the Solberg event reference (formerly `annotations/solberg_crash/`) in `人工标注/专项事件标注/solberg_crash/` | Yes |
| `reference/` | Track reference images R (orthophoto / track map / first keyframe), overlay masks, pit-lane masks | Yes, if licence allows |
| `synthetic/` | Generated sequences with exact ground truth | No (regenerate from code) |

Log every clip in [SOURCES.md](SOURCES.md) before using it.

## Synthetic ground truth (`synthetic/<scenario>/`, from `scripts/make_synthetic.py`)

Coordinates: **frame** = pixels of that frame, **ref** = pixels of frame 0 (the reference
keyframe r), **world** = pixels of the background image (the track plane, ~10 px per metre).

| File | Contents |
|---|---|
| `frames.mp4` | The rendered shot (H.264, so slightly lossy) |
| `ground_truth.npz` | `t_s`, `G_frame_from_world` (n,3,3), `H_ref_from_t` (n,3,3) = exact H_{0<-t}, `pose` (n,6). With a car: `car_ground_point_{frame,ref,world}` (n,2), `car_bbox_frame` (n,4: x, y, w, h), `car_tyres_frame` (n,4,2), `car_speed_ref_px_s` (n,), `car_visible` (n,), `car_occluded_fraction` / `car_shaded_fraction` (n,), `stops_slow_s` (k,2). With rivals: `rival_bbox_frame` (n,r,4), `rival_ground_point_{frame,world}` (n,r,2), `rival_gap_px`, `rival_speed_px_s` (n,r), `rival_lateral_px` (r,) |
| `car_track.csv` | One row per frame: ground point in all three coordinate systems, heading, speeds (world px/s, ref px/s, and raw image px/s = what C0 sees), box, box centre / bottom-centre / tyre-contact centroid (the three ground-point proxies of proposal 5.4), `visible`, `occluded_fraction`, `shaded_fraction`, `stopped`, `in_stop_interval` |
| `stops.json` | Each stop: `stopped_s` (speed exactly 0) and `slow_s` (speed <= alpha * speed before the stop, proposal 5.6), also in frames. Match detections against `slow_s`. With occluders also `occluders`: kind, extent along the track, times, polygon (world px) |
| `preview.mp4`, `car_speed.png` | Ground truth drawn on the frames; true vs. raw-image speed |

Initial box for the tracker (Stage C, "manual" init): row 0 of `car_bbox_frame`.

### Harder shots (RQ4)

- **Occluders** (`occluders` in a scenario) are static bands along the centre line, placed where
  the target's ground point is during `time_s` (or between arc lengths `arc_px`). A `bridge`
  hides the cars (its deck is drawn over them); a `shadow` darkens them. Being part of the plane,
  they leave every homography exact. `occluded_fraction` is the share of the target's drawn body
  under a bridge (rasterised at world resolution); the box stays the full (amodal) box.
- **Rivals** (`rivals`) drive the target's centre line at a programmed gap (`gap_px` keyframes,
  smoothstep in between) and lateral offset (`lateral_px`, + = right of travel); they inherit the
  target's look unless given their own `colour`. The camera follows the target only.
- **Difficulty knobs** (`aerialrace.synthetic.difficulty`, `difficulty:` in a scenario): sensor
  noise, motion blur (length at the peak image speed; an exposure above one frame interval is a
  blur-only knob), zoom oscillation, jitter scale, camera roll, an occluder, a rival.
- `scripts/rq4_sweep.py` renders its shots in memory (lossless, no `frames.mp4`) and writes no
  files here; its front ends and ground truth are cached under `outputs/rq4/shots/`.
