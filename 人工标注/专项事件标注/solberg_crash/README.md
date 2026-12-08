# solberg_crash: small annotation set (DRAFT, needs human verification)

**Status:** first draft made by Claude (an AI assistant) from close visual inspection of the
frames, on 2026-10-15. It is not an independent human annotation. A person must check it frame by
frame before any number computed from it is reported. Off-track candidates evaluated against this
draft are a pipeline demonstration only.

**Footage:** `data/raw/solberg_crash.mp4`, the analysis copy of `素材/航拍冲出赛道.mp4`: a
screen recording of a WRC broadcast clip (RTBF, Dailymotion). **It is not licensed** for this
project (proposal 6.2 requires permission or an open licence), so nothing derived from it may be
published or shared. Spectators are visible near the crash: no person-level analysis is done, and
any figure would need faces blurred. Frame numbers are those of the analysis copy (25 fps); map
them back to the recording with `data/raw/solberg_crash_frames.csv`
(`first_capture_time_s` = time in the original screen recording).

## Files

| File | Contents |
|---|---|
| `frames.csv` | Every 5 frames from 75 to 325, plus transition frames: state, car visibility, car box and ground point where the car was measured by zooming in (27 frames), notes |
| `events.csv` | Event times confirmed frame by frame, with confidence |
| `check_boxes.csv` | 5 extra reference boxes for `scripts/eval_reinit.py` (provenance inside) |
| `visibility_corrections.csv` | Frames 200, 205, 207: `frames.csv` says hidden, but the front of the car is already out of the bushes (from ~198). `scripts/eval_reinit.py` applies them on top of `frames.csv` (`--no-corrections` does not); `frames.csv` itself is unchanged |
| `road_seeds.json` | Annotator input for the road: seed points on the road per keyframe, exclusion boxes, mask settings, uncertain regions, and which frames each keyframe serves (`use_for`) |
| `road.json` | Drivable-road polygons per keyframe (full-resolution px of that keyframe), made by `scripts/draft_road_annotation.py` from the seeds and reviewed on `road_review.jpg` |

## Definitions

- **States:** `on_road` (car on the road surface), `near_edge` (the car body overlaps the road
  edge), `off_road` (the whole car is off the road), `stopped_after_collision` (stationary off the
  road after the impact), `unclear` (the car cannot be seen well enough to judge).
- **Ground point:** the car's footprint centre. In the top-down part (frames < 205) the box
  centre; in the zoomed oblique side views (>= 205) the box centre moved down by 10 % of the box
  height, because the visible wheels are at the bottom of the box. Accuracy about +-0.2 car widths.
- **Departure onset:** the first frame where the ground point is outside the road edge.
- **Road:** the drivable surface (tarmac / gravel), not verges or grass. Edges hidden by dust,
  spectators or shadow are listed as `uncertain` regions in `road_seeds.json` and not invented.

## Timeline (analysis frames; source s; original recording s)

| Frames | What happens |
|---|---|
| 75-104 | On the road, approaching a left-hand bend lined with spectators |
| 106-118 | Straddles the left (outer) edge of the bend; ground point crosses it at ~113 (4.52 s; recording 11.37 s) |
| 120-164 | On the grass outside the bend, running roughly parallel to the road |
| 139-147 | Unclear: fast camera swing, car blurred |
| 165-207 | Unclear: car hidden behind vegetation (front partly out from ~198, see `visibility_corrections.csv`) |
| 208-213 | Comes out of the bushes on the inside of the lower (right-hand) bend |
| 214-221 | Crosses the road (about 0.3 s on the tarmac) |
| 222-224 | Crosses the right edge; ground point off the road from ~224 (8.96 s; recording 15.85 s) |
| 225-258 | Into the vine rows |
| 259-268 | Unclear: under tree foliage (the impact probably happens here; not visible) |
| 270-275 | Beside a tree trunk; a bright light at the front of the car (cause not determined) |
| 276-329 | Stationary until the clip ends (partly under canopy after ~305) |

## What still needs a human

1. Check every state and box in `frames.csv`, especially the transitions (106-118, 208-225) and the
   frames marked `box_uncertain`.
2. Check the road polygons on `road_review.jpg`; redraw where needed, and mark uncertain edges.
3. Confirm or correct the event times in `events.csv`.
4. Ideally have a second person annotate the same frames independently, to measure agreement.

Frames before 75 have no road map: the early footage is hazy, and the tarmac there has the same
colour as the vines, so the road was not guessed.
