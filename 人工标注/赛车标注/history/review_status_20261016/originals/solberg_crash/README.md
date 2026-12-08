# Box every car: `solberg_crash`

Video `data/raw/solberg_crash.mp4`, 28 frames chosen every 0.5 s. The frames are in `frames/`.

1. For each frame, add **one row per car** that is at least partly visible: `x, y, w, h` in
   full-resolution pixels (top-left corner, width, height), as tight as the visible car.
2. `car_id`: the same number for the same car across frames *if you are sure*; otherwise leave it
   empty and set `identity_certain = no`. Similar liveries, crossings and cars hidden in between
   are exactly where identity is unsure.
3. `visibility`: `full`, `partial` (cut by the frame edge, dust, trees, another car) or
   `glimpse`. A car you cannot see at all gets no row; write it in `notes` of the frame's row if
   you know it is there.
4. `occluded_by`: vegetation, bridge, dust, overlay (logo / graphic), cursor, other car, edge.
5. Keep the placeholder row of a frame with no car, with `car_id` empty and `notes = no car`.
6. Fill `annotator` (who drew it) and, after a second person checked it, `checked_by`.
7. Do not copy boxes from a detector or from the motion candidates.

When done, save it as `data/annotations/solberg_crash/car_boxes.csv`. Evaluate per video:

    python scripts/eval_detections.py --truth data/annotations/solberg_crash/car_boxes.csv \
        --pred outputs/multi/solberg_crash/detections.csv --video data/raw/solberg_crash.mp4

Training a detector on these boxes needs a split **by video**: frames of one video never go to
both training and validation (neighbouring frames are near-copies).
