# solberg_crash 赛车标注：已由用户人工复核

**状态（2026-10-16）：** `car_boxes_draft.csv` 中 21 帧、每帧 1 个框（共 21 个）已由用户（Yuxuan Wei）逐行人工复核，确认没有问题。表中每行 `checked_by = Yuxuan Wei`，`review_status = 已由用户人工复核（2026-10-16）`。

- **未进入框表的 7 帧：** 168、180、192、204、264 帧记为遮挡或不确定，保持无框；312、324 帧没有标注框。这 7 帧都已复核，见 `frame_review.csv`，但它们不在框表中，评估时不计，也不当作无车帧。
- **先前评估报告列出的疑似问题：** 第 0 帧框的位置，以及第 144、156 帧的插值框，用户已复核，确认无需修改。
- 文件名中的 "draft" 是历史名称；`annotator` 和 `annotation_source` 列仍记录最初生成框的方式。复核时只更新了复核元数据和说明，框坐标、帧号、类别和框数都没有改变。原文件保存在 `人工标注/review_status_20261016/originals/`。
- **适用范围：** 可用于这段视频的本地检测评估。只有 21 个框、一段视频，不能据此声称结果适用于任意航拍视频。这段素材未获授权，只能内部使用，标注和衍生数据都不得公开或分享。
- 下方 "Box every car" 是当初的标注模板说明，保留作记录。

---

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
