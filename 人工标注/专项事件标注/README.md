# 专项事件参考标注

这里存放针对单个事件的参考标注。这类标注**既不是普通的赛车边界框，也不是区域掩码**，所以没有计入 [`../赛车标注/`](../赛车标注/README.md) 或 [`../区域标注/`](../区域标注/README.md) 的统计。

## Solberg 冲出赛道（`solberg_crash/`）

| 项目 | 内容 |
|---|---|
| 视频 | `data/raw/solberg_crash.mp4`。这是项目从 `素材/航拍冲出赛道.mp4` 生成的分析副本：25 fps 重新编码，和原文件不是同一份文件，帧号也不同。帧号对应关系见 `data/raw/solberg_crash_frames.csv`。两份视频的标注不合并 |
| 原位置 | `data/annotations/solberg_crash/`，2026-10-18 原样移到这里，SHA-256 不变 |
| 原说明 | [`solberg_crash/README.md`](solberg_crash/README.md)（英文原文） |
| 文件 | `frames.csv`：逐帧状态、可见性、车框和接地点（27 帧量过）<br>`events.csv`：事件时间<br>`check_boxes.csv`：5 个补充参考框<br>`visibility_corrections.csv`：200、205、207 帧的可见性修正<br>`road_seeds.json`、`road.json`：道路边界多边形<br>`road_review.jpg`：道路审查图<br>`annotation_review.csv`：逐项审核记录 |
| 审核状态 | **AI 初稿（Claude，2026-10-15），不是独立的人工标注。** `annotation_review.csv` 共 34 项：<br>• 16 项已由项目成员 Yuxuan Wei 于 2026-10-15 在对话中确认或决定，按原记录保留：其中 6 项不采纳建议，4 项由成员决定，2 项保留记录的时间段，2 项被 R30–R32 取代，另有 2 项的状态仍是待人工确认（含 1 项观察）<br>• 18 项仍是“pending human confirmation”（待人工确认） |
| 与赛车框的关系 | Solberg 的普通赛车框表在 [`../赛车标注/solberg_crash/annotations/car_boxes_draft.csv`](../赛车标注/solberg_crash/annotations/car_boxes_draft.csv)（21 框，已审核）。本目录的 `frames.csv` 和 `check_boxes.csv` 中的车框是事件参考，与它是两套独立的标注，不合并 |
| 与区域掩码的关系 | `road.json` 只用于判定车辆是否偏离道路，不属于 `../区域标注/` 的类别体系 |

### 使用它的代码（路径已更新）

- `configs/default.yaml`：`real_shots.solberg_crash.events` 已改为 `人工标注/专项事件标注/solberg_crash/events.csv`。
- `scripts/eval_reinit.py`：`ANN` 常量已更新。
- `scripts/eval_offtrack.py`：`--ann` 默认值已更新。
- `scripts/draft_road_annotation.py`：用法示例已更新。
- `scripts/prepare_video.py`：先查找 `人工标注/专项事件标注/<镜头名>/`，再查找旧位置 `data/annotations/<镜头名>/`。
- `.vscode/launch.json`：两个启动项的参数已更新。

### 相关文档（位置未变）

- `docs/solberg_annotation_review.md`：审核项与决定。
- `docs/solberg_crash_findings.md`
- `docs/reinit_findings.md`
- `docs/vanishing_car_alert_rule.md`
