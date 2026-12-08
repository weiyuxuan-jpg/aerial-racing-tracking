# 人工标注文件夹说明

本目录覆盖两个现有视频的完整时间范围，抽帧间隔为 0.5 秒（不是逐视频帧标注）。当前 CSV 是 AI 辅助标注草稿，不是已经由人工确认的 ground truth。所有行的 `checked_by` 留空，使用前必须复核。

- `shot01/car_boxes_draft.csv`：每个采样帧的赛车候选框；框候选经过裁剪图视觉抽查，但位置来自运动候选，可能漏车或边界不紧。
- `solberg_crash/car_boxes_draft.csv`：主要拉力赛车的可见框草稿；部分来自项目已有 AI 草稿或轨迹，遮挡和运动候选阶段误检较多，需重点逐帧检查。无法可靠确定的帧未伪造框。
- `*/frames/`：原始分辨率抽样帧。
- `*/annotated_previews/`：当前草稿框叠加预览。
- `*_contact_sheet.jpg`、`*_motion_suggestions.jpg`、`*/proposal_review/`、`solberg_early_grid.jpg`：检查候选和帧位置用的中间图。
- `*/boxes_template.csv`：项目原始空白标注模板。

`shot01` 候选裁剪在本轮视觉检查中均显示为赛车，但这不证明每帧没有漏检；`solberg_crash` 中的运动候选包含很多植被、观众、台标和光标，故没有把这些候选直接作为赛车框。Solberg 视频来源许可仍需确认，未经许可不要将其标注或衍生数据公开、分享或用于对外发布。

训练检测器前，请人工检查所有框、补上遗漏车辆、核实无车帧，并填写 `checked_by`。不要把这些草稿用于报告准确率或当作独立测试真值。
