# 赛车标注（赛车边界框）

本目录集中存放**赛车边界框**标注及其直接配套材料：当前标准框表、抽帧图、预览、审核记录、历史草稿和备份，以及直接以这些框表为真值的检测评估和训练实验。

- 区域掩码在 [`../区域标注/`](../区域标注/README.md)。
- Solberg 的事故事件、道路边界和可见性修正属于专项事件参考标注，在 [`../专项事件标注/solberg_crash/`](../专项事件标注/solberg_crash/README.md)。它们不是普通赛车框，没有计入本目录的框数。
- 2026-10-18 整理：只移动文件、不改内容，移动前后所有文件的 SHA-256 一致。旧路径与新路径的对照见 [`../整理记录_20261018/`](../整理记录_20261018/README.md)。

## 素材索引

统计口径：
- “框数”= 标准框表中有坐标的行数；“有框帧数”= 其中不同帧号的数量；“抽样帧”= `frames/` 中的 JPG 数。
- 只统计每段素材 `annotations/` 下的一张标准框表。`history/` 中的同步副本、原始备份、审核前草稿，以及评估目录里的真值副本，都**不计**为额外标注。
- 所有标注都只覆盖抽样帧，不是逐帧标注。

| 素材（目录） | 视频路径 / 别名 | 标准框表 | 框数 | 有框帧数 / 抽样帧 | 审核状态 |
|---|---|---|---:|---:|---|
| 航拍赛车画面（`shot01/`） | `data/raw/shot01_aerial.mp4`，是指向 `素材/航拍赛车画面.mp4` 的符号链接（同一文件，SHA-256 相同）。“shot01”与“航拍赛车画面”为同一视频，只计一次 | [`shot01/annotations/car_boxes_draft.csv`](shot01/annotations/car_boxes_draft.csv) | 464 | 47 / 47 | **已由用户人工复核**（Yuxuan Wei，2026-10-16），全部 464 行 |
| Solberg 冲出赛道（`solberg_crash/`） | `data/raw/solberg_crash.mp4`：项目用 `scripts/make_analysis_copy.py` 由 `素材/航拍冲出赛道.mp4` 生成的分析副本（25 fps 重新编码，与原文件哈希不同，帧号不同；对应关系见 `data/raw/solberg_crash_frames.csv`）。两者不是同一文件，标注不合并 | [`solberg_crash/annotations/car_boxes_draft.csv`](solberg_crash/annotations/car_boxes_draft.csv) | 21 | 21 / 28（另 7 个抽样帧不在框表中，不参与评估） | **已由用户人工复核**（Yuxuan Wei，2026-10-16），全部 21 行 |
| 单车跑圈（`single_lap/`） | `素材/航拍单车跑圈素材.mov` | [`single_lap/annotations/boxes_ai_draft.csv`](single_lap/annotations/boxes_ai_draft.csv) | 104 | 104 / 111 | **用户已审核确认**（`checked_by` = Yuxuan Wei，`review_status` =“用户已审核确认”；表中没有审核日期） |
| 超车（`overtaking/`） | `素材/航拍超车素材.mov` | [`overtaking/annotations/boxes_ai_draft.csv`](overtaking/annotations/boxes_ai_draft.csv) | 163 | 82 / 82 | **用户已逐帧核查**（`checked_by` = Yuxuan Wei，`review_status` = checked；表中没有审核日期） |
| F1 Start 发车事故（`f1_start_crash/`） | `素材/F1发车事故素材.mov` | [`f1_start_crash/annotations/boxes_ai_draft.csv`](f1_start_crash/annotations/boxes_ai_draft.csv) | 484 | 44 / 45 | **未最终审核（待审核）**：`checked_by` 全空；369 个自动候选待逐框复核，32 个待人工复核（不确定），83 个人工调整、新增或恢复的框待用户确认。不能用于训练或评估 |
| 航拍卡车比赛（`truck/`） | `素材/航拍卡车比赛.mp4` | [`truck/annotations/boxes_ai_draft.csv`](truck/annotations/boxes_ai_draft.csv)（类别 `race_truck`） | 200 | 26 / 26 | **已由用户人工复核**（Yuxuan Wei，2026-10-17） |
| 航拍赛车画面2（`hua2/`） | `素材/航拍赛车画面2.mp4` | [`hua2/annotations/boxes_ai_draft.csv`](hua2/annotations/boxes_ai_draft.csv) | 840 | 57 / 59（001080、001104 两帧：赛车已全部驶出画面） | **已由用户人工复核**（Yuxuan Wei，2026-10-17） |
| 航拍赛车画面3（`hua3/`） | `素材/航拍赛车画面3.mp4` | [`hua3/annotations/boxes_ai_draft.csv`](hua3/annotations/boxes_ai_draft.csv) | 336 | 32 / 32 | **已由用户人工复核**（Yuxuan Wei，2026-10-17） |
| 航拍俯视赛道赛车（`航拍俯视赛道赛车/`） | `素材/航拍俯视赛道赛车.mp4` | [`航拍俯视赛道赛车/annotations/boxes_ai_draft.csv`](航拍俯视赛道赛车/annotations/boxes_ai_draft.csv) | 51 | 26 / 36 | **AI draft / 待用户审核**（2026-10-18 初稿，`checked_by` 全空；2026-10-20 AI 复查：调整 35 个框） |
| 航拍林地赛道赛车（`航拍林地赛道赛车/`） | `素材/航拍林地赛道赛车.mp4` | [`航拍林地赛道赛车/annotations/boxes_ai_draft.csv`](航拍林地赛道赛车/annotations/boxes_ai_draft.csv) | 88 | 33 / 33 | **AI draft / 待用户审核**（2026-10-18 初稿，`checked_by` 全空；原 3 个待人工判断框已由用户确认是赛车；2026-10-20 AI 复查：无需修改） |
| 航拍赛道与停车场赛车（`航拍赛道与停车场赛车/`） | `素材/航拍赛道与停车场赛车.mp4` | [`航拍赛道与停车场赛车/annotations/boxes_ai_draft.csv`](航拍赛道与停车场赛车/annotations/boxes_ai_draft.csv) | 260 | 46 / 51 | **AI draft / 待用户审核**（2026-10-18 初稿，`checked_by` 全空；原 84 个待人工判断框已由用户确认是赛车，其中 83 个是等待发车的维修通道车辆；2026-10-20 AI 复查：补标 4 个、调整 89 个） |

合计 11 段素材、3,011 个框。其中已由用户审核的有 7 段、2,128 个框；未审核的有 4 段、883 个框：F1 Start 484 个，以及 2026-10-18 新增的三段 AI 初稿共 399 个（航拍俯视赛道赛车 51、航拍林地赛道赛车 88、航拍赛道与停车场赛车 260；后者 2026-10-20 AI 复查补标 4 个）。这三段新素材的目录用素材名称命名，结构为 `annotations/`、`frames/`、`previews/`（含 `box_crops/`）、`review/issues.csv`、`metadata/` 和 `README.md`；它们不能用于训练或评估，也没有加入任何划分。文件名中的 `draft` / `ai_draft` 是历史名称，为避免破坏已有引用而保留；框表是否审核过，以表内的 `checked_by` 和 `review_status`（或 `annotation_status`）为准。

## 每段素材目录的结构

| 子目录 | 内容 |
|---|---|
| `annotations/` | **当前标准版本**：标准框表，以及与它配套的逐帧状态表或审核表（shot01、solberg 为 `frame_review.csv`；truck、hua2、hua3 为 `frame_status.csv`） |
| `frames/` | 原分辨率抽样帧（JPG，不进 git） |
| `previews/` | 逐帧标注预览、联系表、模型候选预览、筛选预览 |
| `review/` | 人工审核用的检查图（漏标/误标放大图、审核页），以及逐框修改、删除记录（F1 Start） |
| `history/` | **历史 / 备份，不是当前版本**：审核前草稿（`pre_review_ai_draft/`，附 SHA256SUMS）、原始模型候选（`model_suggestions.csv`）、原始备份（`boxes_ai_draft_raw_20261016.csv`）、与标准表逐字节相同的同步副本（`boxes_racecars_filtered.csv`、`boxes_race_area_filtered.csv`）、空白模板（`templates/`）、标注过程图（`process/`） |
| `metadata/` | 素材信息：`sampling.json`（分辨率、帧率、抽帧计划），原标注说明 `README_标注说明_原文.md`（原文保留，其中的路径是整理前的旧路径；仅 shot01、solberg_crash、truck、hua2、hua3 有，single_lap、overtaking、f1_start_crash 共用 `review/README_new_video_annotations_20261016_原文.md`），F1 Start 的初筛区域 `race_area_filter_regions.json` |

各素材的配套材料：

| 素材 | 审核/问题清单 | 历史/备份 |
|---|---|---|
| shot01 | `annotations/frame_review.csv`、`review/review_crops/`、[`history/review_status_20261016/`](history/review_status_20261016/README.md)（审核前原件与哈希） | `history/process/`（运动候选、提案审查、放大图） |
| solberg_crash | `annotations/frame_review.csv`、`history/review_status_20261016/` | `history/process/` |
| single_lap、overtaking | `review/manual_review_sheets/`、`review/filtered_review_sheets/`，以及 [`review/README_new_video_annotations_20261016_原文.md`](review/README_new_video_annotations_20261016_原文.md) | `history/boxes_racecars_filtered.csv`（同步副本）、`history/model_suggestions.csv` |
| f1_start_crash | `review/box_review_changes_20261016.csv`（逐框修改记录）、`review/boxes_removed_outside_race_area.csv`（删除记录，含 `review_correction` 列）、[`review/race_area_filter_review.md`](f1_start_crash/review/race_area_filter_review.md)（每帧框数和未解决项） | `history/boxes_ai_draft_raw_20261016.csv`（原始 2,711 个候选）、`history/boxes_race_area_filtered.csv`（同步副本）、`history/model_suggestions.csv` |
| truck、hua2、hua3 | `annotations/frame_status.csv`、[`review/REVIEW_INDEX_20261017_原文.md`](review/REVIEW_INDEX_20261017_原文.md)（审核记录及原待判断项的结论） | `history/pre_review_ai_draft/` |

本类型共用的审核记录在 `review/` 下：[`README_人工标注_20261016_原文.md`](review/README_人工标注_20261016_原文.md)（shot01、solberg 的复核状态）、`REVIEW_INDEX_20261017_原文.md`、`README_new_video_annotations_20261016_原文.md`。这些文件都是原文保留，内部路径仍是整理前的路径，请对照 [`../整理记录_20261018/README.md`](../整理记录_20261018/README.md) 中的路径对照表查找。

## 评估与训练报告

只收录直接以上述框表为真值的评估和实验。评估或训练目录中的 `truth/`、`truth_copies/` 等是**评估副本**（例如为评估加了 `annotator` 列，或补了空帧占位行），不计为额外标注。

| 报告 | 涉及素材 | 内容 |
|---|---|---|
| [`evaluations/detector_eval_20261016/`](evaluations/detector_eval_20261016/README.md) | shot01、solberg_crash | 官方 YOLOX-S/L 逐视频检测评估、漏检/误检预览、参考问题清单 |
| [`evaluations/model_comparison_20261017/`](evaluations/model_comparison_20261017/README.md) | truck、hua2、hua3 | 当前 YOLOX-L 在三段新视频上的指标与预览（`truth_copies/` 为评估副本） |
| [`training_runs/20261017_yolox_finetune/`](training_runs/20261017_yolox_finetune/README.md) | single_lap、overtaking（F1 Start 未审核，已排除） | 按视频划分的两折微调与基线对比 |
| [`training_runs/20261017_tile_merge/`](training_runs/20261017_tile_merge/README.md) | shot01、single_lap、overtaking | 切块合并方式对比 |
| [`training_runs/20261017_multiview_s/`](training_runs/20261017_multiview_s/README.md) | 6 段已审核视频（shot01、single_lap、overtaking、truck、hua2、hua3） | 单个多视角模型，按整段视频留出 |
| [`training_runs/20261017_false_box_reduction/`](training_runs/20261017_false_box_reduction/README.md) | 同上 6 段 | 误框抑制、阈值选择、背景候选 |

**模型权重没有移动。** 按整理要求，训练产生的 `*.pth` 和 `*.onnx` 共 50 个文件、约 2.7 GB，仍留在原位置 `人工标注/training_runs/<实验>/…`，与上表各实验目录里的相对路径一一对应。原报告中引用的权重路径因此仍然有效。详见 [`../training_runs/README.md`](../training_runs/README.md)。

## 保存在项目其他位置的相关内容（未移动）

- 原始视频：`素材/`（`data/raw/shot01_aerial.mp4` 是符号链接，`data/raw/solberg_crash.mp4` 是分析副本），来源与授权见 `data/SOURCES.md`。
- 模型：官方权重在 `models/yolox_s/`、`models/yolox_l/`，微调后的最终模型在 `models/finetuned_racing/`。
- 代码：`src/aerialrace/detection.py`，以及 `scripts/detect_frames.py`、`eval_detections.py`、`eval_detector_matrix.py`、`review_detections.py`、`make_box_template.py`、`make_finetune_manifest.py`、`finetune_yolox.py`、`eval_tile_merge.py`。脚本中的路径示例和默认值已改为本目录。
- 标注模板（通用输出）：`outputs/box_templates/{shot01,solberg_crash}/`。
- 说明文档：`docs/detection_and_multi_tracking.md`。

## 使用规则

- 评估或训练只使用 `annotations/` 下的标准框表，并按视频分别计算，不要合并不同视频，也不要按帧随机划分。
- F1 Start 未审核，不得用于训练、验证或测试。
- 构建训练清单：`python scripts/make_finetune_manifest.py --video <名称>=人工标注/赛车标注/<目录>`。脚本会依次查找 `annotations/boxes_ai_draft.csv` 和 `metadata/sampling.json`；shot01、solberg 的表名不同，需用 `--table` 指定。
