# 区域标注（赛道/场地区域掩码）

本目录集中存放**逐像素区域标注**（掩码）及其直接配套材料，包括：
- 各素材的标注记录、掩码、预览和审核状态；
- 类别口径、修改前后对照图、审核与修改记录；
- 用这些掩码训练、验证、测试的分割实验；
- 比赛区域标记 / 过滤的结果报告。

相关目录：
- 赛车边界框在 [`../赛车标注/`](../赛车标注/README.md)。
- Solberg 的事故事件、道路边界和可见性修正属于专项事件参考标注，放在 [`../专项事件标注/solberg_crash/`](../专项事件标注/solberg_crash/README.md)。其中的道路多边形（`road.json`）是事件判定用的参考，**不是**本目录的区域掩码，也不计入本目录。
- 本目录于 2026-10-18 整理：只移动文件，不改内容；移动前后所有文件的 SHA-256 一致。旧路径与新路径的对照见 [`../整理记录_20261018/`](../整理记录_20261018/README.md)。

**本目录就是区域标注库的根目录。** 工具默认读写这里，包括 `scripts/annotate_regions.py`、`eval_regions.py`、`train_region_seg.py`、`segment_regions.py`、`lovo_region_seg.py` 和 `make_region_templates.py`，旧默认值 `人工标注/region_segmentation` 已全部改为 `人工标注/区域标注`。代码按 `<根目录>/<素材键>/{frames,labels,masks,previews}` 的结构读取，所以每个素材目录内部的结构不能改名。

## 素材索引

统计口径：
- “掩码帧数”指 `labels/*.json` 标注记录的数量，它与 `masks/*.png` 一一对应。
- 标注记录（JSON）是唯一的源数据，掩码可以由记录重新生成。
- `frames/` 中的图片是赛车标注抽样帧的**副本**（区域标注库要求在本目录内保存一份），不计为额外的抽帧或标注。

| 素材键（目录） | 素材 / 视频 | 掩码帧数 | 审核状态 | 预览 / 记录 |
|---|---|---:|---|---|
| `shot01/` | 航拍赛车画面，`data/raw/shot01_aerial.mp4`（符号链接，指向 `素材/航拍赛车画面.mp4`，两者是同一视频） | 6 | **已审核**（Yuxuan Wei，2026-10-18） | `shot01/previews/`、`shot01/manifest.csv`、`shot01/changes.csv` |
| `single_lap/` | 单车跑圈，`素材/航拍单车跑圈素材.mov` | 6 | **已审核**（Yuxuan Wei，2026-10-18） | `single_lap/previews/` 等 |
| `overtaking/` | 超车，`素材/航拍超车素材.mov` | 6 | **已审核**（Yuxuan Wei，2026-10-18） | `overtaking/previews/` 等 |
| `truck/` | 航拍卡车比赛，`素材/航拍卡车比赛.mp4` | 6 | **已审核**（Yuxuan Wei，2026-10-18） | `truck/previews/` 等 |
| `hua2/` | 航拍赛车画面2，`素材/航拍赛车画面2.mp4` | 6 | **已审核**（Yuxuan Wei，2026-10-18；同日按用户决定修改后重新审核） | `hua2/previews/` 等 |
| `hua3/` | 航拍赛车画面3，`素材/航拍赛车画面3.mp4` | 8 | **已审核**（Yuxuan Wei，2026-10-18） | `hua3/previews/` 等 |
| `航拍俯视赛道赛车/` | `素材/航拍俯视赛道赛车.mp4` | 6 | **AI draft / 待用户审核**（`draft_pending_review`，2026-10-18 初稿，reviewer 为空；同日按用户决定把原 uncertain 区域改为 runoff_grass、直道下边界改到斜线网格下侧白线，仍未审核；2026-10-20 AI 复查：未发现明显错误，未改） | [`航拍俯视赛道赛车/README.md`](航拍俯视赛道赛车/README.md)、`previews/`、`review/` |
| `航拍林地赛道赛车/` | `素材/航拍林地赛道赛车.mp4` | 6 | **AI draft / 待用户审核**（同上；按用户决定修改过：10-18 红白路肩改为 track，10-19 砂石带改为 runoff_grass、黄车车身和暗沥青改为 track、轮胎堆改为 fixed_scene；10-20 AI 复查修正第 88 帧维修墙、第 0/25/50/375 帧广告牌、第 0/25/50 帧楼梯和花坛；仍未审核） | [`航拍林地赛道赛车/README.md`](航拍林地赛道赛车/README.md)、`previews/`、`review/` |
| `航拍赛道与停车场赛车/` | `素材/航拍赛道与停车场赛车.mp4` | 6 | **AI draft / 待用户审核**（同上；用户已确认维修通道带两条边线无误，其余未审核；2026-10-20 AI 复查：重测赛道外边界，补画底部弯道内墙和轮胎堆） | [`航拍赛道与停车场赛车/README.md`](航拍赛道与停车场赛车/README.md)、`previews/`、`review/` |

合计 9 段素材、56 帧：原有 6 段 38 帧全部已审核；2026-10-18 新增的三段 18 帧是 AI 初稿，待用户审核，没有写入 `splits_proposal.yaml`。训练和评估脚本只使用已审核的帧，不会用到这些初稿。F1 Start 和 Solberg 没有区域掩码。shot01 与 hua3 是同一场地（IMS，用户 2026-10-18 确认）。

每个素材目录内部的结构（由代码规定）：

| 文件 / 目录 | 内容 |
|---|---|
| `labels/<帧号>.json` | 标注记录，是源数据：多边形、状态、标注者、审核者、修改历史 |
| `masks/<帧号>.png` | 由记录生成的类别掩码（不进 git） |
| `previews/<帧号>.jpg` | 审核用叠加预览 |
| `frames/<帧号>.jpg` | 标注所用帧（赛车标注抽样帧的副本） |
| `manifest.csv` | 每帧一行，由标注记录重新生成 |
| `changes.csv` | 只追加的修改日志 |
| `ai_draft_polygons.yaml` | AI 初稿多边形，属于历史记录 |

标注记录和 `manifest.csv` 中的 `image` 字段是生成时的来源路径，例如 `人工标注/航拍赛车画面2/frames/000000.jpg`。为了不改动审核过的记录，这个字段保持原值。这些路径现在对应 `人工标注/赛车标注/<素材>/frames/`，代码读的是本目录内的 `frames/` 副本，不读这个字段。

## 类别口径

[`classes.yaml`](classes.yaml)：

| id | 名称 | 含义 |
|---|---|---|
| 0 | track | 赛道 |
| 1 | runoff_grass | 缓冲区、草地、可能的事故区域 |
| 2 | pit | 维修区、维修通道 |
| 3 | parking_paddock | 停车场、围场、服务道路，以及场地外的公共道路 |
| 4 | fixed_scene | 看台、建筑、屋顶、围墙、广告牌，远处的树木和天空 |
| 5 | uncertain | 不确定 |
| 255 | — | 未标注（训练和评估时忽略） |

- 用户口头说的“第 1–6 类”按上表的顺序数，例如“第 5 类”指 fixed_scene。
- 完整规则、工具用法和审核流程见 [`metadata/README_区域标注工作流程_原文.md`](metadata/README_区域标注工作流程_原文.md)。这是原文，里面的相对路径基于旧目录。
- 数据缺口、场地表和后续标注重点见 [`metadata/data_gaps_20261018.md`](metadata/data_gaps_20261018.md)。

## 审核与修改记录

| 位置 | 内容 |
|---|---|
| `review/review_record_20261017_hua2_hua3.csv` | 2026-10-17 hua2、hua3 排除区多边形的审核记录 |
| `review/review_record_20261018_overtaking_single_lap_truck.csv`、`review_record_20261018_hua3_shot01.csv`、`review_record_20261018_hua2.csv` | 2026-10-18 各素材的审核记录 |
| `review/review_record_20261018_buildings_hua2_shot01.csv` | 建筑改为固定场景的类别审核记录 |
| `review/review_record_20261018_user_decisions_hua2_shot01.csv` | 按用户决定修改（hua2 B、C、E 带，shot01 树冠）的记录 |
| `review/review_20261018_buildings/`、`review/review_20261018_user_decisions/` | 修改前后对照图和 `summary.json` |
| `review/review_20261018_hua2_pit/` | hua2 维修区复核图 |
| [`tools/`](tools/) | 修改掩码用的一次性脚本，属于修改历史。脚本通过 `parents[1]` 定位库根目录，所以必须放在本目录下。脚本说明里的旧路径不影响运行 |
| [`splits_proposal.yaml`](splits_proposal.yaml) | 训练 / 验证 / 测试的视频级划分，用户 2026-10-18 确认 |

## 训练、验证、测试与评估

| 报告 | 内容 |
|---|---|
| [`training_runs/20261018_first_model/`](training_runs/20261018_first_model/README.md) | 第一个区域模型：训练 single_lap、overtaking、truck，验证 hua2，测试 shot01 + hua3。包括逐视频 IoU、逐帧对比图（`eval/<视频>/comparisons/`）和预测结果 |
| [`training_runs/20261018_lovo/`](training_runs/20261018_lovo/README.md) | 留一视频交叉验证，共 7 折、4 种配方。包括逐类、逐视频结果表和逐帧对比图 |
| [`evaluations/demo_runs/hua3_race_area_prior/`](evaluations/demo_runs/hua3_race_area_prior/) | 以 hua3 比赛区域配置为先验的逐像素结果演示 |

上述两个实验训练时用的是 2026-10-18 建筑、树冠修改**之前**的掩码；修改后没有重新训练。区域工作已按用户决定暂停，等补充了新场地的数据再继续。

**模型权重没有移动。** 按整理要求，这两个实验的 `model.onnx`、`model.pth` 以及推理时必需的同目录 `model.json`（共 87 个文件，约 1.7 GB）仍在原位置 `人工标注/region_segmentation/training_runs/<实验>/…/model/`，与上表实验目录中的相对路径一一对应，详见 [`../region_segmentation/README.md`](../region_segmentation/README.md)。

## 区域标记 / 区域过滤（比赛区域配置）

| 报告 | 内容 |
|---|---|
| [`race_area/race_area_review_20261016/`](race_area/race_area_review_20261016/README.md) | shot01 比赛区域过滤：区域内外检测指标、候选区域拼图 |
| [`race_area/race_area_review_20261017/`](race_area/race_area_review_20261017/README.md) | 只标记、不删除的区域统计，涉及 shot01、hua2、hua3、truck。包括候选区域、`sampled_H.npz`，以及 `tools/` 中的候选区域脚本 |

比赛区域配置文件本身留在 `configs/race_areas/`，包括 `shot01.yaml` 和 `candidates/`。`hua3_candidate.yaml` 引用的 `sampled_H.npz` 已改为本目录下的新路径。F1 Start 框初筛所用的区域多边形属于该框表的修改过程，放在 [`../赛车标注/f1_start_crash/metadata/race_area_filter_regions.json`](../赛车标注/f1_start_crash/metadata/race_area_filter_regions.json)。

## 保存在项目其他位置的相关内容（未移动）

- 原始视频：`素材/`、`data/raw/`。来源和授权见 `data/SOURCES.md`。
- 代码：`src/aerialrace/regions.py`、`src/aerialrace/region_store.py`，以及 `scripts/annotate_regions.py`、`make_region_templates.py`、`segment_regions.py`、`train_region_seg.py`、`eval_regions.py`、`lovo_region_seg.py`、`filter_race_area.py`、`eval_zones.py`。
- 区域配置：`configs/race_areas/`。
- 说明文档：`docs/detection_and_multi_tracking.md`（区域分割一节）。
