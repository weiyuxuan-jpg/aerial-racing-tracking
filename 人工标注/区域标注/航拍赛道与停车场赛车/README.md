# 航拍赛道与停车场赛车：赛道 / 场地区域掩码（AI 初稿，待用户审核）

> **状态：AI draft / 待用户审核。**
> - 6 帧的记录 `status` 都是 `draft_pending_review`（自动初稿，待人工审核）。
> - 每条记录写入了 `annotation_status: "AI draft / 待用户审核"`。
> - `annotator`、`reviewer` 均为空。
> - 这些掩码不是真值，也没有加入任何数据划分。
> - 只有你审核并执行 `--approve` 后，才算完成的人工标注。

> **2026-10-20 AI 复查之后，状态没有变：仍是 AI draft / 待用户审核（`draft_pending_review`）。** 这次只是 AI 逐帧复查并修正了明显错误，不是人工审核。`annotator`、`reviewer` 仍为空，没有加入任何数据划分。复查记录见文末“2026-10-20 AI 复查记录”。

> **用户反馈（2026-10-18）：** 维修通道带的两条边线没有问题。多边形没有改动，只在每条记录的 `history` 和 `changes.csv` 中记下这条反馈。这只是对单项的确认，不是对整套掩码的审核：状态仍是 `draft_pending_review`，`reviewer` 仍为空。

## 类别口径

沿用 [`../classes.yaml`](../classes.yaml) 和已确认的规则，没有改动任何类别定义。

## 帧选择

用最远点采样选出 6 帧：0、240、390、644、779、930。这 6 帧覆盖了：
- 两条直道；
- 维修通道；
- 围场停车场；
- 看台；
- 底部弯道；
- 赛道外的草地和农田。

## 方法（AI 初稿，没有使用分割模型）

1. 用 51 个抽帧之间的 SIFT 单应变换链，把镜头向下平移拍到的画面拼成第 0 帧坐标下的拼图。每对相邻帧约 1,500–2,900 个内点。
2. 在拼图上手工画多边形，再映射到各帧。画的区域有：
   - 椭圆赛道：外缘 → 内墙或维修通道线；
   - 维修通道带：右直道内侧两条线之间，沿弯道内侧延伸到白线岛尖端；
   - 中间围场停车场；
   - 左侧出口服务道路；
   - 看台后的小停车场；
   - 内墙、外墙、看台、建筑、轮胎墙、树木；
   - 赛道外的草地（runoff_grass）。
3. 每帧先铺一层 `uncertain`。右侧外墙以外的地带、底部树篱和农田保持 `uncertain`。
4. 掩码与赛车框互相独立：不因车框改变地面类别，也没有用区域删除任何车框。

## 各类别覆盖（占整帧像素 %）

| 帧 | track | runoff_grass | pit | parking_paddock | fixed_scene | uncertain |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 16.6 | 8.1 | 4.7 | 48.0 | 10.7 | 11.9 |
| 240 | 17.2 | 10.1 | 5.1 | 45.2 | 9.3 | 13.1 |
| 390 | 21.5 | 18.0 | 5.0 | 34.3 | 6.9 | 14.4 |
| 644 | 15.6 | 36.8 | 3.0 | 14.7 | 4.4 | 25.6 |
| 779 | 11.9 | 33.8 | 1.8 | 5.5 | 9.2 | 37.8 |
| 930 | 5.8 | 28.4 | 0 | 0 | 15.1 | 50.6 |

六个类别在本片段中都出现了。（表中是 2026-10-20 AI 复查修正后的数值。）

## 文件

文件结构与其他区域素材目录相同：
- `labels/`、`masks/`、`previews/`
- `manifest.csv`、`changes.csv`、`ai_draft_polygons.yaml`
- `review/`：`contact_sheet.jpg`、`legend.jpg`、`class_coverage_percent.csv`、`difficult_boundaries.csv`

## 请重点检查

完整清单见 `review/difficult_boundaries.csv`。重点是以下几项：

1. **维修通道带：** 两条边线已由用户确认没有问题（2026-10-18）。
2. **围场停车场：** 范围包括沿内墙停车的草地边带。
3. **右侧外墙以外：** 墙与看台之间的草地、步道目前标为 `uncertain`。
4. **底部边界：** 弯道外缘和内墙下段已在 2026-10-20 重新测量（见下）；右下轮胎墙和小路的位置仍是目测。

审核和批准方法与其他视频相同，使用 `scripts/annotate_regions.py --video 航拍赛道与停车场赛车`。

## 2026-10-20 AI 复查记录（仍是待审核初稿）

**1. 检查范围：** 6 个掩码帧（0、240、390、644、779、930）逐帧查看，把类别边界画在原图上放大核对。对应的赛车框共 260 个（见赛车标注目录）。

**2. 掩码改动（6 帧都有）：**

| 帧 | 改动像素（占整帧） | 类别变化（像素） |
|---:|---:|---|
| 0 | 2,134（0.23%） | runoff_grass→track 959；track→runoff_grass 932；parking_paddock→fixed_scene 231；track→fixed_scene 9；parking_paddock→track 3 |
| 240 | 5,473（0.59%） | track→fixed_scene 2,102；runoff_grass→track 1,924；track→runoff_grass 811；parking_paddock→fixed_scene 485；runoff_grass→fixed_scene 150；parking_paddock→track 1 |
| 390 | 9,389（1.02%） | track→runoff_grass 3,901；track→fixed_scene 2,923；runoff_grass→track 1,763；parking_paddock→fixed_scene 472；runoff_grass→fixed_scene 330 |
| 644 | 9,231（1.00%） | track→runoff_grass 3,303；track→fixed_scene 2,892；runoff_grass→track 2,187；parking_paddock→fixed_scene 499；runoff_grass→fixed_scene 350 |
| 779 | 7,212（0.78%） | track→runoff_grass 3,509；track→fixed_scene 2,394；runoff_grass→track 997；runoff_grass→fixed_scene 312 |
| 930 | 2,618（0.28%） | track→runoff_grass 1,982；runoff_grass→track 636 |

原因：
1. **赛道外边界（左直道到底部弯道）：** 原为目测多边形，有两处错位：
   - 左直道下段向赛道内缩进 5–15 px，白色边线和一条沥青被标成 runoff_grass；
   - 底部弯道右侧向草地外扩 10–16 px。

   已改为测量结果：沿以底部弯道中心为起点的射线，测量“沥青和白色边线”与“草地、砂土”的分界，取 6 帧中位数，各帧之间一般相差 1–2 px；路面上的车辆不会打断测量。右直道外侧墙和轮胎墙段测量不到，没有改。
2. **底部弯道内侧的混凝土内墙：** 原被标成 track，而左直道内墙已是 fixed_scene。已补画为 fixed_scene：墙体亮带测量宽约 3 px，外加 1–2 px 余量；墙的阴影仍属 track。墙在围场开口处结束。
3. **右直道尽头的大轮胎堆：** 原被标成 track 或 runoff_grass，已改为 fixed_scene。

源多边形改在第 0 帧坐标系中，再按原有单应变换链映射到各帧，与初稿的做法相同。对照图在 `review/review_20261020_ai_recheck/`：`<帧号>_before_after.jpg`、`<帧号>_changes.jpg`、`overview_before_after.jpg`、`summary.json`。

**3. 需要你审核的问题：**
- 新的外边界和内墙宽度。内墙按亮带标注，是否应包括墙的阴影面？
- 右侧外墙以外的 uncertain 带（墙与看台之间的草地、步道），以及底部树篱和农田。
- 围场范围：包括沿内墙停车的草地边带。
- 右下轮胎墙和小路的位置是目测的。
- 维修通道带的两条边线你已确认，这次没有改。
- 详见 `review/difficult_boundaries.csv`。

**4. 当前审核状态：** `draft_pending_review`（AI draft / 待用户审核），`reviewer` 为空。

**5. 新增或修改的文件：**
- 修改：
  - 6 帧的 `labels/<帧号>.json`（追加了 `history` 条目）、`masks/<帧号>.png`、`previews/<帧号>.jpg`
  - `manifest.csv`、`changes.csv`、`ai_draft_polygons.yaml`
  - `review/contact_sheet.jpg`、`review/class_coverage_percent.csv`、`review/difficult_boundaries.csv`
  - 本 README
- 新增：
  - `review/review_20261020_ai_recheck/`：14 个文件
  - `review/before_ai_recheck_20261020/`：修改前的 `labels/`、`masks/`、`ai_draft_polygons.yaml`、`manifest.csv`、`changes.csv`、README、`difficult_boundaries.csv`、`class_coverage_percent.csv`，附 `SHA256SUMS.txt`

**7. 实际运行的检查（2026-10-20）**

- 三段 18 帧的 `masks/*.png` 都与标注记录重新栅格化的结果逐像素一致；状态全部为 `draft_pending_review`，`annotator`、`reviewer`、`reviewed_at` 全空；`manifest.csv` 与记录一致。
- 每个修改帧都与 `review/before_ai_recheck_20261020/labels/` 中的备份逐像素比较过，表中像素数就是比较结果；没有修改的帧与备份完全相同。
- 训练读取：`reviewed_frames()` 只返回原有 6 段已审核的 38 帧，这三段的 18 帧初稿全部被拒绝；`splits_proposal.yaml` 里没有这三段。
- 原视频 SHA-256 不变；其他视频的标注文件都没有变化；没有生成 PDF；没有 git 提交；没有训练模型，也没有运行正式评估。
