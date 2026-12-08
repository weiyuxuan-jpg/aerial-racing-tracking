# 航拍林地赛道赛车：赛道 / 场地区域掩码（AI 初稿，待用户审核）

> **状态：AI draft / 待用户审核。** 这 6 帧的记录 `status` 都是 `draft_pending_review`（自动初稿，待人工审核），另外写入了 `annotation_status: "AI draft / 待用户审核"`。`annotator` 和 `reviewer` 为空。这些掩码没有加入任何数据划分，也不是真值。只有经你审核并 `--approve` 后，才算完成的人工标注。

> **2026-10-20 AI 复查之后，状态没有变：仍是 AI draft / 待用户审核（`draft_pending_review`）。** 这次只是 AI 逐帧复查并修正了明显错误，不是人工审核。`annotator`、`reviewer` 仍为空，没有加入任何数据划分。复查记录见文末“2026-10-20 AI 复查记录”。

> **按用户决定修改（2026-10-18，待用户确认）：** 右侧环形弯内侧的红白路肩原被颜色规则分为 `runoff_grass`，现已改为 `track`。每帧只改了路肩这一条带（约 790–1,300 px，全部是 runoff_grass→track），逐帧特写在 `review/review_20261018_user_decisions/`。这只是按决定修改初稿，不是审核：状态仍是 `draft_pending_review`，`reviewer` 仍为空。修改前的文件保存在 `review/before_user_decisions_20261018/`（附 SHA-256）。
>
> **按用户决定修改（2026-10-19）：**
> - 被颜色规则划成 `track` 的砂石带和浅色砂土带改为 `runoff_grass`（近景和中景；远处的后直道、S 弯和远处环形弯未处理）；
> - 第 150 帧黄车车身、第 375 帧一块暗沥青改为 `track`；
> - 维修墙末端的轮胎堆改为 `fixed_scene`（第 0、25、50、88、150 帧；第 375 帧原本就对）。
>
> 这仍只是按决定修改初稿，不是审核：状态仍是 `draft_pending_review`，`reviewer` 仍为空。修改前的文件保存在 `review/before_user_decisions_20261019/`（附 SHA-256）。对照图在 `review/review_20261019_user_decisions/`：`overview_before_after.jpg`（6 帧总览）、`<帧号>_before_after.jpg`、`<帧号>_changes.jpg`（只显示改动的像素）、`fixes_closeups.jpg`（车身、暗沥青、轮胎堆特写）。

## 类别口径

沿用 [`../classes.yaml`](../classes.yaml) 和已确认的规则，没有改动类别定义。
- 远处的树木、天空和幼树林都归入 `fixed_scene`。
- 维修楼、维修墙、龙门架、广告牌和护栏也归入 `fixed_scene`。
- 图例见 `review/legend.jpg`。

## 帧选择

用最远点采样选出 6 帧：0、25、50、88、150、375。这 6 帧覆盖镜头平移前后的各个视角；近处的维修区、维修楼、停车场和远处的弯道群都包含在内。

## 方法（AI 初稿，没有使用分割模型）

1. **手画多边形：** 在第 150 帧上画多边形，然后用 SIFT 单应变换映射到其他帧。画了这些对象：天空、森林和幼树林（一个多边形），维修区，维修楼，维修墙，龙门架，广告牌，护栏，远处的轮胎墙。
2. **近处单独画：** 近处的建筑在不同帧之间视差较大，所以：
   - 第 0、25、50 帧的近处部分，在第 0 帧上画好再映射；
   - 第 88、375 帧的近处部分，直接在各自帧上画。
3. **颜色规则区分赛道和缓冲区：** 在森林线以下的地面范围内，灰色低饱和度的像素（Lab 色度 < 12 且 L > 110）判为沥青，标 `track`；其余标 `runoff_grass`。这种做法沿用了 shot01 用灰绿颜色阈值描赛道的先例。规则得到的轮廓转成多边形保存：被沥青包围的草地岛按层级记为 `runoff_grass`。
4. **红白路肩（2026-10-18 按用户决定补加）：** 颜色规则之后，再画手描的路肩多边形，类别为 `track`。路肩内缘在第 150 帧上描出，用环形弯附近局部拟合的单应变换映射到各帧。
5. **砂石带（2026-10-19 按用户决定补加）：** 在当前的 `track` 里，找出颗粒感明显（亮度局部标准差大）或比附近沥青偏黄的地面，且与草地相连、宽度至少 5 px，改为 `runoff_grass`。平整的沥青、紧贴沥青的白色边线、路肩外 8 px 内、赛车框，以及广告牌、维修墙末端、楼梯旁花坛附近都不处理。远处的后直道、S 弯和远处环形弯（每帧单独划出范围）也不处理，因为那里路面窄、轮胎印多，纹理判断分不清路面和砂石。
6. **个别修正（2026-10-19）：** 第 150 帧黄车车身和第 375 帧暗沥青原被颜色规则当成草地岛，改为 `track`；轮胎堆按暗色像素圈出，改为 `fixed_scene`。
7. **与赛车框独立：** 掩码与赛车框互不参考，没有用区域删除任何车框。

## 各类别覆盖（占整帧像素 %）

| 帧 | track | runoff_grass | pit | parking_paddock | fixed_scene | uncertain |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 16.9 | 26.2 | 8.3 | 1.1 | 47.5 | 0 |
| 25 | 15.1 | 27.4 | 7.4 | 0.7 | 49.4 | 0 |
| 50 | 13.4 | 28.3 | 6.8 | 0.3 | 51.2 | 0 |
| 88 | 14.9 | 28.4 | 7.3 | 0 | 49.4 | 0 |
| 150 | 13.9 | 28.3 | 7.1 | 0 | 50.7 | 0 |
| 375 | 12.7 | 30.0 | 4.1 | 0 | 52.8 | 0.4 |

（2026-10-20 AI 复查修正后的数值。2026-10-19 把砂石带改为 runoff_grass 后，track 每帧减少约 1.3–2.0 个百分点；2026-10-20 的修正每帧再改动约 0.5–1.2% 的像素。）

- `parking_paddock` 只出现在第 0–50 帧：左下角维修楼后的铺装区，停着一辆红色轿车。
- 颜色规则划出的边界没有额外标出 `uncertain` 过渡带，所以 `uncertain` 的比例很低。边界处请重点检查。

## 文件

与其他区域素材目录相同：
- `labels/`、`masks/`、`previews/`
- `manifest.csv`、`changes.csv`、`ai_draft_polygons.yaml`
- `review/`：包括 `contact_sheet.jpg`、`legend.jpg`、`class_coverage_percent.csv`、`difficult_boundaries.csv`
- `review/review_20261018_user_decisions/`（路肩特写）、`review/review_20261019_user_decisions/`（砂石带和三处修正的对照图）
- `review/before_user_decisions_20261018/`、`review/before_user_decisions_20261019/`：两次修改前的备份

## 请重点检查

完整清单见 `review/difficult_boundaries.csv`，主要是以下几项：
1. **颜色规则的误分：**
   - 红白路肩：已按你的决定改为 `track`，请看特写确认；
   - 砂石带：已按你的决定改为 `runoff_grass`，请看 `review/review_20261019_user_decisions/` 核对；部分白线外侧还留有 3–6 px 的 `track` 窄条，远处道路旁的砂石未处理；
   - 彩色标线可能被分为 `runoff_grass`；
   - 阴影处的边界有锯齿。
2. **新发现、未改的问题：** 第 88 帧维修墙多边形偏到维修通道上（真正的墙末端和护栏是 `track`）；第 0、375 帧各有一块广告牌部分标成 `track`；第 0、25、50 帧楼梯旁花坛有一小块是 `track`。
3. **维修区的范围：** 从维修楼到维修墙之间都标为 `pit`，其中包括停车的边缘。
4. **第 25、50 帧的近处边缘：** 这部分由第 0 帧映射而来，请核对。
5. **森林线与地面的交界。**

审核和批准方法同其他视频，使用 `scripts/annotate_regions.py --video 航拍林地赛道赛车`。

## 2026-10-20 AI 复查记录（仍是待审核初稿）

**1. 检查范围：** 6 个掩码帧（0、25、50、88、150、375）逐帧查看，把类别边界画在原图上放大核对。对应的赛车框共 88 个，没有改动。

**2. 掩码改动（5 帧；第 150 帧未改）：**

| 帧 | 改动像素（占整帧） | 类别变化（像素） | 原因 |
|---:|---:|---|---|
| 0 | 24,074（1.16%） | runoff_grass→fixed_scene 13,597；track→fixed_scene 5,986；fixed_scene→runoff_grass 4,115；parking_paddock→fixed_scene 272；fixed_scene→track 104 | 两块广告牌按本帧重画；楼梯和花坛改为 fixed_scene |
| 25 | 23,066（1.11%） | runoff_grass→fixed_scene 14,095；track→fixed_scene 4,909；fixed_scene→runoff_grass 3,675；parking_paddock→fixed_scene 276；fixed_scene→track 111 | 同上 |
| 50 | 21,896（1.06%） | runoff_grass→fixed_scene 9,253；track→fixed_scene 9,029；fixed_scene→runoff_grass 3,180；parking_paddock→fixed_scene 301；fixed_scene→track 133 | 同上 |
| 88 | 25,394（1.22%） | track→fixed_scene 14,460；fixed_scene→pit 7,797；track→pit 2,683；fixed_scene→track 229；pit→fixed_scene 225 | 维修墙多边形原先偏到墙左侧 15–25 px（落在维修通道上），改为按真实墙体描出，补画墙端护栏，空出的维修通道带改回 pit |
| 375 | 9,600（0.46%） | fixed_scene→runoff_grass 6,245；runoff_grass→fixed_scene 1,891；track→fixed_scene 1,427；fixed_scene→track 37 | 两块广告牌按本帧重画 |

- 广告牌：原多边形由第 150 帧映射而来，在第 0、25、50、375 帧有偏移，部分牌面被标成 track，牌旁草地反被标成 fixed_scene。第 88、150 帧的位置正确，没有改。
- 楼梯和花坛：在维修楼多边形外，颜色规则把楼梯标成 track、灌木标成 runoff_grass；它们属于维修楼平台，改为 fixed_scene（在第 0 帧画，映射到 25、50 帧）。
- 对照图在 `review/review_20261020_ai_recheck/`：`<帧号>_before_after.jpg`（左为修改前，右为修改后）、`<帧号>_changes.jpg`（只显示改动像素，按新类别着色）、`overview_before_after.jpg`、`summary.json`。

**3. 需要你审核的问题：**
- 2026-10-18 改成 track 的红白路肩，还等你确认。
- 2026-10-19 的砂石带修改：部分白线外侧还留有 3–6 px 的 track 窄条；远处的后直道、S 弯和远处环形弯旁边的砂石没有处理。
- 第 88 帧新描的墙和护栏边界。
- 维修区范围，以及第 25、50 帧近处由第 0 帧映射来的边缘。
- 详见 `review/difficult_boundaries.csv`。

**4. 当前审核状态：** `draft_pending_review`（AI draft / 待用户审核），`reviewer` 为空。

**5. 新增或修改的文件：**
- 修改：
  - 第 0、25、50、88、375 帧的 `labels/<帧号>.json`（追加了 `history` 条目）、`masks/<帧号>.png`、`previews/<帧号>.jpg`
  - `manifest.csv`、`changes.csv`、`ai_draft_polygons.yaml`
  - `review/contact_sheet.jpg`、`review/class_coverage_percent.csv`、`review/difficult_boundaries.csv`
  - 本 README
- 新增：
  - `review/review_20261020_ai_recheck/`：12 个文件
  - `review/before_ai_recheck_20261020/`：修改前的 `labels/`、`masks/`、`ai_draft_polygons.yaml`、`manifest.csv`、`changes.csv`、README、`difficult_boundaries.csv`、`class_coverage_percent.csv`，附 `SHA256SUMS.txt`

**7. 实际运行的检查（2026-10-20）**

- 三段 18 帧的 `masks/*.png` 都与标注记录重新栅格化的结果逐像素一致；状态全部为 `draft_pending_review`，`annotator`、`reviewer`、`reviewed_at` 全空；`manifest.csv` 与记录一致。
- 每个修改帧都与 `review/before_ai_recheck_20261020/labels/` 中的备份逐像素比较过，表中像素数就是比较结果；没有修改的帧与备份完全相同。
- 训练读取：`reviewed_frames()` 只返回原有 6 段已审核的 38 帧，这三段的 18 帧初稿全部被拒绝；`splits_proposal.yaml` 里没有这三段。
- 原视频 SHA-256 不变；其他视频的标注文件都没有变化；没有生成 PDF；没有 git 提交；没有训练模型，也没有运行正式评估。
