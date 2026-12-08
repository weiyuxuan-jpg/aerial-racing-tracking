# 航拍俯视赛道赛车：赛道 / 场地区域掩码（AI 初稿，待用户审核）

> **状态：AI draft / 待用户审核。**
> - 6 帧记录的 `status` 都是区域标注库的 `draft_pending_review`（自动初稿，待人工审核），即 AI draft / 待用户审核；每条记录另写了 `annotation_status: "AI draft / 待用户审核"`。
> - `annotator` 和 `reviewer` 都为空。
> - 这些掩码不是真值，没有写入 `splits_proposal.yaml`，也没有加入任何训练、验证或测试划分。训练和评估脚本只读取已审核（reviewed）的帧，所以不会用到它们。
> - 只有用户审核后，用 `--approve` 批准，才算完成的人工标注。

> **2026-10-20 AI 复查之后，状态没有变：仍是 AI draft / 待用户审核（`draft_pending_review`）。** 这次只是 AI 逐帧复查并修正了明显错误，不是人工审核。`annotator`、`reviewer` 仍为空，没有加入任何数据划分。复查记录见文末“2026-10-20 AI 复查记录”。

> **已按用户决定修改（2026-10-18）：**
> 1. 原先标为 `uncertain`（预览中的红色）的区域都不是赛道，而是赛道缓冲区，赛车进入即属冲出赛道。这些区域已全部改为 `runoff_grass`，现在本片段没有 `uncertain` 像素。
> 2. 直道的下边界改到下侧白线，即斜线平行四边形网格最下面的那条白线。斜线带因此归入 `track`。
>
> 这两处只是按决定修改初稿，不是对整套掩码的审核：状态仍是 `draft_pending_review`（AI draft / 待用户审核），`reviewer` 仍为空。修改前的标注记录、多边形、清单和覆盖统计保存在 `review/before_user_decisions_20261018/`（附 SHA-256）；修改前后对照图和逐帧变化统计在 `review/review_20261018_user_decisions/`。

## 类别口径

沿用 [`../classes.yaml`](../classes.yaml) 和用户已确认的规则，未改动任何类别定义：

| id | 类别 | 本片段所指 |
|---|---|---|
| 0 | `track` | 比赛路面，含路肩 |
| 1 | `runoff_grass` | 缓冲区、草地、砂石区 |
| 2 | `pit` | 维修区 |
| 3 | `parking_paddock` | 停车场、围场 |
| 4 | `fixed_scene` | 护栏、轮胎墙、围栏等固定设施 |
| 5 | `uncertain` | 边界不清或无法判断 |
| 255 | — | 未标注 |

图例见 `review/legend.jpg`。

## 帧选择

共 6 帧：0、25、100、175、275、375。
- 选法沿用 `scripts/make_region_templates.py` 的最远点采样：从第一帧开始，每次选与已选帧缩略图差别最大的一帧。
- 这 6 帧覆盖镜头平移的全程，也包含有赛车的画面（275）。
- 帧图从 [`../../赛车标注/航拍俯视赛道赛车/frames/`](../../赛车标注/航拍俯视赛道赛车/frames/) 复制。

## 方法（AI 初稿，没有使用分割模型）

1. 用全部 36 个抽帧之间的 SIFT 单应变换链，把画面拼成第 250 帧坐标下的拼图。
2. 在拼图上手工放置多边形顶点，多边形写在 `ai_draft_polygons.yaml`。
3. 用单应变换把多边形映射到各帧，再按画面边界裁剪。
4. 每帧先铺一层底色，再按顺序画出：缓冲区 / 草地 → 赛道 → 路肩 → 护栏、轮胎墙。底色原为 `uncertain`，按用户决定改为 `runoff_grass`。
5. 直道下边界：在第 250 帧上逐列检测斜线网格下侧白线并拟合直线，约 (1350,788)→(1920,402)，再用单应变换映射到各帧。斜线网格最左一条斜线以左没有这条白线，边界沿该斜线回到长白线，再从长白线人为切到白线岛尖端（这一段未改）。
6. 掩码与赛车框相互独立：区域边界没有参考车框，也没有用区域删除或过滤任何车框。

## 各类别覆盖（占整帧像素 %）

| 帧 | track | runoff_grass | pit | parking_paddock | fixed_scene | uncertain |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 38.0 | 54.4 | 0 | 0 | 7.6 | 0 |
| 25 | 34.9 | 58.3 | 0 | 0 | 6.8 | 0 |
| 100 | 31.1 | 63.1 | 0 | 0 | 5.8 | 0 |
| 175 | 27.3 | 67.6 | 0 | 0 | 5.0 | 0 |
| 275 | 24.5 | 71.0 | 0 | 0 | 4.5 | 0 |
| 375 | 21.5 | 74.5 | 0 | 0 | 4.0 | 0 |

（按用户决定修改后的数值。修改前 `uncertain` 占 51.7–55.3%，见 `review/before_user_decisions_20261018/class_coverage_percent.csv`。）

**本片段未出现或无法确认的类别：**
- `pit`：没有画维修区。轮胎墙内侧的车道按用户决定属于缓冲区（`runoff_grass`）；
- `parking_paddock`：没有明确出现。

## 文件

| 文件 | 内容 |
|---|---|
| `labels/<帧号>.json` | 标注记录，是源数据 |
| `masks/<帧号>.png` | 掩码 |
| `previews/<帧号>.jpg` | 原图与掩码的叠加预览，标题栏写有 “NOT REVIEWED: not ground truth”，底部有图例 |
| `manifest.csv` | 逐帧清单 |
| `changes.csv` | 修改日志 |
| `ai_draft_polygons.yaml` | 各帧的初稿多边形 |
| `review/contact_sheet.jpg` | 6 帧预览拼图 |
| `review/legend.jpg` | 类别图例 |
| `review/class_coverage_percent.csv` | 各类别覆盖比例 |
| `review/difficult_boundaries.csv` | 疑难边界清单（已标出按用户决定修改和已解决的项） |
| `review/review_20261018_user_decisions/` | 按用户决定修改前后的对照图（每帧一张）和 `summary.json` |
| `review/before_user_decisions_20261018/` | 修改前的标注记录、多边形、清单和统计备份 |

## 请重点检查

见 `review/difficult_boundaries.csv`，主要有以下几项：
1. 原 `uncertain` 区域已按用户决定全部改为 `runoff_grass`。其中左侧护栏外的大片铺装区（锥桶、工作人员、服务拖拉机所在处）也一并改了；如认为它应属于其他类别，请在审核时指出。
2. 直道下边界已改到斜线网格下侧白线。请核对网格左端：最左一条斜线以左，边界沿长白线走，从长白线到白线岛尖端的那一段分界仍是人为划定的。红色赛车在车框第 270–282 帧越线的问题，按新边界已不存在（车框中心在赛道内 58–66 px）。
3. 红白路肩、青白路肩的位置可能偏差 5–15 px。

审核和修改用项目已有的工具：

```bash
python scripts/annotate_regions.py --video 航拍俯视赛道赛车 --frame 0 --annotator "姓名"
```

确认无误后由审核人批准：

```bash
python scripts/annotate_regions.py --video 航拍俯视赛道赛车 --approve --reviewer "姓名" --frames 0,25,100,175,275,375
```

## 2026-10-20 AI 复查记录（仍是待审核初稿）

**1. 检查范围：** 6 个掩码帧（0、25、100、175、275、375）逐帧查看。把类别边界画在原图上，放大核对了护栏、轮胎墙、两种路肩、发夹弯内侧和直道下边界。对应的赛车框共 51 个。

**2. 掩码改动：** 无。用户 2026-10-18 的两项决定都已落实，无需再改：原 `uncertain` 改为 `runoff_grass`；直道下边界取斜线网格最下面的白线。

**3. 需要你审核的问题：**
- 斜线网格左端到白线岛尖端的那段分界是人为划定的。
- 护栏外的大片铺装区是否也应算缓冲区。
- 路肩多边形可能偏差 5–15 px。
- 详见 `review/difficult_boundaries.csv`。

**4. 当前审核状态：** `draft_pending_review`（AI draft / 待用户审核），`reviewer` 为空。

**5. 新增或修改的文件：**
- 修改：`review/difficult_boundaries.csv`（加了复查结论一行）、本 README
- 新增：`review/before_ai_recheck_20261020/`：修改前的 `labels/`、`masks/`、`ai_draft_polygons.yaml`、`manifest.csv`、`changes.csv`、README、`difficult_boundaries.csv`、`class_coverage_percent.csv`，附 `SHA256SUMS.txt`

**7. 实际运行的检查（2026-10-20）**

- 三段 18 帧的 `masks/*.png` 都与标注记录重新栅格化的结果逐像素一致；状态全部为 `draft_pending_review`，`annotator`、`reviewer`、`reviewed_at` 全空；`manifest.csv` 与记录一致。
- 每个修改帧都与 `review/before_ai_recheck_20261020/labels/` 中的备份逐像素比较过，表中像素数就是比较结果；没有修改的帧与备份完全相同。
- 训练读取：`reviewed_frames()` 只返回原有 6 段已审核的 38 帧，这三段的 18 帧初稿全部被拒绝；`splits_proposal.yaml` 里没有这三段。
- 原视频 SHA-256 不变；其他视频的标注文件都没有变化；没有生成 PDF；没有 git 提交；没有训练模型，也没有运行正式评估。
