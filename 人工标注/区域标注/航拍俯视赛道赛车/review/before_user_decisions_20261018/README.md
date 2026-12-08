# 航拍俯视赛道赛车：赛道 / 场地区域掩码（AI 初稿，待用户审核）

> **状态：AI draft / 待用户审核。**
> - 6 帧记录的 `status` 都是区域标注库的 `draft_pending_review`（自动初稿，待人工审核），即 AI draft / 待用户审核；每条记录另写了 `annotation_status: "AI draft / 待用户审核"`。
> - `annotator` 和 `reviewer` 都为空。
> - 这些掩码不是真值，没有写入 `splits_proposal.yaml`，也没有加入任何训练、验证或测试划分。训练和评估脚本只读取已审核（reviewed）的帧，所以不会用到它们。
> - 只有用户审核后，用 `--approve` 批准，才算完成的人工标注。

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
4. 每帧先铺一层 `uncertain`，再按顺序画出：缓冲区 / 草地 → 赛道 → 路肩 → 护栏、轮胎墙。
5. 掩码与赛车框相互独立：区域边界没有参考车框，也没有用区域删除或过滤任何车框。

## 各类别覆盖（占整帧像素 %）

| 帧 | track | runoff_grass | pit | parking_paddock | fixed_scene | uncertain |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 35.1 | 5.7 | 0 | 0 | 7.6 | 51.7 |
| 25 | 31.9 | 7.7 | 0 | 0 | 6.8 | 53.5 |
| 100 | 28.1 | 11.3 | 0 | 0 | 5.8 | 54.7 |
| 175 | 24.5 | 15.1 | 0 | 0 | 5.0 | 55.3 |
| 275 | 22.0 | 19.2 | 0 | 0 | 4.5 | 54.3 |
| 375 | 19.2 | 23.7 | 0 | 0 | 4.0 | 53.0 |

**本片段未出现或无法确认的类别：**
- `pit`：轮胎墙内侧的车道可能是维修通道出口，但无法确认，所以标为 `uncertain`，没有画成维修区；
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
| `review/difficult_boundaries.csv` | 疑难边界清单 |

## 请重点检查

见 `review/difficult_boundaries.csv`，主要有以下几项：
1. 左侧护栏外的大片铺装区，以及护栏与轮胎墙之间的车道、带斜线的车道和白线岛：目前都标为 `uncertain`，请判断它们的实际用途（缓冲区、维修通道还是围场）。
2. 直道下边界取在长白线上；从白线岛尖端到这条白线的分界是人为划定的。另外，红色赛车在车框第 270–282 帧越过了这条白线。
3. 红白路肩、青白路肩的位置可能偏差 5–15 px。

审核和修改用项目已有的工具：

```bash
python scripts/annotate_regions.py --video 航拍俯视赛道赛车 --frame 0 --annotator "姓名"
```

确认无误后由审核人批准：

```bash
python scripts/annotate_regions.py --video 航拍俯视赛道赛车 --approve --reviewer "姓名" --frames 0,25,100,175,275,375
```
