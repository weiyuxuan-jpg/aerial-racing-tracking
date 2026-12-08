# 标注复核状态更新记录（2026-10-16）

**依据：** 用户（Yuxuan Wei）逐行人工检查了两张赛车标注表，确认标注框没有问题；评估报告中列出的疑似标注问题也逐项检查过，确认无需修改。本次只更新复核元数据和说明，**没有改动任何框坐标、类别、帧号或框数**，也没有重跑模型评估。

## 改了什么

**`人工标注/<视频>/car_boxes_draft.csv`（shot01 464 行，solberg_crash 21 行）：**

- `checked_by` 填为 `Yuxuan Wei`。
- `review_status` 改为 `已由用户人工复核（2026-10-16）`。
- `notes` 去掉了"仍需人工复核 / 待人工最终核对 / 必须人工复核"等过时的说法，保留框的来源说明，例如"框由运动候选提出""插值得到的框"，并在末尾加上"已由用户人工复核（Yuxuan Wei，2026-10-16）"。
- 其余列逐字节不变：video、frame、car_id、x、y、w、h、visibility、occluded_by、identity_certain、livery、annotator、annotation_source。文件原有的编码（shot01 带 BOM、CRLF 换行）也保留了。

**`人工标注/<视频>/frame_review.csv`：**

- `status` 改为 `*_user_reviewed`：
  - `boxes_corrected_user_reviewed`
  - `boxes_present_user_reviewed`
  - `no_box_occluded_or_uncertain_user_reviewed`
  - `no_box_user_reviewed_not_scored`
- `review_note` 按同样方式改写。
- 新增两列：`checked_by`、`review_date`。
- 其余列不变。

**`人工标注/detector_eval_20261016/review_notes/possible_reference_issues.csv`：** 7 项的 `status` 都改为 `用户复核，无需修改（Yuxuan Wei，2026-10-16）`。

**说明文件：**

- `人工标注/README.md`
- `人工标注/最初两个示例/shot01/README.md`：开头加了状态说明；修正日志中"待人工复核"一类的句子改为复核记录。
- `人工标注/最初两个示例/solberg_crash/README.md`
- `人工标注/detector_eval_20261016/README.md`：只改了标注状态和疑似问题的说法，指标没有改动。
- `docs/detection_and_multi_tracking.md`：第 11 节。

## 核对

改写前后自动比对过：行数、列顺序、帧号集合，以及上面列出的"不变列"全部一致。复核前的原文件在 `originals/`。

| 文件 | 复核前 SHA-256（备份在 originals/） | 复核后 SHA-256 |
|---|---|---|
| `人工标注/最初两个示例/shot01/car_boxes_draft.csv` | `a225adf526459f8e…` | `2ce14d6acd10b103…` |
| `人工标注/最初两个示例/shot01/frame_review.csv` | `e8465ee69632ea9a…` | `8094758a112e5606…` |
| `人工标注/最初两个示例/solberg_crash/car_boxes_draft.csv` | `56ecb4c98838665d…` | `e5137a4b49feda54…` |
| `人工标注/最初两个示例/solberg_crash/frame_review.csv` | `8b840ffa2a1ffa7d…` | `79dfe40b59858c87…` |
| `人工标注/detector_eval_20261016/review_notes/possible_reference_issues.csv` | `f05e382986c9e2ef…` | `368bfce934f3ce1c…` |

## 适用范围

这些标注可以用于这两段视频各自的本地检测评估。样本少（shot01 47 帧、solberg_crash 21 帧），视频范围窄，不能据此声称结果适用于任意航拍视频。文件名中的 "draft" 是历史名称，没有改名，以免已有命令和报告失效。
