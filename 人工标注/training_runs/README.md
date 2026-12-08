# 赛车检测实验：模型权重（原位保留）

2026-10-18 整理时，整理要求是“不要移动模型权重”；整理完成后，用户再次确认权重保持在原位置，不再移动。因此这里**只保留**赛车检测训练产生的模型权重，共 50 个文件、约 2.7 GB：26 个 `*.pth`、24 个 `*.onnx`。

实验的报告、日志、数据清单、指标和预览已移到 [`../赛车标注/training_runs/`](../赛车标注/training_runs/)。两处的相对路径一一对应，例如：

| 内容 | 位置 |
|---|---|
| 报告与指标 | `../赛车标注/training_runs/20261017_yolox_finetune/yolox_s/fold1/train_log.csv` |
| 权重 | `20261017_yolox_finetune/yolox_s/fold1/model.onnx`（本目录） |

原报告里引用的权重路径仍然有效，例如 `人工标注/training_runs/<实验>/…/model.onnx`。最终选用的模型另存在 `models/finetuned_racing/`，没有改动。
