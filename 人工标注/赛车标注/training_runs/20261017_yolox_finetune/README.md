# YOLOX 赛车检测微调实验（2026-10-17）

## 结论

- **训练了什么：** 用两段已审核的新视频（单车跑圈、超车）对 YOLOX-S 和 YOLOX-L 做了迁移学习。起点是 YOLOX 官方 COCO 权重，冻结骨干网络，每次训练 500 步。按视频做了两折交叉验证，然后用两段视频的全部标注各训练了一个最终实验模型。
- **两折结果截然不同，没有观察到可靠的、一致的提升：**
  - **单车跑圈视频**（用超车视频训练的折）：原始 YOLOX 几乎认不出这辆方程式赛车（car 类召回 0.04–0.05）；微调后召回升到 0.50–0.54，F1 从 0.02–0.03 升到 0.29–0.31。精度仍低（0.20–0.22），漏检多数是框画到了车上、但与人工框重合不到 IoU 0.5。
  - **超车视频**（用单车跑圈视频训练的折）：微调后**变差**。YOLOX-S 的召回从 0.883 降到 0.626，YOLOX-L 从 0.975 降到 0.515，AP 也明显下降。只见过一辆方程式赛车的模型，认不好 GT 跑车。
- **超车视频上的原始成绩偏高：** 超车视频 163 个人工框中有 160 个最初来自 YOLOX-L 候选框（经用户审核），单车跑圈也有 33 个框参考了 YOLOX，所以原始 YOLOX（尤其是 L）在超车视频上的成绩带有偏向。
- **数据太少，只能说明问题：** 只有两段视频，每折只用一段视频（82–104 帧）训练，两段的车型（方程式赛车和 GT 跑车）、镜头和画面都不同。这里的结果只能说明"用一段视频训练，换到另一段视频不一定有效"，不能说明模型对任意航拍视频有效。最终模型没有任何独立测试结果。
- **不是事故检测器：** 本实验只涉及车辆检测，没有涉及事故判断和多车 ID 跟踪。

## 1. 数据与划分

| | 单车跑圈 `single_lap` | 超车 `overtaking` |
|---|---|---|
| 视频 | `素材/航拍单车跑圈素材.mov`，2940×1912，约 57.7 fps（有重复帧） | `素材/航拍超车素材.mov`，2940×1912，约 57.6 fps |
| 标注表 | `new_video_annotations_20261016/single_lap/boxes_ai_draft.csv`，SHA-256 前缀 4d7b7d0d38f1 | `.../overtaking/boxes_ai_draft.csv`，SHA-256 前缀 f7df63b00587 |
| 审核 | 104 行，均为 `用户已审核确认`，`checked_by = Yuxuan Wei` | 163 行，均为 `checked`，`checked_by = Yuxuan Wei` |
| 抽样帧 / 有框帧 / 框 | 111 / 104 / 104（每帧 1 辆） | 82 / 82 / 163（81 帧 2 辆，第 2275 帧 1 辆） |
| 不使用的帧 | 6005、6062（赛车被遮挡）；6120、6178、6236、6293、6351（车不在画面内或无法确认） | 无 |
| 框尺寸 | 宽中位数 150 px，高中位数 193 px（38–710 px） | 宽中位数 280 px，高中位数 240 px |

- **核对结果：** 框坐标与抽帧分辨率 2940×1912 一致，没有越界框；只有 car 一个类别。
- **没有框的帧：** 不当作"无车帧"，既不用于训练，也不用于评估（见 `data_manifest.json`）。
- **F1 Start（`f1_start_crash`）：** 标注没有审核，没有用于训练、验证或测试。`scripts/make_finetune_manifest.py` 会拒绝使用它。
- **划分按视频，不按帧：**

| 划分 | 训练视频 | 验证视频 | 训练帧 / 框 | 验证帧 / 框 |
|---|---|---|---|---|
| 第 1 折 | single_lap | overtaking | 104 / 104 | 82 / 163 |
| 第 2 折 | overtaking | single_lap | 82 / 163 | 104 / 104 |
| 最终 | single_lap + overtaking | 无 | 186 / 267 | 无（不能再用这两段视频做测试） |

- **帧号对应：** 视频是屏幕录制，从视频按帧号解码得到的帧与标注用的 JPG 对不上（例如单车跑圈第 173 帧，灰度平均差 14），与解码器如何定位有关。因此训练和评估都直接使用标注时所用的 JPG（`detect_frames.py --from-jpg`），`run.json` 中写明了图像来源。
- **许可证：** 这两段视频的许可证没有记录（`data/SOURCES.md` 中标为 TODO；单车跑圈带有 B 站水印）。训练出的模型只供本地实验。

## 2. 模型与训练

- **训练前的状态：** 原有的 `models/yolox_{s,l}/*.onnx` 只能推理。经用户同意后下载了：
  - 官方可训练权重 `yolox_s.pth` / `yolox_l.pth`（release 0.1.1rc0，Apache-2.0）；
  - YOLOX 0.3.0 源码（`third_party/`，未改动）；
  - 独立训练环境 `.venv-train/`（torch 2.14.1）。

  项目原有的 `.venv` 和 `pyproject.toml` 没有改动。来源和哈希见 `data/SOURCES.md`。
- **算力：** Apple M5，24 GB 内存，用 PyTorch MPS 训练。YOLOX 代码中有 3 处使用 CUDA 风格的类型转换，MPS 不接受；`scripts/finetune_yolox.py` 在运行时用等价的计算覆盖了这 3 处，没有修改 YOLOX 文件。
- **固定配方：** 没有用验证视频调参，也没有按验证结果提前停止。
  - 保留 80 类检测头，所有框都按 COCO "car"（id 2）训练；导出的 ONNX 输出仍是 (1, 8400, 85)，项目原有检测接口不用改。
  - 冻结 CSPDarknet 骨干网络，只训练颈部和检测头。
  - SGD（nesterov），lr 0.002，batch 8，500 步，30 步预热后余弦衰减，seed 0。
  - 训练视图：25% 为整帧，75% 为 640–1600 px 的方形裁剪，缩放到 640；水平翻转，轻度亮度/对比度扰动。letterbox 与推理时相同。被裁掉一半以上的车会被涂灰，避免把它当作背景学习。

| 模型 | 划分 | 训练视频 | 帧 / 框 | 用时（分钟） | 损失 首步 → 末 5 次均值 |
|---|---|---|---|---|---|
| YOLOX-S | fold1 | single_lap | 104 / 104 | 6.8 | 15.16 → 4.39 |
| YOLOX-S | fold2 | overtaking | 82 / 163 | 7.4 | 6.49 → 1.10 |
| YOLOX-S | final | 两段 | 186 / 267 | 8.1 | 8.56 → 2.69 |
| YOLOX-L | fold1 | single_lap | 104 / 104 | 17.3 | 19.22 → 4.70 |
| YOLOX-L | fold2 | overtaking | 82 / 163 | 20.0 | 4.84 → 1.04 |
| YOLOX-L | final | 两段 | 186 / 267 | 18.0 | 6.82 → 3.45 |

所有训练的损失都下降了（曲线见 `training_loss.png`），但第 1 折的损失同样下降，在验证视频上却变差了。**损失下降不能说明检测效果提高。**

## 3. 评估口径

- **与此前的检测评估相同：**
  - 同一组验证帧（JPG）、同一张人工标注表；
  - 推理设置相同：切块 640 px、重叠 25%、外加整帧、按类别做 NMS；
  - 只取 car 类，主阈值 0.3；
  - IoU ≥ 0.5，一对一匹配（这里车都大于 32 px，小车中心规则不起作用）；
  - AP 为 PASCAL VOC 全点插值，不是 COCO mAP。
- **每段视频单独统计，不合并。**
- **原始基线：** 官方 YOLOX-S/L ONNX 在同样的帧上重新跑过，结果保存在 `baseline/`。
- **口径调整及原因：**
  - (1) 增加 `--from-jpg`：帧号对应问题，见第 1 节。
  - (2) 补充一个后处理变体：把大部分面积落在更高分框内的部分框去掉（`--suppress-contained 0.8`）。这些部分框是大车跨切块时产生的重复框。原有口径的结果完整保留；变体只作补充，对基线和微调模型同样应用（`supplement_contained_suppression.csv`）。

## 4. 两折验证结果（主设置：car 类，阈值 0.3，IoU 0.5）

### 超车视频（第 1 折：用 single_lap 训练）

| 模型 | 版本 | 精度 | 召回 | F1 | AP | 命中 | 漏检 | 误检 | 命中框 IoU 均值 |
|---|---|---|---|---|---|---|---|---|---|
| YOLOX-S | 原始 | 0.588 | 0.883 | 0.706 | 0.740 | 144 | 19 | 101 | 0.83 |
| YOLOX-S | 微调 | 0.570 | 0.626 | 0.596 | 0.637 | 102 | 61 | 77 | 0.68 |
| YOLOX-L | 原始 | 0.624 | 0.975 | 0.761 | 0.920 | 159 | 4 | 96 | 0.94 |
| YOLOX-L | 微调 | 0.564 | 0.515 | 0.538 | 0.489 | 84 | 79 | 65 | 0.68 |

### 单车跑圈视频（第 2 折：用 overtaking 训练）

| 模型 | 版本 | 精度 | 召回 | F1 | AP | 命中 | 漏检 | 误检 | 命中框 IoU 均值 |
|---|---|---|---|---|---|---|---|---|---|
| YOLOX-S | 原始 | 0.022 | 0.048 | 0.030 | 0.003 | 5 | 99 | 225 | 0.77 |
| YOLOX-S | 微调 | 0.195 | 0.538 | 0.286 | 0.282 | 56 | 48 | 231 | 0.72 |
| YOLOX-L | 原始 | 0.014 | 0.038 | 0.020 | 0.007 | 4 | 100 | 289 | 1.00 |
| YOLOX-L | 微调 | 0.219 | 0.500 | 0.305 | 0.187 | 52 | 52 | 185 | 0.70 |

**其他设置**（完整数值见 `comparison.csv` / `comparison.md`）：

- **IoU ≥ 0.3：** 单车跑圈上微调后召回为 0.760（S）和 0.798（L），说明多数"漏检"其实是框画到了车上，只是与人工框的重合不够。
- **阈值 0.1 / 0.5：** 结论不变。
- **补充变体（去掉部分框）：** 各版本的精度都提高（例如超车视频上原始 YOLOX-L 0.624 → 0.837，单车跑圈上微调 S 0.195 → 0.251），召回基本不变，两折的方向不变。

**单车跑圈上原始 YOLOX-L 的命中框 IoU 均值为 1.00：** 仅有的 4 个命中框，正是那些参考 YOLOX-L 候选画出的人工框。这也是标注来源偏向的证据。

## 5. 主要漏检与误检

| 情况 | 漏检 | 误检 |
|---|---|---|
| 超车，原始 | S：18 个低于阈值；L：4 个低于阈值 | 主要是重复框（S 94 个，L 86 个），即大车在切块边界上的部分框 |
| 超车，微调（第 1 折） | S：41 个低于阈值、19 个没检出；L：25 个低于阈值、48 个没检出，GT 跑车认不好 | 重复框 45–65 个，松框 12–20 个 |
| 单车跑圈，原始 | 方程式赛车大多没检出（52–67 个），或被认成别的类别（23–24 个） | 223–288 个背景框：停车场里的普通路车和 B 站水印界面 |
| 单车跑圈，微调（第 2 折） | 多数是松框（S 39 个，L 47 个）：框画到了车上，但与人工框的 IoU 不到 0.5；没检出的只有 5–8 个 | 背景框 79–118 个（集中在 0、58、115 帧，即停车场画面）；松框 51–62 个；重复框 44–62 个 |

- **漏检最多的帧：** 超车第 1 折为 29、58、86、115、144（早期帧）；单车跑圈为 0、58、115、173、231。
- **图片位置：**
  - 逐帧预览（白框 = 命中的人工框，品红 = 漏检，绿框 = 命中的预测，红框 = 误检，均标注原因）：`baseline/<视频>/<模型>/review_car/frames/` 和 `<模型>/<折>/val_<视频>/review_car/frames/`；
  - 漏检和误检的局部拼图：同一目录下的 `miss_crops.jpg`、`false_crops.jpg`。

## 6. 最终实验模型

- **位置：** `models/finetuned_racing/20261017/`，包括 `yolox_s_racecar_final.onnx/.pth`、`yolox_l_racecar_final.onnx/.pth` 和 `MODEL_CARD.md`（来源、哈希、训练配置、推理方式）。原始权重没有被覆盖。
- **训练数据：** 两段视频的全部已审核标注（186 帧，267 个框）。**这两段视频因此不能再作为它的独立测试集。**
- **训练集内检查（不是测试）：** YOLOX-S 最终模型在训练帧上的成绩：
  - 超车：召回 1.000，精度 0.495；去掉部分框后精度 0.948。
  - 单车跑圈：召回 0.740，精度 0.389；去掉部分框后精度 0.507。

  这只说明模型能拟合训练数据，以及重复框对精度的影响。YOLOX-L 最终模型只验证了能加载和推理，没有做训练集内评分。
- **推理命令（复现）：**

```
python scripts/detect_frames.py --truth 人工标注/new_video_annotations_20261016/overtaking/boxes_ai_draft.csv --frames-dir 人工标注/new_video_annotations_20261016/overtaking/frames --from-jpg --weights models/finetuned_racing/20261017/yolox_s_racecar_final.onnx --out-dir 人工标注/training_runs/20261017_yolox_finetune/inference_demo
```

## 7. 尚未验证

- **独立视频：** 任何独立的第三段视频都没有验证过，最终模型也没有独立测试结果。
- **F1 Start：** 标注尚未审核，本实验完全没有使用它，也没有在它上面评估。
- **其他视频：** shot01、Solberg 等视频没有在微调模型上评估。shot01 的车很小、是俯视角，与这两段视频差别很大。
- **其他训练方式：** 没有试解冻骨干网络、其他学习率或训练步数，也没有试多次随机种子，结果的波动范围不知道。
- **推理设置：** 切块和合并设置原本是为 shot01 的小车设计的。这两段视频的车很大，切块会产生重复框；改进合并方式或只用整帧推理，都还没有作为正式口径验证。

## 8. 文件与复现

```
data_manifest.json              数据清单：表哈希、帧、框、排除帧、划分（scripts/make_finetune_manifest.py）
baseline/<视频>/<模型>/         原始 YOLOX 的检测结果、评分和审查图
<模型>/<折>/                    train_config.json（含哈希）、train_log.csv、model_final.pth、model.onnx（各折）
<模型>/<折>/val_<视频>/         验证视频上的检测结果、评分（metrics.csv、eval_*.json）和审查图
yolox_s/final/insample_<视频>/  最终 S 模型的训练集内检查
training_summary.csv、training_loss.png
comparison.csv、comparison.md   原始与微调的逐视频对比
supplement_contained_suppression.csv  补充后处理变体
```

复现步骤（训练在 `.venv-train`，评估在项目 `.venv`）：

```
python scripts/make_finetune_manifest.py --out 人工标注/training_runs/20261017_yolox_finetune/data_manifest.json --video single_lap=人工标注/new_video_annotations_20261016/single_lap --video overtaking=人工标注/new_video_annotations_20261016/overtaking
.venv-train/bin/python scripts/finetune_yolox.py --manifest 人工标注/training_runs/20261017_yolox_finetune/data_manifest.json --fold fold1 --model yolox_s --weights models/yolox_s/yolox_s.pth --out-dir <新目录> --onnx-out <新目录>/model.onnx --iters 500 --device mps
python scripts/detect_frames.py --truth 人工标注/new_video_annotations_20261016/overtaking/boxes_ai_draft.csv --frames-dir 人工标注/new_video_annotations_20261016/overtaking/frames --from-jpg --weights <新目录>/model.onnx --out-dir <新目录>/val_overtaking
python scripts/eval_detector_matrix.py --truth 人工标注/new_video_annotations_20261016/overtaking/boxes_ai_draft.csv --run-dir <新目录>/val_overtaking --frames-dir 人工标注/new_video_annotations_20261016/overtaking/frames
python scripts/compare_finetune.py 人工标注/training_runs/20261017_yolox_finetune
```

## 9. 原件保持不变（已核对）

- 两张已审核标注表的 SHA-256 与清单一致；`new_video_annotations_20261016/`（含 F1 Start）下没有文件在本次实验中改动。
- 原始 `models/yolox_{s,l}/*.onnx` 的哈希不变；新下载的 `.pth` 是新增文件。
- `third_party/YOLOX-0.3.0` 与下载的源码包逐文件一致。
- 项目 `.venv`、`pyproject.toml`、`uv.lock` 没有改动。
- 此前的评估结果目录没有改动。
- 没有生成 PDF，没有提交 commit。
