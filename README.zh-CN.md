# Aerial Racing Tracking (EECE 5639, Fall 2026)

English overview: [README.md](README.md). 本文件是中文的详细使用说明。

移动空中视角下的赛车运动轨迹跟踪与停车候选检测。研究范围（2026-10-19 起）为航拍赛车运动：全尺寸赛车，以及单独一层的卡丁车，结果按层分开报告（镜头登记表 `configs/splits.yaml`）。方法与评估方案见开题报告
`课程文档/开题报告/Project_Proposal_Aerial_Racing_Tracking.pdf`（范围修改文字见 `docs/scope_change_karting_20261019.md`）；教材 Szeliski (2022) 在 `课程文档/参考教材/`，只放在本地，不进 git。

## 环境（已配置好）

- Python 3.12（由 [uv](https://docs.astral.sh/uv/) 管理），项目虚拟环境在 `.venv/`
- 主要依赖：OpenCV 5（contrib 版，带 CSRT）、NumPy、SciPy、pandas、matplotlib、PyYAML、imageio-ffmpeg
- 开发工具：pytest、ruff、ipykernel；依赖锁定在 `uv.lock`

新成员 / 换电脑时：

```bash
pip install uv          # 或参考 uv 官网安装
uv sync                 # 自动下载 Python 3.12，创建 .venv，安装全部依赖
uv run python scripts/check_env.py
```

可选扩展（YOLO 检测器，会装 PyTorch，体积大）：`uv sync --extra detector`

## 在 VS Code 中使用

用 VS Code 打开**本文件夹**（不是上级目录），右下角状态栏应显示 `.venv (3.12)`；若没有，
`Cmd+Shift+P` → `Python: Select Interpreter` → 选 `.venv/bin/python`。

| 想做的事 | 操作 |
|---|---|
| 运行 / 调试当前脚本 | `F5` → `Python: Current File` |
| 追溯结果是怎么来的（任务 F-1） | 每个出结果的脚本跑完后，在它写过文件的每个目录里写 `run_info.json`：每个文件的 SHA-256 和写它的那次运行；运行记录包括脚本、命令行、参数、开始和结束时间、状态、git commit、未提交改动时 `src/` `scripts/` `configs/` 的内容摘要、完整配置快照、库版本，以及读过的输入文件（视频、真值、缓存前端、标注表、模型权重）的 SHA-256。只重跑一部分时，没被重写的文件仍指向原来那次运行。实现在 `src/aerialrace/runinfo.py` |
| 检查环境 | `F5` → `Check environment`，或 `Cmd+Shift+P` → `Tasks: Run Task` → `Check environment` |
| 可行性检查（10/30） | `F5` → `Feasibility check (pilot clip)`；结果在 `outputs/feasibility/<shot_id>/` |
| RQ1 漂移对比 C0–C3 | `F5` → `RQ1: compare C1/C2/C3 drift (pilot clip)`；结果在 `outputs/rq1/<shot_id>/` |
| 生成合成序列（含赛车真值） | `F5` → `Make synthetic sequences (+ car ground truth)`；输出到 `data/synthetic/<scenario>/`（格式见 `data/README.md`） |
| RQ1 合成数据（精确真值） | `F5` → `RQ1 synthetic: drift vs ground truth`；场景在 `configs/default.yaml` 的 `synthetic.scenarios`，结果在 `outputs/synthetic/` |
| 阶段 C 跟踪 + 卡尔曼（RQ2） | 先生成 `follow_car`、`follow_car_dev` 和另外 4 个测试种子（`python scripts/make_synthetic.py --scenario follow_car --seeds 1 2 3 4`，生成 `follow_car_s1`–`_s4`，只换相机抖动和噪声），再 `F5` → `Stage C: tracking + Kalman on synthetic (RQ2)`；结果在 `outputs/stage_c/`（`--reuse` 只重算滤波与指标），5 个测试镜头的均值和范围在 `test_summary.csv`（任务 C-5，结果见 `docs/c5_stage_c_seeds.md`） |
| 阶段 D 停车候选（RQ3） | 跑完阶段 C 后 `F5` → `Stage D: stop candidates vs ground truth (RQ3)`；结果在 `outputs/stage_d/` |
| 停车候选包和人工复核（任务 D-2、D-3） | `run_real_shot.py` 和 `stage_d_stops.py` 跑完后，每个候选在 `…/candidates/<id>/` 有 `candidate.json`、`thumb.jpg` 和前后各 3 s 的 `clip.mp4`，另有 `candidates.csv`（`--no-clips` 不出片段）。复核：`python scripts/review_candidates.py <候选包目录> --reviewer "Yuxuan Wei"`，按 1 真停车 / 2 误报 / 3 无法判断，写入 `review_labels.csv`；`--summary <目录…>` 给出复核后的精度 |
| 维修区 / 发车格排除（任务 D-1） | 在竞赛区域 YAML 里写 `stop_exclusion`（参考帧坐标的多边形），再在 `real_shots.<镜头>.stop_zones` 指向它：区里不出停车候选，真值停车也不计入。hua2 的草稿在 `configs/race_areas/candidates/hua2_candidate.yaml`，待确认 |
| 单位（任务 B-4）和按镜头的跟踪设置（任务 C-6） | 没有米制标定，报告只用 px_ref/s 和车身/s；`real.uncalibrated_kmh: true` 才加上标了 "uncalibrated" 的 km/h。`real_shots.<镜头>.monitor` / `.reacquire` 可以覆盖全局的监视器和重新捕获设置（键名写错就报错） |
| 接地点代理比较（任务 B-2，合成部分） | `configs/experiments/b2_<代理>.yaml` 跑三次 Stage C，再 `python scripts/compare_ground_points.py`；结果在 `outputs/ground_point/synthetic/`，结论见 `docs/b2_ground_point_synthetic.md` |
| 真实数据评估（任务 A-3、C-4、D-5、E-1、E-2、E-3、F-2） | 先 `compare_registration.py` 和 `run_real_shot.py`，再 `rq1_real.py`（地标真值的 RQ1）、`rq2_real.py`（轮胎点真值的 RQ2 和接地点代理）、`rq3_real.py`（真实停车）、`rq4_real.py`（质量信号的 AUC）、`failure_analysis.py`（失败分类）；只用审核通过的关键帧，`--include-unreviewed` 只是试运行（输出到 `*_draft/`）。R 和 q：`annotation_jitter.py`（重复标注，C-2）、`tune_real_kalman.py`（C-3）。`python scripts/make_tables.py --list` 看每张表的状态，`--run <表名>` 按依赖顺序重跑；索引见 `docs/results_index.md` |
| 给新镜头选目标车（任务 C-1） | `python scripts/draft_target_cars.py`：每段首帧上的车按能看到它在开的时长排序，预览在 `outputs/target_candidates/<镜头>/preview.jpg`，第 1 名的草稿条目在 `configs/generated/targets_draft.yaml`；选定后 `--shot <镜头> --choose N --write` 写进 `configs/default.yaml` |
| 更难的合成镜头（RQ4） | `F5` → `Make harder synthetic shots (bridge, rival car, rough camera)`：`follow_car_occluded`（桥下 1.5 s + 树荫 2 s）、`follow_car_rival`（同涂装的第二辆车在 3 m 外并排超车）、`follow_car_rough`（噪声、模糊、抖动、变焦）；格式见 `data/README.md` |
| RQ4 难度扫描 | `F5` → `RQ4: difficulty sweep (synthetic, ~40 min, reuses cached shots)`：每次只改一个因素（`configs/default.yaml` 的 `rq4.factors`），跑完整的阶段 C + D；结果在 `outputs/rq4/`（先看 `report.md`、`breakpoints.csv` 和四张图）。只重算分析：`RQ4: re-analyse only`；快速试跑：`RQ4: quick test`（结果在 `outputs/rq4_quick/`） |
| 更难的合成停车实验（RQ3 主结论，任务 D-4） | `python scripts/rq3_synthetic.py`：随机生成跟拍镜头（`aerialrace/synthetic/stop_events.py`），每段 1–2 次真停车（静止 1–5 s）加 1–2 个容易误报的事件（太短的停车、慢弯重刹、接近阈值的龟速），分四类：普通跟拍、停车时遮挡、停车时镜头剧烈变焦旋转、车在画面边缘；测试 / 开发种子分开（配置 `rq3`），卡尔曼参数和停车规则只在开发种子上调；结果在 `outputs/rq3/`（先看 `report.md`），说明见 `docs/rq3_synthetic_findings.md`。`--limit-seeds 1 --max-frames 480` 快速试跑（`outputs/rq3_quick/`），`--reuse` / `--analyse-only` 复用缓存 |
| 真实停车：候选与确认（任务 0-3） | `python scripts/stop_candidates.py [--shots ...]`：用各镜头的车框表（`人工标注/赛车标注/`），没有车框表的用多视角 YOLOX-S 每 0.5 s 检测一次；相邻采样帧之间用 ORB 做相机补偿，同一辆车（外观相关 ≥ 0.6）在地面同一位置停留 ≥ 1 s 即列为候选，并标出起止证据（开过来 / 一开始就停着 / 开走 / 离开画面）和区域类别。结果在 `data/annotations/<镜头>/stop_candidates.csv`，证据图在 `stop_candidates/` 下（不进 git）。然后 `python scripts/confirm_stops.py --shot <镜头> --annotator <姓名>` 逐个按 y / n 确认，确认结果写入 `stops.csv`；`--summary` 按层和开发 / 测试角色汇总，并逐层对照可行性检查第 (c) 条的 10 个门槛，不跨层相加，并单独列出起点在镜头开始之前、不参加起点时间评估的停车。已有审核决定的镜头，`stop_candidates.py` 不会再改它的候选表和证据图。2026-10-19 的审核结果见 `docs/real_stops_20261019.md` |
| 开发集 / 测试集（任务 0-7） | 镜头的层、场地组和角色在 `configs/splits.yaml`，用 `aerialrace.shots` 读取：`load_shots().select("dev")` 返回开发镜头，`find(video)` 按镜头名或视频文件查找。真实画面脚本都经过 `use_shot` 这道闸门：调参类（`eval_reinit.py`）遇到测试镜头直接拒绝；评估类（`run_real_shot.py`、`compare_registration.py`）跑测试镜头必须加 `--test-shot`，每次都记进 `data/test_runs.csv`（时间、配置摘要、代码版本、命令）；`feasibility_check.py` 是筛查，不拦但会记录。`compare_registration.py --split dev`（或 `--shot NAME`、`--stratum`）可以逐段跑 RQ1 代理误差，结果里记下镜头角色。hua2 在划分之后才被认出也是 IMS，所以带 `same_venue_as_dev` 标记：它仍是测试镜头，但报告时算同场地留出镜头（结果文件的 `split.same_venue_as_dev`） |
| C2 配准质量阈值的开发集校准（任务 A-4） | `python scripts/calibrate_direct_quality.py --screen`：在开发镜头（RQ4 各级别、RQ3 名义和加压的开发种子）上逐帧记录帧→关键帧拟合的信号和真实误差，网格评分后在缓存的开发前端上端到端筛选（配置 `direct_calibration`）；结果在 `outputs/direct_calibration/`（先看 `report.md`），说明和测试集验证见 `docs/a4_direct_calibration.md`。`scripts/revalidate_front_ends.py` 用另一组阈值重算缓存前端的 C2 有效性（实现前的模拟）。结果已用于默认配置：`registration.direct` 决定用不用这次拟合，`registration.direct_valid` 决定这帧算不算无效（A-1 的切断依据）；`configs/experiments/a4_baseline.yaml` 复现以前的结果，其他验证配置也在 `configs/experiments/` |
| 真实画面：整条流程（阶段 A–D） | `F5` → `Real footage: whole pipeline on shot01 (Stage A-D, review video)`：对试验片段中的一辆车跑配准 C0–C3、全分辨率 CSRT + 卡尔曼/RTS、停车候选（约 1 分钟）。目标框在 `configs/default.yaml` 的 `real_shots`，可用 `F5` → `Real footage: draw an init / re-init box` 画框写入。结果在 `outputs/real/<shot>/`（先看 `report.md`、`speed_curves.png`、`review.mp4`）；`naive/` 是不加保护的对照。复核模式 `--on-event stop` 在第一个可疑跟踪事件处停下，结果在 `outputs/real/<shot>_stop/` |
| 真实画面：局部参考（变焦、平移镜头） | 镜头一直变焦或绕飞时，映射到第 0 帧的链会退化。此时在 `real_shots.<shot>` 里设 `reference: local`（`solberg_crash` 已设）：车速取自相邻两帧（逐帧配准），单位为车身尺寸/秒（框的 sqrt(w h)），km/h 用每个镜头的 `car_size_m` 换算；停车规则在这个速度上跑。每个镜头都会额外输出 `outputs/real/<shot>/local/`（先看 `report.md`、`speed_frame0_vs_local.png`）。`registration:` 可按镜头覆盖配准参数（如自适应关键帧 `keyframe_max_zoom`） |
| 录屏 → 分析副本 | `python scripts/make_analysis_copy.py 输入.mp4 data/raw/名称.mp4 --crop-y Y0 Y1 --source-fps 25`（去掉暂停与重复帧、按源帧率重定时，附逐帧对照表） |
| 新视频：生成配置草案 | `python scripts/prepare_video.py 视频.mp4 --shot 名称`，或 `F5` → `New video: prepare a config draft ...`。检查视频元数据、可能的切镜和重复帧，用现有配准参数在采样窗口上试配准，找**运动目标候选**（帧差，不是赛车检测器：项目里没有检测模型）和台标等固定叠加物候选；有本地 ONNX 权重时加 `--detector-weights 模型.onnx`，预览和报告把模型检测（DET，带置信度）、运动候选（MOV）和以前人工画的框（REF）分开标注。生成 `configs/generated/<名称>.yaml`（`extends` 默认配置，每个候选一条 `real_shots` 条目 `<名称>_t1`…，比例尺留空 = 不输出 km/h）和 `outputs/prepare/<名称>/`（先看 `report.md`、`targets.jpg`）。框必须人工确认：`F5` → `New video: draw / correct a target box ...`，再 `New video: whole pipeline ...`。说明见 `docs/prepare_video.md` |
| 多车跟踪（每辆车一个 ID） | `python scripts/track_cars.py --config configs/generated/<名称>.yaml --shot <名称>`（读草案的 `multi_shots.<名称>`），或 `F5` → `Multi-car: ...`；两段本地片段在 `configs/generated/multi_local.yaml`。`--source detector` 需要本地 ONNX 权重（项目里没有，缺权重时直接报错退出，不会悄悄改用运动候选）；`--source motion` 只是**运动目标轨迹，不是赛车检测**。ByteTrack 式两轮关联 + 相机运动补偿，ID 存疑（相似涂装、交叉、遮挡后恢复、切镜）单独标出；结果在 `outputs/multi/<名称>/`（先看 `report.md`、`tracks.mp4`），没有人工真值所以**未定量验证**。`--export ID` 把一条轨迹转成单目标 `real_shots` 草案。说明、模型与许可证见 `docs/detection_and_multi_tracking.md` |
| 真实画面真值：地标和轮胎接地点 | 规程见 `docs/annotation_protocol.md`。第一次：`python scripts/annotate_landmarks.py --shot <名称> --video <视频> --annotator <姓名>`（每 2 s 抽一个关键帧到 `data/annotations/<名称>/landmark_frames/`，画面不进 git），之后去掉 `--video` 继续标；窗口左侧整帧粗点，右上放大区精点，右下显示参考图 R 上的同一地标，按 `h` 看按键。估计集 / 评估集由工具按固定种子自动划分；`--status` 看进度和警告，`--previews` 出审核图，`--approve --reviewer <姓名>` 是唯一的审核入口，审核后改动会使该帧失效。AI 起草（规程第 14 节）：`python scripts/draft_landmarks.py --shot <名称> --propose` 在 R 上提出候选，人在 R 上补到 8 个以上后 `--propagate` 传播到其余关键帧（不使用流程的配准）；审核前先 `annotate_landmarks.py --blind-check --checker <姓名>` 抽查 AI 点的误差 |
| 人工标注每辆车 + 按视频评估 | `python scripts/make_box_template.py 视频.mp4 --shot 名称` 抽帧并生成空表（`outputs/box_templates/<名称>/`，帧是素材，不进 git）；人工填好后存为 `人工标注/赛车标注/<名称>/annotations/car_boxes.csv`，再 `python scripts/eval_detections.py --truth ... --pred outputs/multi/<名称>/detections.csv --video 视频路径`：每次只评一个视频（召回、精度、按大小和可见度），缺标注人时提示不是人工参考 |
| 检测器逐视频评估（真实模型） | 权重：`models/yolox_{s,l}/`（YOLOX 官方 ONNX，Apache-2.0，COCO 训练；来源和 SHA-256 见 `data/SOURCES.md`）。`python scripts/detect_frames.py --truth 人工标注/赛车标注/<视频>/annotations/car_boxes_draft.csv --frames-dir 人工标注/赛车标注/<视频>/frames --weights models/yolox_l/yolox_l.onnx --out-dir 人工标注/赛车标注/evaluations/detector_eval_<日期>/<视频>/yolox_l`，再 `python scripts/eval_detector_matrix.py ...` 和 `python scripts/summarise_detector_eval.py 人工标注/赛车标注/evaluations/detector_eval_<日期>`。每段视频单独评估，不合并。2026-10-16 的结果和结论见 `人工标注/赛车标注/evaluations/detector_eval_20261016/README.md`：预训练模型还不能可靠检测航拍赛车 |
| 比赛区域过滤（可选，逐视频） | 区域配置放在 `configs/race_areas/<视频>.yaml`，只列出要排除的非比赛区域（停车场、围场、服务道）；赛道、缓冲区和草地都保留。运行 `python scripts/filter_race_area.py --dets <detections.csv> --race-area configs/race_areas/<视频>.yaml --truth <标注表> --frames-dir <帧目录> --out-dir <输出目录>`，保留和排除的框分别写入两个文件，并画出区域边界。不给配置时不过滤任何框；只要有真值框会被排除就停止运行。shot01 的区域已由用户确认（2026-10-16），审查结果见 `人工标注/区域标注/race_area/race_area_review_20261016/README.md`；Solberg 不设区域 |
| 比赛区域只标记、不删除（推荐） | 全画面检测始终是主结果。`python scripts/filter_race_area.py --mode tag ...` 保留全部原始框，给每个检测框和真值框加上 `zone` 列（`area_summary.json` 里 `deleted` 为 0），真值框在区域外时只列出、不停止运行；`python scripts/eval_zones.py --truth ... --pred .../detections.csv --video ... --race-area ...` 只做一次全画面匹配，再按区域拆分统计（区域内 + 区域外 = 全画面），候选区域下的数字标为暂定；`track_cars.py --race-area ...` 给轨迹加 `zone` 列并输出"离开比赛区域"候选和预览图，不删除任何轨迹。画面2、画面3 的候选区域在 `configs/race_areas/candidates/`（待用户确认），卡车视频需要人工绘制。说明见 `人工标注/区域标注/race_area/race_area_review_20261017/README.md`。区域指标不代表事故检测能力 |
| 赛场区域分割（逐像素，可选；尚无模型） | 类别：赛道、缓冲区/草地/可能的事故区域、维修区、停车场/围场/服务道路、固定场景、不确定；255 = 未标注（不是负样本）。标注：`python scripts/make_region_templates.py` 生成每段视频的代表帧模板和初稿（初稿均为"待人工审核"），`python scripts/annotate_regions.py --video <视频> --frame <帧> --annotator <姓名>` 画多边形，`--approve --reviewer <姓名>` 是唯一的审核入口。推理与给车辆框加区域标签：`python scripts/segment_regions.py --backend onnx|masks|race-area ... --dets ...`（取框底边中点，全部原始行保留，只追加区域列）；训练 `.venv-train/bin/python scripts/train_region_seg.py --split ...`、评估 `python scripts/eval_regions.py ...` 只接受已审核掩码、按整段视频划分。2026-10-17：项目里没有分割模型或权重，已审核掩码为 0 帧，所以训练和正式评估都被阻塞；说明见 `人工标注/区域标注/README.md` |
| 检测器微调实验（YOLOX，逐视频交叉验证） | 训练环境与项目 `.venv` 分开：`.venv-train/`（torch），YOLOX 0.3.0 源码在 `third_party/`，初始权重为 `models/yolox_{s,l}/*.pth`。先用 `python scripts/make_finetune_manifest.py ...` 生成数据清单和按视频的划分，再用 `.venv-train/bin/python scripts/finetune_yolox.py --manifest ... --fold fold1 --model yolox_s ...` 训练，然后对验证视频运行 `detect_frames.py --from-jpg` 和 `eval_detector_matrix.py`，最后 `compare_finetune.py` 生成对比。2026-10-17 的实验报告见 `人工标注/赛车标注/training_runs/20261017_yolox_finetune/README.md`（两折结果不一致，没有观察到可靠提升）；实验模型在 `models/finetuned_racing/20261017/`，只供本地实验 |
| 单个多视角模型 + 旋转增强（YOLOX-S，按整段视频留出） | `make_finetune_manifest.py` 新增 `--split "名称:train=a,b:val=c"`、`--group 视频=场地`（同场地出现在训练和测试两边时会标出）和 `--table`；`finetune_yolox.py` 新增 `--rot90 P`、`--rotate-deg D --rotate-p P`（默认关闭，关闭时与以前完全一致）。整套实验：`人工标注/赛车标注/training_runs/20261017_multiview_s/run_experiment.sh`，评估 `run_fold_evals.sh`，汇总 `summarise.py`。2026-10-17 结果见该目录的 `README.md`：在没见过的视频上 AP 普遍提高，但固定阈值下的 F1 不稳定，误检仍是主要问题；没有运行 YOLOX-L，也没有证据需要分视角的两个模型。F1 Start 和 Solberg 不参与训练 |
| 切块合并方式（大车的部分重复框） | 2026-10-17 起默认 `contained`（NMS 后去掉 ≥ 80% 面积落在更高分框内的框；依据见 `人工标注/赛车标注/training_runs/20261017_false_box_reduction/README.md`）。之前的所有运行都是 `nms`，复现它们要加 `--tile-merge nms`。也可用 `--tile-merge border`、`size`、`border+contained`；`--save-raw` 另存合并前的框，再用 `python scripts/eval_tile_merge.py --truth ... --run-dir ...` 离线比较各种合并方式，`python scripts/summarise_tile_merge.py <目录>` 汇总。配置里写 `detector.tile_merge`。2026-10-17 的逐视频对比和推荐见 `人工标注/赛车标注/training_runs/20261017_tile_merge/README.md`（`contained` 基本不丢车；`border` 精度更高，但整帧认不出大车时会丢车） |
| 道路偏离候选 | 先跑 `run_real_shot.py --shot solberg_crash`，再 `F5` → `Off-track candidates vs annotation (solberg_crash)`；结果在 `outputs/offtrack/`，说明见 `docs/solberg_crash_findings.md` |
| 人工重初始化成本 | `F5` → `Re-init cost: simulated reviewer, old / guided / re-acquiring front ends (real shots)`：模拟复核员按参考帧逐个修正（重初始化框 / 隐藏区间），统计旧前端、新前端（背景引导的 CSRT + 锁定/遮挡检测）和加上丢失后自动重新捕获（`real.reacquire`：模板 + 运动补偿帧差，候选须像车一样运动几帧才恢复，每次自动恢复单独计数）的前端各需几次干预；加 RQ4 遮挡/变焦合成镜头用第二个条目（约 2 小时）。跟踪器参数在 `real.tracker`，监视器在 `real.monitor`，重新捕获在 `real.reacquire`；结果在 `outputs/reinit_eval/report.md`，说明见 `docs/reinit_findings.md` |
| 汇报 PPT 素材 | `presentation/README.md`：幻灯片顺序、关键数字、图和视频的路径、必须说明的限制。汇总图用 `.venv/bin/python presentation/make_figures.py` 重画，输出到 `outputs/presentation/`。脚本放在 `scripts/` 外面，所以不会让结果表变成"代码已变" |
| 跑测试 | 左侧「测试」面板，或任务 `Run tests` |
| 代码检查 | 任务 `Lint (ruff)`；保存时自动格式化 |

## 目录结构

顶层（2026-12-08 整理）：

```
README.md                本文件
configs/ src/ scripts/   配置、代码、可运行脚本（这三个目录的内容决定结果表的代码摘要，见 F-1）
tests/                   pytest 测试
data/                    镜头软链接、真值、参考帧、合成数据、素材记录 SOURCES.md
docs/                    任务表、标注规程、各项实验和决定的记录、结果索引
outputs/                 运行结果（不进 git）；logs/ 放早期手动运行的日志
presentation/            汇报 PPT 的讲稿和画图脚本（图输出到 outputs/presentation/）
人工标注/                标注工具的工作目录：赛车框、区域、专项事件、训练实验记录
素材/                    原始视频（不进 git，只读）
课程文档/                开题报告、10 月的项目总结 PDF、参考教材（教材不进 git）
models/ third_party/     本地模型权重和 YOLOX 源码（不进 git）
pyproject.toml uv.lock   Python 环境
```

`src/` 和 `scripts/` 的细分：

```
configs/default.yaml     所有参数（标注了哪些取自开题报告，哪些待调）
src/aerialrace/
  video.py               读视频 + 每帧时间戳（Δt 取自时间戳）
  config.py              读取配置、解析相对路径
  registration/          阶段 A：掩膜、Shi–Tomasi + KLT、RANSAC 单应、C1/C2/C3、质量标记   (R1)
  reference/             阶段 B：参考坐标系、地面点近似、单位；local.py：逐帧局部参考        (R1)
  tracking/              阶段 C：CSRT、匀速卡尔曼 + RTS 平滑、无真值时的跟踪健康监测       (R2)
                         multi.py：多车关联（两轮匹配、相机运动补偿、ID 存疑标记）
  detection.py           本地 ONNX 检测器接口（YOLOX / YOLOv8 输出、切块推理）；不含权重
  events/                阶段 D：停车规则、排除、合并、候选输出                             (R3)
  pipeline/              阶段 C/D 的核心流程，可跑任意镜头列表（阶段脚本与 RQ4 扫描共用）；
                         real.py：真实画面（无真值）上的整条流程
  synthetic/             合成序列生成器；遮挡物、第二辆车、难度旋钮（difficulty.py）       (R4)
  evaluation/            指标、一对一事件匹配、失败分析                                     (R4)
scripts/                 可直接运行的脚本（check_env.py 等）
```

## 数据

- 试验片段：`data/raw/shot01_aerial.mp4`（指向 `素材/航拍赛车画面.mp4` 的软链接）。
  3840×2160，24 fps，557 帧（23.2 s），单个连续镜头，无转播图形。
- 按开题报告 §6.2，每段画面都要在 `data/SOURCES.md` 记录来源与许可；画面不进 git、不分发。
