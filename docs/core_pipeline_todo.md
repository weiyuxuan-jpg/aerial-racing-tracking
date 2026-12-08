# 核心管线未完成任务表

整理日期：2026-10-18。依据：开题报告 `课程文档/开题报告/Project_Proposal_Aerial_Racing_Tracking.pdf`（§5 技术方案、§6 数据与真值、§7 评估、§8 交付物），以及当天对代码的逐阶段核对。

## 使用说明

- **人员：** 项目目前只有 Yuxuan Wei 一人（2026-10-18），所有任务都由本人完成，不做分工，也不上传到远程仓库。做完一项就把"状态"改为"进行中"或"已完成"。
- **截止时间：** 可行性检查 10/30，开题 11/4，M1 11/17，M2 11/24，M3 12/1，录制汇报 12/8，终稿 12/18。
- **研究范围（2026-10-19 起）：** 航拍赛车运动，包括全尺寸赛车，以及单独一层的卡丁车（Yuxuan Wei 决定）。RQ1–RQ2 的所有结果都按层分开报告，**不跨层取平均**。每段镜头的层、场地组以及开发 / 测试角色登记在 `configs/splits.yaml`，用 `aerialrace.shots.load_shots` 读取并校验。卡丁车层只有 karting 一段，只能作测试镜头，参数沿用全尺寸开发集，结果只算一个案例。
- **最低可交付结果（开题报告 §8）：** 核心管线；至少 6 段真实镜头和合成数据上 C0 vs C2 的 RQ1–RQ2；合成数据上的 RQ3。现在的 6 段是全尺寸 5 段加卡丁车 1 段，分层报告，不能写成 6 段同类镜头。
- **素材授权：** 2026-10-18 时 `素材/` 里的全部素材已获授权（Yuxuan Wei 确认）。2026-10-19 新加的两段也都已确认：karting 2026-10-19，bend_race 2026-11-02。各段的来源和授权条款已填（任务 0-1）：6 段 Pexels 视频按 Pexels License；其余 7 段是网上找到的素材，作者声明可以使用（Yuxuan Wei，2026-12-08）。

## 当前最卡进度的问题

**2026-12-08 更新：已经不卡了。** 6 段核心镜头都有了审核过的地标；除 bend_race 外，5 段都有轮胎点。真实 RQ1、RQ2 已经打分，结果见 `docs/claude_annotation_20261207.md` 第 16 节。真值由 Claude 标注并代为审核，报告里要写明这一点。下面是 10-18 时的原文，留作记录。

（10-18 原文）真实数据上没有人工真值：没有地标，也没有轮胎接地点。所以 RQ1 和 RQ2 在真实视频上都还没法打分；现在真实数据上的 RQ1 只有 SIFT 代理误差。

RQ1–RQ2 的核心镜头（任务 0-2 检查后，2026-10-19；都是 ≥ 20 s 的单一连续镜头，且配准达标；登记在 `configs/splits.yaml`）：

| 镜头 | 层 | 长度 | 内点率中位数 | 场地组 | 备注 |
|---|---|---|---|---|---|
| shot01 | 全尺寸 | 23.2 s | 0.968 | ims | IMS |
| hua2 | 全尺寸 | 46.4 s | 0.965 | 单独一组 | 几乎垂直俯视，镜头几乎不动 |
| hua3 | 全尺寸 | 24.1 s | 0.971 | ims | IMS |
| track_parking | 全尺寸 | 35.0 s | 0.992 | 单独一组 | 俯视，画面离开第 0 帧 |
| bend_race | 全尺寸 | 27.5 s | 0.972 | ims（暂定） | 镜头几乎不动；疑似 IMS，未确认；授权 2026-11-02 已确认 |
| karting | 卡丁车 | 36.3 s | 0.978 | 单独一组 | 低空移动无人机，视差强；只能作测试镜头 |

不合格、只作补充的镜头：
- overtaking：加遮罩后仍不达标，内点率 0.466；
- single_lap：穿越机，88% 的帧配准无效；
- truck、solberg_crash、f1_start_crash、topdown、woodland：都短于 20 s。

详见 `docs/shot_check_20261019.md`。

## 建议顺序（2026-10-19 更新）

已完成：0-2、0-3（候选审核）、0-4、0-5、0-7、A-1、D-4、F-3（本地提交），A-4 和 A-5 的合成数据部分。主线仍是 0-6 → A-3 → C-4，对应 M1 和 M2。

**P0：本周内，10/30 可行性检查之前**

1. **0-6 shot01（你先做）：** 在 R 上检查 5 个 AI 候选，补到 8–10 个并分布开；然后传播（`--propagate`）、盲点核查、逐帧审核，并手工标轮胎点。它卡着 A-3，也卡着 A-4、A-5 剩下的残差上限。
2. ~~0-3 统计真实停车~~：候选审核已完成（2026-10-19，Yuxuan Wei，`docs/real_stops_20261019.md`）。全尺寸赛车测试镜头 1 个，卡丁车测试镜头 15 个（单独计数），Solberg 1 个（补充镜头，不计入）。起点在镜头开始之前的停车算停车，单独标出，不参加起点时间评估（你已决定，规程第 8 节已改）。
3. **写可行性结论：** 已起草（2026-10-19，`docs/feasibility_conclusion_20261030.md`），**待你确认后定稿**。结论是 Go，按 §6.1 三条逐条写：(a) 授权通过，来源和条款待补（bend_race 的授权 2026-11-02 已确认）；(b) 配准通过，6 段核心镜头内点率中位数都 ≥ 0.96；(c) 按层：全尺寸赛车测试镜头 1 个，**未达到 10 个**，停车检测结论只在合成数据上给出；卡丁车 15 个单独计数，要不要报告 P / R / F1 待定；Solberg 不计入。两层不相加。第 6 节附开题报告 §6.1 的英文 "Outcome (October 2026)" 段落草稿。
4. **待你确认：** bend_race 和 IMS 是不是同一场地（授权 2026-11-02 已确认）；topdown、woodland、track_parking 三个暂定名要不要保留。
5. **本地提交：** 10/18 晚上的标注目录整理和 10/19 的全部改动都还没提交。

**P1：开题报告 11/4、M1 11/17**

6. ~~按 `docs/scope_change_karting_20261019.md` 更新开题报告的范围（卡丁车单独一层）~~：开题报告已写完（Yuxuan Wei，2026-11-03）。
7. 0-6 其余镜头：hua2、hua3、track_parking、bend_race、karting。等 shot01 的盲点核查结果出来，再决定是否沿用 AI 起草。
8. A-2 叠加物掩膜和镜头区间；A-3 真实数据上的 RQ1（M1）；A-4、A-5 剩下的残差上限，在开发集的真实地标上确定。
9. 0-1 补全素材的来源和授权条款。
10. ~~0-7 收尾~~：已完成（2026-10-19）。A-3、C-2、C-3、C-4、E-1 的新脚本用 `load_shots().select(...)` 选镜头，用 `use_shot(...)` 过闸门。

**P2：M2 11/24**

11. ~~B-1~~（已完成，2026-10-19）、~~B-2~~（合成部分 11/02、真实部分 12/07 已完成）、B-3、~~B-4~~（核心部分 11/02 已完成）。
12. ~~C-1~~ 给新镜头选目标车 → ~~C-2、C-3~~（12/07 已决定）→ C-4 真实数据上的 RQ2；~~C-5~~（已完成，2026-10-20）；C-6 卡丁车的监视器阈值。

**P3：M3 12/1**

13. ~~D-1~~ 维修区排除（hua2 排除区 12/07 已确认）、~~D-2 候选包~~（11/02）、~~D-3~~ 复核标签（12/07 已标）、D-5 真实停车评估或定性案例。

**P4：12/7–12/18**

14. E-1、E-2、E-3；~~F-1~~（已完成，2026-10-20）、F-2；F-4 的终稿事项。

**现在就能做、不依赖你的：** 没有了（2026-12-08）。所有编程任务已完成，真实数据的结果也已出齐：21 张表在最终代码下重跑，全部为 current（`docs/claude_annotation_20261207.md` 第 16 节）。PPT 素材在 `presentation/README.md`。

**Claude 独立完成的标注（2026-12-07）**：地标、轮胎点、目标框、C-1 目标车、条件标签、D-3 草稿标签、C-2 重复框，以及 D-1、卡丁车指标的建议，A-4 / A-5 的真实数据草稿校准（第 12 节）和 C-6 卡丁车敏感性检查（第 13 节），都在 `docs/claude_annotation_20261207.md`。**12-07 晚你把审核也交给了 Claude**（第 15 节）：0-6、目标框、C-1、E-1、D-1、D-3 已审核并批准；A-4（`direct.max_rms_px` 2.5）、A-5、B-2、C-2、C-3 和卡丁车指标都已决定。

**需要你本人做的：** F-4 (2)：终稿。（0-1 已在 2026-12-08 完成：7 段素材是网上找到的，作者声明可以使用。）其余决定已由 Claude 代为做出（12-07 晚到 12-08，第 15、16 节）：bend_race 确认是 IMS，hua2 也认定为 IMS，标为同场地留出镜头；盲点核查阈值照暂定值执行。

---

## 0. 数据与标注（开题报告 §6.1–6.3，所有阶段的前提）

| 编号 | 任务 | 具体要做什么 | 要写或改的代码和文件 | 完成标准 | 依赖 · 截止 | 状态 |
|---|---|---|---|---|---|---|
| 0-1 | 补全素材记录 | (1) 每段填权利方或来源链接、授权条款、凭证位置。(2) 2026-10-18 新来的 3 段起 ASCII 镜头名，在 `data/raw/` 建软链接。(3) 每段写场地；不知道就写 unknown，并注明和已有视频是否同一场地。(4) 每段打条件标签：steady follow、pan、zoom、occlusion、low texture、overlays、parallax，供 RQ4 分层用。 | `data/SOURCES.md`；`data/raw/<shot>.mp4` 软链接 | 11 行都没有 TODO，每段至少有 1 个条件标签 | 需要 Yuxuan Wei 提供信息 · 10/30 | 基本完成（2026-12-07 晚，Claude 代为审核，你授权；`docs/claude_annotation_20261207.md` 第 15.3、15.4 节）。(4) 条件标签已确认（hua3 改为 pan + zoom；topdown、woodland 按目测补了标签）。(1) 6 段 Pexels 视频从文件元数据补上来源链接，条款是 Pexels License；另外 7 段的来源和条款没有记录，表里写明只有你知道。(3) 每段都写了场地：bend_race 确认是 IMS；**hua2 也是 IMS（起终点的 Yard of Bricks）**，保留为测试镜头，但标为同场地留出镜头（`same_venue_as_dev`）。`data/SOURCES.md` 已经没有 TODO。**2026-12-08：**你确认这 7 段（4 段录屏、topdown、woodland、track_parking）都是网上找到的，作者声明可以使用，已写进 `data/SOURCES.md`（作者名和声明原文没有记录）。**已完成** |
| 0-2 | 确认哪些镜头可用 | (1) 每段跑 `scripts/prepare_video.py`，检查切镜、重复帧和配准情况。(2) 三段录屏（single_lap、overtaking、f1_start）用 `scripts/make_analysis_copy.py` 去掉重复帧、裁掉播放器，并保存帧对照表。(3) 从 ≥ 30 s 的镜头里选 1–2 段跑 `scripts/feasibility_check.py`，拿到内点率（候选：hua2、overtaking、赛道与停车场、single_lap）。(4) 确认 single_lap 是不是一个连续镜头。 | 不需要新代码；产出 `outputs/prepare/<shot>/`、`outputs/feasibility/<shot>/` | 一张表：镜头、长度、是否单一镜头、内点率中位数、条件标签。这张表写进可行性结论 | 0-1 · 10/30 | 已完成（2026-10-19，`docs/shot_check_20261019.md`，含下午补充检查）：13 段都是单一连续镜头。≥ 20 s 且配准达标的全尺寸赛车镜头 **5 段**：shot01、hua2、hua3、track_parking、bend_race（新）。karting（新）时长和配准也达标，但它是卡丁车，不计入；overtaking 补齐遮罩后仍不达标（0.466，无效帧 76%）；single_lap 不适合。**仍差 1 段才到 6 段**；待你确认：两段新素材的授权、bend_race 是否与 IMS 同场地、卡丁车是否扩大范围纳入 |
| 0-3 | 统计真实停车 | 按 §5.6 的定义（在赛道上持续低速或静止，不算维修区和发车），逐段人工找停车。每个停车记起止时间、上下文标签（incident / mechanical / neutralisation / congestion / unknown）、是否在维修区或发车格。少于 10 个时，RQ3 真实数据只做定性分析。 卡丁车（karting）的停车单独计数，不和全尺寸赛车合并。 | `data/annotations/<shot>/stops.csv`，列为 stop_id, start_s, end_s, context, in_pit_or_grid, annotator, checked_by, notes | 每段都有这个文件，没有停车也要有文件；总数写进可行性结论 | · 10/30 | 候选审核已完成（2026-10-19，审核者 Yuxuan Wei，记录见 `docs/real_stops_20261019.md`）：13 段生成的 96 个候选都已审核（停车 44、不是停车 52、待定 0），`stops.csv` 与审核决定逐行一致。**全尺寸赛车测试镜头：维修区和发车格以外 1 个**（hua2 s_c01），**未达到 10 个**；维修区和发车格 27 个（hua2 21、track_parking 6），不计入。**卡丁车测试镜头 15 个，单独计数，不并入全尺寸。**Solberg 补充镜头 1 个赛道外停车，单独列出，不计入测试镜头。两层不相加，不要写成“16 个”。数字只来自已生成候选的人工审核，工具可能漏掉停车，没有手工补录。34 个停车起点在镜头开始之前（维修区外 7 个：hua2 s_c01、karting 6 个）：按你的决定计入停车，单独标出，不参加起点时间评估（规程第 8 节已改）；能评估起点的维修区外停车是全尺寸 0 个、卡丁车 9 个 |
| 0-4 | 写标注规程 | 写清以下规则：(1) 地标只能取赛道平面上的静止点，如路肩角、线端、路面标记角；看台、树、护栏顶都不能用。(2) 每 2 s 一个关键帧，每帧 8–10 个点，同一地标在整段里编号不变。(3) 估计集和评估集按关键帧随机划分，至少 5 个和 3 个点，固定随机种子。(4) 和参考图 R 共享的地标不够时，经中间关键帧链接。(5) 轮胎接地点：每辆目标车 4 个，看不见的按对称估计并标 estimated。(6) 停车定义和上下文标签。(7) 目标车框每 10 帧一个。(8) 复核签字字段。 | `docs/annotation_protocol.md` | 自己确认后定稿 | · 11/10（开题报告第 1 周） | 已完成（2026-10-18 定稿：R 用第一个关键帧，不加成对关键帧，新镜头目标车在 C-1 里选） |
| 0-5 | 地标和轮胎点标注工具 | 用 OpenCV 写点选工具，风格与 `scripts/pick_box.py`、`scripts/annotate_regions.py` 一致。功能：(1) 在参考图 R（默认是第 0 关键帧）上点一次地标并编号。(2) 在每个关键帧上点出同编号地标的位置，看不见的可以跳过。(3) 点目标车的 4 个轮胎点。(4) 放大镜，4K 画面要能点到 1 px 精度。(5) 撤销和自动保存。(6) `--approve --reviewer` 作为唯一的审核入口。(7) 某帧不足 8 个地标时给出警告。 | 新建 `scripts/annotate_landmarks.py` 和 `src/aerialrace/landmarks.py`（读写、校验、`split_landmarks(seed)`）、`tests/test_landmarks.py`。数据文件：`landmarks_R.csv`（id, x_R, y_R, description）、`landmarks.csv`（frame, t_s, id, x, y, split, annotator, checked_by）、`tyres.csv`（frame, t_s, tyre fl/fr/rl/rr, x, y, estimated, annotator） | 在 shot01 上标一个关键帧能存能读；划分没有重叠；测试通过 | 0-4 · 11/10 | 已完成（2026-10-18）：工具、数据层和 9 个测试；在 shot01 上试过存取、审核和界面 |
| 0-6 | 标注 6 段以上真实镜头 | 每 2 s 一个关键帧，标地标和轮胎点；目标车框每 10 帧一个，可以先用 CSRT 预跟，再人工修正。不加成对关键帧（2026-10-18 决定）。工作量估计（2026-10-19 按核心镜头重算）：6 段（全尺寸 5 段 + karting）共约 193 s、约 100 个关键帧，地标约 800–1000 次点击，轮胎点约 400 次。其中 karting 36.3 s、19 个关键帧，没有区域掩码，R 上的地标更依赖人工（规程第 15 节）；bend_race 27.5 s、14 个关键帧。single_lap 和 overtaking 已不是核心镜头。 | `data/annotations/<shot>/` 下的上述 CSV 加 `target_boxes.csv` | 每段都已复核签字 | 0-5 · RQ1 需要的部分在 11/17 前完成 | 进行中（2026-10-19）：改为 AI 起草地标、人工审核（规程第 14 节）。shot01 已在 R 上提出 5 个候选，等你在 R 上补到 8 个以上，再传播、盲点核查、审核；轮胎点人工标。**目标车框工具已写好（2026-12-04）**：`scripts/annotate_target_boxes.py`（CSRT 预跟踪起草，逐帧接受 / 重画 / 标 partial 或 not_visible，`--approve --reviewer` 审核，规程第 7 节），测试 `tests/test_target_boxes.py`。shot01 已起草 65 个框（每 10 帧 + 9 个地标关键帧，用 12-04 重跑的前端），还没人判断；失败分类草稿里关键帧 144、192 分不开跟踪和接地点，先判断这两帧的框。**Claude 草稿（2026-12-07，按你 12/07 的要求由 Claude 独立完成，等你统一审核；`docs/claude_annotation_20261207.md` 第 1、2、4 节）**：6 段地标草稿都由 Claude 逐点审查（`draft_review.csv`）；轮胎点 hua3 6、hua2 21、track_parking 4、karting 4 个关键帧（bend_race 跳过；hua2、track_parking 是比例推算，不独立于框）；目标框 5 段全部判断（hua3、bend_race、hua2、track_parking、karting），annotator 为 Claude，`checked_by` 留空，没有 `--approve`。**2026-12-07 晚（Claude 代为审核，你授权；`docs/claude_annotation_20261207.md` 第 15 节）：**6 段的地标、轮胎点全部批准，审核人 `Claude (delegated by Yuxuan Wei, 2026-12-07)`。盲点核查由隔离上下文的子代理完成：hua3 中位数 1.46 px（超过 2 px 的占 40%，所以逐点检查过，改了 1 个点）；其余 4 段的中位数 0.14–0.66 px。留一检查又改了 track_parking 的 1 个点；karting 删了 1 个没有特征的地标。可用关键帧：shot01 12/12、hua3 11/13、bend_race 14/14、hua2 24/24、track_parking 16/18、karting 19/19。**已完成** |
| 0-7 | 划分开发集和测试集 | 按整段视频划分，同一场地的放在同一边。监视器、重新捕获、冲出赛道、停车背景检查这些阈值，都是在 shot01 和 Solberg 上调出来的，所以这两段只能放开发集。**层：** 每段镜头属于全尺寸或卡丁车层；卡丁车层只有 karting，只能作测试镜头。**已决定（Yuxuan Wei，2026-10-19）：** 开发集 = IMS 组（shot01、hua3、bend_race）加 Solberg（不是核心镜头，但已用来调过阈值）；测试集 = hua2、track_parking（全尺寸）和 karting（卡丁车）。代价是全尺寸测试镜头只有 2 段，而且 hua2 镜头几乎不动。 | 新建 `configs/splits.yaml`（dev、test、场地分组），所有 RQ 脚本都读它；测试集只在参数冻结后跑一次 | 文件存在，并且被所有脚本使用 | 需要决定 · 11/4 | 已完成（2026-10-19）：`configs/splits.yaml` 和 `aerialrace/shots.py` 记录层、场地组和开发 / 测试角色（dev = shot01、hua3、bend_race；test = hua2、track_parking、karting）。收尾：`use_shot` 闸门已接入 `run_real_shot.py`、`compare_registration.py`（新增 `--shot`、`--split`、`--stratum`、`--test-shot`）、`eval_reinit.py`（调参类，拒绝测试镜头）和 `feasibility_check.py`（筛查类，记录）；测试镜头的每次运行都记在 `data/test_runs.csv`，并补记了 0-2 的三次筛查；结果文件里记下镜头角色。新增 6 个测试。以后的 A-3、C-2、C-3、C-4、E-1 脚本也用同一套接口。**2026-12-07 补充（Claude 代为审核）：** hua2 经目测是 IMS（正面直道），与开发集同场地。它保留测试角色，加 `same_venue_as_dev` 标记，报告时算同场地留出镜头；全尺寸层里没见过场地的测试镜头只有 track_parking（`docs/claude_annotation_20261207.md` 15.4 节） |

## A. 阶段 A：相机运动估计（RQ1）

**已经有的：** 网格分桶的 Shi–Tomasi 角点 + KLT（带前后向检查）、RANSAC + 最小二乘细化、C1/C2/C3 三种链接、质量标记的计算、自适应关键帧、合成数据上对照精确真值的漂移曲线、shot01 上用 SIFT 代理误差算的漂移。

| 编号 | 任务 | 具体要做什么 | 要写或改的代码和文件 | 完成标准 | 依赖 · 截止 | 状态 |
|---|---|---|---|---|---|---|
| A-1 | 让"配准无效"真正起作用：切断轨迹，不要硬接 | **现状：** 质量标记 `c1_valid`、`c2_valid` 只被记录，没有被使用。C1 拟合失败时用单位矩阵继续往下乘；C2 的"帧→关键帧"配准失败时，用预测值 `H_kt_pred` 继续；测量照样映射进参考系。阶段 D 判断"有效"只看卡尔曼状态。这违反了 §5.3 第 5 步和 §5.6 的 (c)(iii)。**要做：** (1) 每帧给每个条件算一个"配准有效"标记。C1 看本帧拟合；C2 看帧→关键帧配准，以及新关键帧的链接；C3 看锚定。(2) 无效帧不产生测量。(3) 在无效处强制切开卡尔曼的段，后面重新开始，不把前后硬接起来。(4) 加一个配置开关，设为 false 时能复现旧结果。**实际做法：** 开关放在 `tracking.kalman.split_on_invalid`（默认 true），不放在 `registration` 下，因为 RQ4 的前端缓存键包含 registration 配置，放那里会让全部缓存失效；有效性直接从前端已有的质量信号推出，不需要改 `chains.py`。 | `src/aerialrace/pipeline/stage_c.py`（`registration_valid`、`split_masks`、`invalid_fractions`、`measurements(valid=...)`、`run_condition(breaks=...)`）；`src/aerialrace/tracking/kalman.py`（`kalman_filter(breaks=...)`）；`src/aerialrace/pipeline/real.py`；`scripts/stage_c_tracking.py`、`scripts/rq4_sweep.py`、`scripts/run_real_shot.py` 写出无效帧比例和开关状态；`configs/default.yaml`；测试在 `tests/test_tracking.py`、`tests/test_pipeline.py` | 用合成 RQ4 的快速平移、变焦级别重跑：无效帧不再产生测量，报告里多一项"无效帧比例"；shot01 结果的变化有记录 | 无 · 11/17 | 已完成（2026-10-18，见文末记录） |
| A-2 | 每段镜头的叠加物掩膜和镜头区间 | **现状：** 只有 `real_shots` 里手画的 `overlay_boxes` 矩形；`scripts/compare_registration.py` 不读掩膜，一次也只能跑配置里的一个视频；没有处理切镜，`prepare_video` 只是报告"可能有切镜"。**要做：** (1) 统一的镜头条目：视频、单镜头区间 `segments`、叠加物掩膜（台标、播放器控制栏、水印）、条件标签、属于开发集还是测试集。(2) 所有配准和评估脚本都按镜头读取；不同区间之间不链接。 | 新建 `src/aerialrace/shots.py`（读取镜头条目）；`scripts/compare_registration.py` 增加 `--shot`、使用掩膜；`src/aerialrace/pipeline/real.py` 支持 segments；掩膜放在 `data/reference/<shot>_overlay_mask.png` 或写成配置里的多边形 | 录屏镜头加掩膜后，内点率不再被台标拉向"没有运动"；切镜处不出现跨区间的轨迹 | 0-2 · 11/17 | 已完成（2026-10-20，`docs/a2_overlay_masks.md`），4 个掩膜和 single_lap 的区间已由你确认（2026-10-20）：`configs/splits.yaml` 的 13 段都有 `segments`（每段 1 个区间；single_lap 改为 0–2582，第 2583 帧已有播放器结束图标）和 `overlay_mask`（核心 6 段和 topdown、woodland、truck 为 `null`）。掩膜可以是 PNG、框或多边形，带 `status`（draft 或 confirmed），由 `shots.py`（`OverlayMask`、`shot_segments`、`shot_mask`、`shot_setup`）读取。`compare_registration.py`、`feasibility_check.py`（新增 `--shot`、`--no-mask`）、`run_real_shot.py` / `pipeline/real.py`、`eval_reinit.py` 都按镜头读取：每个区间从自己的第一帧重新开始，切点处轨迹结束（`shot_cut`），Kalman 新增 `cuts`（速度也不沿用），local 车长轨迹和停车背景检查都不跨区间；`overlay_boxes` 照常起作用，阶段 A 用它和登记掩膜的并集。新建起草工具 `scripts/draft_overlay_mask.py`（`aerialrace/overlay_draft.py`），原理是相机补偿后屏幕上不动的纹理块；预览在 `outputs/overlay_masks/<镜头>/preview.jpg`。**已确认（confirmed）：** overtaking（0-2 的掩膜，起草结果与之一致）、single_lap（起草 + 补了 2 个框）、f1_start_crash（起草）、solberg_crash（原 `overlay_boxes`，起草结果与之一致）。**检查：** shot01（可行性、RQ1、真实流水线）和 solberg 输出逐字节不变；不加掩膜时 overtaking 有 98 帧叠加物占内点多数，这些帧的相机位移估计是 5.2 px/帧（等于"没有运动"），加掩膜后是 41.8 px/帧（single_lap：7 帧，3.1 对 95.3 px）；把 shot01 切成两段测试，14 条轨迹都不跨切点。overtaking、single_lap 加掩膜后仍不达标。新增测试 `tests/test_overlay_draft.py`，`test_shots.py`、`test_real.py`、`test_tracking.py` 有补充。**限制：** 只出现不到 1 s 的叠加物起草工具找不到；镜头几乎不动时没有证据；多区间时 `run_real_shot.py` 的 frame-0 图还没按区间分开画 |
| A-3 | 真实数据上的 RQ1（地标真值） | (1) 每个标注关键帧 t，用估计集地标做最小二乘，拟合 G_{R←t}（至少 5 个点）。(2) 用评估集算 G 本身的误差，作为误差下限。(3) C0–C3 各自的转移误差：‖H_{R←r} Ĥ_{r←t} x_t − x_R‖，只在评估集上算。(4) 画误差随时间的漂移曲线，算漂移率；C3 只报告已锚定的区间，并给出覆盖率。(5) 同时报告内点率和无效帧比例。(6) 与现在的 SIFT 代理误差对比，检验代理可不可信。(7) 和 R 共享地标不够的关键帧，经中间关键帧链接，并报告由此增加的不确定度。 | 新建 `src/aerialrace/evaluation/landmarks.py`（`fit_G`、`eval_transfer`、`chain_through_intermediate`）；新建 `scripts/rq1_real.py`（循环 `configs/splits.yaml` 里的镜头 → 跑 `ChainedRegistrar` → 打分 → `outputs/rq1_real/<shot>/{per_keyframe.csv, drift_curves.png, summary.json}` 和汇总表）；新建 `tests/test_eval_landmarks.py`，用已知 H 生成地标，检验误差约为 0 | 至少 6 段镜头上 C0、C1、C2、C3 的漂移曲线和表格，一条命令就能复现 | 0-6、A-1、A-2 · **M1 11/17** | 代码已完成（2026-12-04）：`src/aerialrace/evaluation/landmarks.py`（只用估计集拟合 G、只用评估集打分、经中间关键帧链接）、`scripts/rq1_real.py`（C0–C3 转移误差、G 误差下限、漂移率、C3 覆盖率、SIFT 代理对比、按层汇总，输出 `outputs/rq1_real/`）；`compare_registration.py` 记下配准设置的摘要，配准缓存过期时 rq1_real 拒绝运行。测试 `tests/test_eval_landmarks.py`。shot01 草稿试运行：G 下限 0.3–0.6 px，C2 0.4→3.1 px，C3 约 1 px。**等 0-6**：真实结果要有审核通过的关键帧才会出来；现在用 `--include-unreviewed` 只能试运行（输出到 `*_draft/`，标 DRAFT）。开发镜头的配准缓存已用当前代码重跑（2026-12-04 17:02，`compare_registration.py --split dev --no-video`，带 run_info 和配准设置摘要，rq1_real 可以直接用）：shot01 与旧缓存一致（C2 最终 4.96 px），bend_race C2 0.53 px。**hua3 的 SIFT 代理不可用**：镜头移走后和第 0 帧直接对上的点从 1908 个降到个位数（48 个评估帧里 34 个不到 20 点），8 s 以后报出的几千像素是代理本身失效，不是配准坏了；hua3 的 RQ1 只能看地标（经中间关键帧传递）。另外 hua3 帧到关键帧（隔 2 s）内点率中位数只有 0.47、384/578 帧被标无效（相邻帧 0.97 正常），是镜头移动加看台视差造成的，属于真实结果。以后改代码时可顺带给代理加最少点数（改脚本会让合成表的摘要过期，所以这次没改）。**已完成（2026-12-08 最终重跑，`docs/claude_annotation_20261207.md` 16.3 节）：** 6 段核心镜头都已用审核过的地标打分（`outputs/rq1_real/shots.csv`，开发和测试分行；汇总按层和角色分开）。C2 误差中位数：shot01 1.01、bend_race 0.28、hua3 3.97（只有 1 个关键帧可打分）、hua2 0.25、track_parking 5.94、karting 2.75 px。C3 在有锚定的关键帧上都 ≤ 1.43 px。C2 每段都好于 C1，符合 H2 |
| A-4 | 锚定阈值在开发集上确定 | **现状：** shot01 在 16 s 和 20 s 锚定失败，原因只是 RMS 为 2.14/2.15 px，略超过 `max_rms_px` 2.0；这个阈值从来没有用开发集定过。**要做：** 在开发镜头上扫描 `direct.max_rms_px`、`min_inlier_ratio`，选地标误差最小的取值，写进配置，并注明"在开发集上选定"。 | `scripts/rq1_real.py --sweep`；修改 `configs/default.yaml` | 阈值的来源写进 `summary.json`，之后测试集不再调 | A-3 · 11/17 | 合成数据部分已完成（2026-10-19，`docs/a4_direct_calibration.md`）：在 61 个开发镜头上校准了 C2 的阈值（`scripts/calibrate_direct_quality.py --screen`）。新增 `registration.direct_valid`（内点数 ≥ 0、内点率 ≥ 0.1、修正量 ≤ 25 px），只判断"这帧算不算无效"；`registration.direct` 不变，仍决定用哪次拟合。这两项已设为默认。完整重跑：RQ3 加压 C2 F1 0.74 → 1.00；名义条件、RQ4 各级别、Stage C、shot01 的三个目标车均无变差，配准矩阵逐字节不变；RQ4 噪声 32 的速度失效消失。新阈值如果同时用于两种作用，模糊下配准误差会变成 5–9 m，所以没有这样做。**未完成：** 残差上限 `max_rms_px` 在合成数据上不起作用，shot01 的两次锚定失败（2.14/2.15 px）仍未解决，要等 A-3 的地标真值。**真实开发镜头草稿校准（2026-12-07，Claude，`docs/claude_annotation_20261207.md` 第 12 节）**：新脚本 `scripts/calibrate_real_registration.py`（只用开发镜头，用地标给被拒和被保留的拟合打分，只给建议，不改配置），草稿结果在 `outputs/registration_calibration_draft/`，`make_tables.py` 新增 `registration_bounds_real`。现在的配准下，shot01 只有第 432 帧（18 s）的锚定因残差 2.166 px 被拒（上面写的 16 s / 20 s 是 10-19 旧配准的结果），它的地标误差只有 1.20 px，和保留的锚定一样好；唯一的坏拟合 hua3 第 48 帧（10.2 px）同时被内点率下限拒绝。草稿建议：`direct.max_rms_px` 2.0 → 2.5，证据弱（独立坏拟合只有 1 个，地标未审核），**待你审核地标后重跑确认再改**。**2026-12-07 晚（Claude 代为审核，你授权；`docs/claude_annotation_20261207.md` 第 15 节）：**`direct.max_rms_px` 改为 2.5，依据已审核地标（拦住全部 2 个坏的拟合，没有误拒好的）。**已完成** |
| A-5 | C1 逐帧质量阈值在开发集上确定 | **现状：** C1 的逐帧检查 `registration.quality`（内点率 ≥ 0.5 等）从没在开发集上定过。D-4 加压测试中 C1 有 22% 的帧被判无效，A-1 在这些帧上切断轨迹；A-4 只重定了 C2。**要做：** 在开发镜头上检查 C1 的标记能不能预测真实的帧间误差、被标记的帧是不是真的更差；只有开发集显示同样的问题时，才照 A-4 的做法加一组只管有效性的宽松阈值，并在测试集上同时看停车 F1 和 M-GT 位置、速度误差。A-1 的切断开关不动。 | `scripts/calibrate_c1_quality.py`（新建）；`src/aerialrace/registration/frame2frame.py`（`PairResult.frame_valid`）；`src/aerialrace/pipeline/stage_c.py`；`scripts/revalidate_front_ends.py --c1-valid`；`scripts/compare_validity_runs.py`（新建）；`configs/default.yaml`（`registration.quality_valid`、`c1_calibration`）；`configs/experiments/a5_*.yaml`；测试在 `tests/test_c1_calibration.py`、`tests/test_registration.py` | 开发集上给出要不要改的结论和数字；如果改了，测试集上停车和配准精度都没有变差 | A-1、A-4 · 11/17 | 合成数据部分已完成（2026-10-19，`docs/a5_c1_quality.md`）：C1 不管质量如何都用这一帧的拟合，阈值只决定这帧算不算无效。开发集上被标记的帧确实更差（加压：帧间误差中位数 1.63 对 0.77 px），但切断去不掉已经乘进链里的误差：都有测量的帧上位置误差不变，速度变差，开发集还有 3 次停车被排除。新增 `registration.quality_valid`（内点率 ≥ 0.35，其余沿用 `quality`），只用于 A-1 切断，已设为默认；`registration.quality` 不变，仍用于报告和可行性检查。测试集（模拟）：加压 C1 无效帧 22% → 1.3%，C1 停车 M-auto 43/44 → 44/44、M-GT 42/44 → 44/44，0 误报；共同帧上位置误差不变，速度误差下降；RQ4 没有新增失效点，C1 在噪声 32 时的速度失效消失，抖动 ×40 的 M-auto 速度略升（0.73 → 0.78 m/s，低于阈值）。正式实现后完整重跑：结果和模拟完全相同，199 个前端的配准矩阵、跟踪框和旧阈值逐字节相同；shot01 的三个目标车、Solberg、合成 Stage C 结果完全不变。**未完成：** 残差、尺度、旋转上限在合成数据上不起作用，没有定（Solberg 的 C1 有 14% 的帧因残差 > 2 px 无效），要等 A-3 的地标真值。**真实开发镜头草稿检查（2026-12-07，`docs/claude_annotation_20261207.md` 第 12 节）**：3 段开发镜头上 C1 逐帧残差最大 0.65 px、尺度变化 < 0.05%、旋转 < 0.04°，三个上限从不触发，地标定不了它们；2 条坏的 C1 2 秒链（3.3、8.1 px）逐帧信号正常，误差来自小步累积。建议三个上限保持不变；Solberg 的 14% 无效帧仍无法核实（没有第 0 帧参考的地标）。**2026-12-07 晚（Claude 代为审核，你授权；`docs/claude_annotation_20261207.md` 第 15 节）：**三个上限不变，地标定不了它们。**已完成** |

## B. 阶段 B：参考系、接地点、单位

**已经有的：** 参考系为第 0 帧、单位 px_ref；框中心和底边中点两个函数；局部参考 `src/aerialrace/reference/local.py`；用 `approx_px_per_m` 和 `car_size_m` 粗略换算 km/h。

| 编号 | 任务 | 具体要做什么 | 要写或改的代码和文件 | 完成标准 | 依赖 · 截止 | 状态 |
|---|---|---|---|---|---|---|
| B-1 | 让 `reference.ground_point` 配置真正生效 | **现状：** 配置里写了 box_center、bottom_center、tyre_centroid 三个选项，但 `stage_c.py` 和 `real.py` 里写死了 `box_centre`；`offtrack.py` 另有一套自己的接地点函数。**要做：** 实现一个统一的 `ground_point(box, how)`，所有流程都调用它；tyre_centroid 只在有标注的帧上用，作为 M-GT。 | `src/aerialrace/reference/ground_point.py`；`src/aerialrace/pipeline/stage_c.py`、`real.py`、`offtrack.py`；新建 `tests/test_ground_point.py` | 默认 box_center 时输出与现在逐字节相同；改配置后轨迹随之改变 | 无 · 11/17 | 已完成（2026-10-19）：`src/aerialrace/reference/ground_point.py` 新增统一的 `ground_point(box, how)` 和向量版 `ground_points`，两种拼写都认（box_center / box_centre、bottom_center / bottom_centre、lower_centre）。Stage C（`measurements`、`tune`、`tracker_jitter_r`）、真实画面（`condition_results`、`local_results`）、出赛道检测（`offtrack.py` 删掉了自己那套）都调用它；stage_c_tracking、rq3_synthetic、rq4_sweep、run_real_shot、eval_reinit、compare_validity_runs、calibrate_direct_quality、calibrate_c1_quality 八个脚本都从配置读 `reference.ground_point`。`tyre_centroid` 不是框的代理，配置成它时 M-auto 会明确报错；它只作为 M-GT，新增 `tyre_centroid(tyres)`，四个轮胎点齐了才给出质心（供 B-2、C-4 用）。跟踪器本身（CSRT、监视器、重新捕获、车所在处的缩放）仍用框中心，所以缓存的前端对任何设置都能复用；出赛道检测仍用自己的 `offtrack.ground_point`（lower_centre）。**验证**（临时目录，项目 `outputs/` 没动）：默认 box_center 时，合成 Stage C 的 29 个输出文件、shot01 真实画面的 34 个输出文件都和改动前逐字节相同；改成 bottom_center 后只有 M-auto 的轨迹、指标和图变了，M-GT 完全不变（合成测试镜头 C2 平滑位置 RMSE 0.42 → 1.52 m，shot01 的轨迹整体下移约半个框高 12 px，停车候选数不变）。**注意：** 改设置后要先重跑 `stage_c_tracking.py`，真实镜头复用的 tuning.json 才对得上（bottom_center 时 R 从 3.0 变为 31.4 px²）；三种代理的正式比较是 B-2 |
| B-2 | 比较三种接地点代理（§5.4，§7.1 的一个实验因素） | **合成数据：** `car_track.csv` 里已经有三种代理和真实接地点。按车相对相机的朝向分组，统计映射到 R 后的偏移（中位数、p95）以及对速度误差的影响。**真实数据：** 在标注关键帧上，算三种代理与轮胎点质心在 R 中的距离，按朝向和是否在弯道分组。在开发集上定下用哪个代理。 **按层分开（2026-10-19）：** 卡丁车车身低，但从上方看，坐着的车手和头盔也在框里，框中心可能偏向车手。所以卡丁车单独比较，只报告结果；卡丁车用哪种代理不在 karting 上选。 | 新建 `scripts/compare_ground_points.py`，输出 `outputs/ground_point/{synthetic,real}/`（表格和图） | 一张表，加一句结论：用哪个代理、为什么；更新配置注释 | B-1、0-6 · **M2 11/24** | 合成数据部分已完成（2026-11-02，`docs/b2_ground_point_synthetic.md`）：`scripts/compare_ground_points.py`，结果在 `outputs/ground_point/synthetic/`。框底边中点最差且随朝向变化（真值框偏移 1.0 m → 2.0 m，C2 M-auto 位置 RMSE 2.11 m，速度误差翻倍）；框中心是固定 0.5 m 偏移，C2 位置 0.42 m；下移中心 0.30 m 最小，但这是因为合成渲染器把车高画成固定平移，不能推到真实画面。配置默认值不变（box_center）。**真实部分代码已完成（2026-12-04）**：`scripts/rq2_real.py` 输出 `proxy_offsets.csv`（三种代理到轮胎点质心的距离，按朝向和弯道 / 直道分组）。要等 0-6 审核通过的轮胎点，在全尺寸开发镜头上定代理，卡丁车单独报告。shot01 草稿上框底边中点最近（9.7 px，框中心 12.8 px），和合成数据相反，轮胎点审核后再看。**2026-12-07 晚（Claude 代为审核，你授权；`docs/claude_annotation_20261207.md` 第 15 节）：**真实部分保持 `box_center`：hua3 上 box_center 0.129、lower_centre 0.124、bottom_center 0.295 车身（2 帧）；shot01 只能作一致性检查。**已完成** |
| B-3 | 在代码里明确参考图 R 和 H_{R←r} | 默认 R 为每段的第 0 关键帧，此时 H_{R←r} = I。但要把这一项显式放进代码，给以后用正射影像或赛道图留接口；如果 R 不是 r，就用估计集地标拟合 H_{R←r}。 | 新建 `src/aerialrace/reference/frame.py`（`ReferenceFrame`：图像路径、H_R_r、单位）；被 `rq1_real.py` 和 `rq2_real.py` 使用 | 所有真实数据的评估都以 R 坐标报告 | A-3 · 11/17 | 已完成（2026-12-04）：`src/aerialrace/reference/frame.py`（`ReferenceFrame`：R 是标注的参考关键帧时 H_{R←r} = I，否则用两帧共有的地标拟合），rq1_real、rq2_real、E-2、E-3 都用它，结果都以 R 坐标报告 |
| B-4 | 统一单位口径 | **现状：** 真实 km/h 没有经过可核验点的标定，误差约 ±30%。开题报告规定：只有用至少 4 个可核验点标定、并用留出的距离检验过的镜头，才能报 m/s；米制标定在 §5.7 里属于扩展。**核心要做：** 报告和图默认只出 px_ref/s（或车身尺寸/s），km/h 要么标"未标定近似值"，要么去掉。**可选扩展：** 在 R 上点至少 4 个尺寸可查的点（如路肩、发车格间距），拟合 R 到米制地面的单应，并用留出的距离检验。 | 核心：修改 `scripts/run_real_shot.py` 的报告文字和图。扩展：新建 `src/aerialrace/reference/calibration.py`、`scripts/calibrate_shot.py` | 报告里不再出现未经标定的 km/h 结论 | 无 · 11/24 | 核心部分已完成（2026-11-02，`docs/tooling_20261102.md`）：新增 `real.uncalibrated_kmh`（默认 false），`run_real_shot.py` 的报告和图默认只用 px_ref/s 和车身/s，没有 km/h；打开时每处 km/h 都标 "uncalibrated"。shot01 上验证过。项目 `outputs/real/` 的旧报告重跑后才更新。可选的米制标定扩展未做（要你在 R 上点 ≥ 4 个已知尺寸点） |

## C. 阶段 C：跟踪与滤波（RQ2）

**已经有的：** 手动初始化 + CSRT、引导式 CSRT、跟踪监视器、自动重新捕获、重新框选计数；匀速卡尔曼（Δt 取自时间戳、马氏距离门限、长间隔切段）+ RTS 平滑；合成 RQ2（只有 follow_car 一个测试镜头）；真实数据有 shot01 的 3 个目标和 Solberg。

| 编号 | 任务 | 具体要做什么 | 要写或改的代码和文件 | 完成标准 | 依赖 · 截止 | 状态 |
|---|---|---|---|---|---|---|
| C-1 | 每段真实镜头建一个目标车条目 | 按开题报告，每段选 1 辆目标车。流程：`scripts/prepare_video.py` 生成草案 → `scripts/pick_box.py` 画初始框 → 跑 `scripts/run_real_shot.py` → 复核员补 `reinit_boxes`（每次都计数）→ 只在单镜头区间内运行（见 A-2）。 **karting（卡丁车层）：** 选 1 辆目标卡丁车。`car_size_m` 约 1.6 m（按 1.8 × 1.4 m 估算），只用于 km/h 读数，不作结论。画面会离开第 0 帧，`reference` 可能要用 `local`。 | 新增 `real_shots` 条目或 `configs/generated/<shot>.yaml`；不需要新代码 | 6 段核心镜头（全尺寸 5 段 + karting）都有 `outputs/real/<shot>/`，记录跟踪到的帧比例和每分钟重新框选次数 | 0-2、A-2 · 11/24 | 候选已起草（2026-12-04）：`scripts/draft_target_cars.py` 列出 5 段（hua2、hua3、track_parking、bend_race、karting）首帧上的每辆车，按看得到它在开的时长排序（不用管线自己的跟踪器，免得在测试镜头上挑"好跟的车"），并标出在维修区或和 0-3 审核停车对得上的车；预览在 `outputs/target_candidates/<镜头>/preview.jpg`，各段第 1 名写进 `configs/generated/targets_draft.yaml`（草稿，可以先试跑）。采样间隔 0.5–1 s，快车之间的关联不可靠，排序只作参考。hua3 第 1 名试跑：跟到 11.3 s 开出画面。**要你做**：看预览选车，`python scripts/draft_target_cars.py --shot <镜头> --choose N --write` 写进 `configs/default.yaml`，需要时用 `pick_box.py` 修框。hua2 第 0 帧 22 辆车都在维修车道里排成两列，s_c01 是队首（和 D-1 的冲突有关）。**Claude 已选（2026-12-07，草稿，`docs/claude_annotation_20261207.md` 第 3 节）**：5 段都取 `draft_target_cars.py` 第 1 名写进 `configs/default.yaml`，测试镜头的运行记在 `data/test_runs.csv`。hua2 的目标车是维修车道队列里的 c21，整段都在维修车道里，对 RQ3 没有可计分的停车。**2026-12-07 晚（Claude 代为审核，你授权；`docs/claude_annotation_20261207.md` 第 15 节）：**5 个由 Claude 选的目标车已确认，目标框也已批准。**已完成** |
| C-2 | 用重复标注确定测量噪声 R | **现状：** 真实镜头的 R 和 q 是在合成开发镜头上调出来、再按车的大小缩放的（`scaled_kalman`）。真实数据上 NIS 均值只有 0.26，R 约为真实抖动的 12 倍。开题报告要求 R 由重复标注的抖动来初始化。**要做：** 选 2–3 段开发镜头，各取约 20 帧，同一人隔天再标一次目标框或接地点，用稳健方差估计算出 R，按车大小归一化，以便跨镜头使用。 只在全尺寸开发镜头上定；karting 沿用，并报告它的 NIS 一致性。 | 新建 `scripts/annotation_jitter.py`；`src/aerialrace/pipeline/real.py` 的 `scaled_kalman` 改为优先读配置 `real.kalman.r_from_annotation`；补测试 | 开发镜头上 NIS 均值接近 2（2 个自由度时的期望值）；参数来源写进 `summary.json` | 0-4 · 11/24 | 代码已完成（2026-12-04）：`scripts/annotation_jitter.py --collect`（同 20 帧、隔天各标一遍目标框）和 `--estimate`（稳健方差 → R，单位车身²，`--write` 写 `configs/real_kalman_r.yaml`）；`real.kalman.r_from_annotation` 设上后 `run_real_shot.py` / `eval_reinit.py` 优先用它，参数来源写进 summary。**要你做**：两遍重复标注。**Claude 草稿（2026-12-07，`docs/claude_annotation_20261207.md` 第 9 节）**：两个上下文隔离的 Claude 子代理各标一遍（同一天），hua3、bend_race 各 20 帧，写进 `repeat_boxes.csv`；R = 3.2e-5 车身²（σ 0.0057 车身，hua3 约 0.25 px），比现在的 R 小 25–50 倍，是读框精度而不是测量噪声。`configs/real_kalman_r.yaml` 已写，**没有启用**（`r_from_annotation` 仍为 null）。**2026-12-07 晚（Claude 代为审核，你授权；`docs/claude_annotation_20261207.md` 第 15 节）：**C-2 的 R 不启用：按已审核轮胎点的速度准则，它比现在的 R 差（C2 / C3 速度 RMS 2.63 / 2.52 对 2.30 / 2.21）。**已完成（结论：保留现在的 R）** |
| C-3 | 在真实开发镜头上按条件调 q | 对 C0–C3 用同一套程序分别调 q。有关键帧速度参考时，最小化速度误差（与合成数据上的 `tune()` 方法相同）；没有时，用 NIS 一致性（均值约等于 2）。只用开发集。 只在全尺寸开发镜头上调；karting 沿用这些 q，结果标为"参数迁移"。 | 把 `src/aerialrace/pipeline/stage_c.py` 里的调参逻辑抽成通用函数 `tune_q`；新建 `scripts/tune_real_kalman.py`，输出 `configs/real_kalman_tuned.yaml` | 每个条件的 q 和选定依据都有记录 | 0-6、0-7、C-2 · 11/24 | 代码已完成（2026-12-04）：`stage_c.tune_q`（合成调参改用它，结果和原来逐项相同）、`scripts/tune_real_kalman.py`（NIS 中位数对 χ²(2) 中位数；有审核过的轮胎点时可用 `--criterion speed`），`--write` 写 `configs/real_kalman_tuned.yaml`，`real.kalman.tuned` 设上才生效。shot01 试运行：4 个条件都选到网格最小的 q（R 偏大的表现），**要先有 C-2 的 R**。**2026-12-07**：两种 R 都调过（NIS 准则，开发条目 5 个）：现在的 R 选 q 0.0003–0.003（hua3 一直拟合不好），C-2 的 R 选 q = 10；NIS 分不出哪个 R 对。配 C-2 R 的 `configs/real_kalman_tuned.yaml` 已写，**没有启用**。建议轮胎点审核后用 `--criterion speed` 二选一（`docs/claude_annotation_20261207.md` 第 9 节）。**2026-12-07 晚（Claude 代为审核，你授权；`docs/claude_annotation_20261207.md` 第 15 节）：**q 保留合成调参值：速度准则的最优 q = 0.1 只好 10%，曲线在 0.3–30 之间很平；q = 0.1 相当于约 1.5 m/s² 的加速度 σ，远低于刹车，而开发镜头里没有刹车。`real.kalman.tuned` 保持 null。**已完成** |
| C-4 | 真实数据上的 RQ2 评分 | 在标注关键帧上按式 (7) 计算 e_t = ‖p_t − p*_t‖，其中 p_t = H_{R←r} Ĥ_{r←t} g_t，p*_t = G_{R←t} g*_t。组合覆盖：C0–C3 × 滤波/平滑 × M-auto/M-GT（M-GT 用标注的轮胎点质心，用来把配准误差单独分离出来）。另外算：速度误差（参考速度取相邻两个关键帧的位置差，只是 2 s 内的平均速度，报告里注明）、跟踪到的帧比例、每分钟重新框选次数。逐段报告，不跨段合并；汇总按层（`configs/splits.yaml` 的 stratum）分开，不跨层取平均。同时检验 H1：C0 是否会掩盖真实停车，或制造假候选。 | 新建 `src/aerialrace/evaluation/real_trajectory.py`；新建 `scripts/rq2_real.py`，输出 `outputs/rq2_real/<shot>/{metrics.csv, error_vs_time.png}` 和汇总表 | 全尺寸 5 段、卡丁车 1 段分层的 C0 vs C2 位置和速度误差表（这是最低可交付结果） | A-3、B-2、C-1、C-3 · **M2 11/24** | 代码已完成（2026-12-04）：`src/aerialrace/evaluation/real_trajectory.py`、`scripts/rq2_real.py`（原始 / 滤波 / 平滑的位置误差、关键帧间弦速度误差、M-GT = 接地点处的配准误差、跟踪帧比例和重新框选次数、H1 停车核对、按层汇总，输出 `outputs/rq2_real/`）。测试 `tests/test_real_trajectory.py`。shot01 草稿试运行：C2 平滑误差中位数 13 px（0.36 车身），其中配准只占 0.7 px。**等 0-6**：真实结果要有审核通过的关键帧才会出来；现在用 `--include-unreviewed` 只能试运行（输出到 `*_draft/`，标 DRAFT）；另外 C-1 还没给其他镜头建目标车。**已完成（2026-12-08 最终重跑，16.4 节）：** 5 个有轮胎点的条目已打分（bend_race 没有轮胎点）。C2 平滑轨迹的位置误差中位数：shot01 0.36、hua3 0.29、hua2 0.08、track_parking 0.34、karting 0.37 车身；C0 是 0.2–3.1 车身。C2 剩下的误差主要来自跟踪框和接地点，不是配准（M-GT 在 C2 下 shot01 只有 0.66 px） |
| C-5 | 合成 RQ2 增加测试镜头数 | 现在只有 1 个测试镜头（follow_car）和 1 个开发镜头。生成至少 5 个测试种子，报告均值和范围。 | `scripts/make_synthetic.py` 支持生成多个种子；`scripts/stage_c_tracking.py --test` 本来就支持传多个镜头 | 至少 5 个测试种子的结果表 | 无 · 11/24 | 已完成（2026-10-20，`docs/c5_stage_c_seeds.md`）：`make_synthetic.py --seeds` 生成 follow_car_s1–s4（种子 + k × 1000，和 RQ4 相同；只换相机抖动和传感器噪声，路线、停车、相机计划运动不变）；先核对了现在的生成器能逐字节重现 follow_car 的画面。`stage_c.test` 改为这 5 个镜头，`stage_c_tracking.py` 输出 `test_summary.csv`（每个指标的平均、最小、最大），`stage_d_stops.py` 也接受列表。结果在 `outputs/c5_test_seeds/`（`configs/experiments/c5_test_seeds.yaml`；`outputs/stage_c/` 没动，开发镜头调出的 tuning.json 和原来逐字节相同）。M-auto 平滑位置 RMSE：C2 0.42 [0.38, 0.45] m，C1 0.79 [0.57, 0.99] m，每个种子上都是 C2 优于 C1；原单镜头的 C1 0.57 m 恰好是 5 个里最好的。M-GT C2 0.087 [0.038, 0.158] m。**限制：** 5 个种子不是 5 个独立场景，范围只反映抖动和噪声的影响 |
| C-6 | 卡丁车的跟踪监视器阈值 | **现状：** 监视器的阈值以车身尺寸为单位，比如 `max_decel` 是 9 个车身/s²：对 3 m 的赛车约 2.7 g，对约 1.5 m 的卡丁车框只有约 1.4 g，而卡丁车重刹接近这个值，可能被误判为"停在背景上"（parked）。`moving_speed`、`max_jump`、重新捕获的 `min_size` 也都按全尺寸赛车定。`real_shots` 条目现在只能覆盖配准、车长、尺度和参考方式，不能覆盖监视器。**要做：** (1) 允许按镜头覆盖 `monitor` 和 `reacquire` 设置；(2) karting 先沿用全尺寸的阈值，再在几组值上做敏感性检查，报告结果是否随阈值变化。不在 karting 上调到"最好"。 | `scripts/run_real_shot.py`、`scripts/eval_reinit.py`（读取 `real_shots.<shot>.monitor` / `reacquire` 覆盖）；`configs/generated/karting.yaml`（C-1 时建） | karting 的报告写明用的是哪组阈值，以及敏感性检查的结果 | C-1 · 11/24 | 第 (1) 步已完成（2026-11-02，`docs/tooling_20261102.md`）：`real_shots.<镜头>.monitor` / `.reacquire` 可以覆盖全局设置，键名写错就报错，`run_real_shot.py` 和 `eval_reinit.py` 都生效，有覆盖时写进 summary 和报告。第 (2) 步（karting 敏感性检查）要等 C-1。**第 (2) 步已完成（2026-12-07，Claude，`docs/claude_annotation_20261207.md` 第 13 节）**：新脚本 `scripts/kart_monitor_sensitivity.py`，`make_tables.py` 新增 `kart_monitor_sensitivity`（测试表）。全尺寸阈值加 7 组变化（`max_decel`、`moving_speed`（连同 `reacquire.min_speed`）、`max_jump` 各减半 / 加倍，以及按 3.0 m / 1.6 m 的物理换算），8 组的跟踪、事件、候选和跟踪框完全相同：目标车只跟踪 7.6 s，到画面边界结束，期间跳变 ≤ 0.11 车身、速度 ≥ 3.8 车身/s，离各阈值都很远。karting 保持全尺寸阈值；局限是这段里没有重刹或停车。结果在 `outputs/c6_kart_monitor_draft/`，17 次运行都记在 `data/test_runs.csv` |

## D. 阶段 D：停车候选（RQ3）

**已经有的：** α/β/T_d 规则、80% 有效帧要求、按时间排除、2 s 内合并、score、按时间 IoU 一对一匹配、P/R/F1、每分钟误报数、起点误差；真实画面上的背景检查（`stop_guard`）。

| 编号 | 任务 | 具体要做什么 | 要写或改的代码和文件 | 完成标准 | 依赖 · 截止 | 状态 |
|---|---|---|---|---|---|---|
| D-1 | 维修区和发车格的空间排除 | **现状：** 只有 `exclude_time_s`；`src/aerialrace/events/__init__.py` 写着 "Planned: spatial exclusion masks"，配置注释写着 "pit-lane masks: TODO"。**要做：** (1) 每段配置排除多边形：维修通道、维修区进出口、发车格，坐标在参考帧中；多边形的读取和经 H_C2 映射可以复用 `src/aerialrace/race_area.py`。(2) 逐帧判断目标车（平滑轨迹上的位置）是否在排除区内，在就设 `excluded[k]`。(3) 落在排除区里的真值停车不计入（§5.6）。 | `src/aerialrace/events/stop_rule.py`：`StopRuleParams` 增加 `exclude_zones`，`detect_stops` 增加 `in_zone` 参数；同步改 `src/aerialrace/pipeline/stage_d.py` 的 `counted_stops`；`src/aerialrace/pipeline/real.py` 计算 `in_zone`；`configs/race_areas/<shot>.yaml` 增加停车排除区；在 `tests/test_events.py` 补用例：车停在维修区时不产生候选 | 合成测试通过；在能看到维修区的 hua2 上验证；排除区多边形经 Yuxuan Wei 确认 | 需要确认多边形 · **M3 12/1** | 代码部分已完成（2026-11-02，`docs/tooling_20261102.md`）：`detect_stops` / `counted_stops` 支持 `in_zone`，`race_area.load_stop_zones` 读 `stop_exclusion`（参考帧坐标），`real_shots.<镜头>.stop_zones` 接入真实管线，按平滑后的 C2 位置判断；测试在 `tests/test_events.py`。hua2 的草稿多边形（车库作业带加维修车道）写在 `configs/race_areas/candidates/hua2_candidate.yaml`，**待你确认**：0-3 的 22 个停车全落在区里，包括你判为不在维修区的 s_c01，要么缩小区域，要么重看 s_c01。hua2 上的验证要等 C-1。**hua2 已验证（2026-12-07，`docs/claude_annotation_20261207.md` 第 7 节）**：`real_shots.hua2.stop_zones` 接上草稿区，977 帧都在区内，没有候选，`summary.json` 记为未确认。建议：s_c01 是同一队列的队首，改判 in_pit_or_grid = 1，区保持不变（你的决定，我没改）。**2026-12-07 晚（Claude 代为审核，你授权；`docs/claude_annotation_20261207.md` 第 15 节）：**hua2 排除区已确认；s_c01 改为 `in_pit_or_grid = 1`（原值记在 notes 里）。**已完成** |
| D-2 | 候选包 | **现状：** 每个候选只有一条 JSON 记录（起止、峰值、v_ref、v_min、q_v、score），外加整段的 `review.mp4`。**要做：** 每个候选单独输出：镜头 ID；起止和峰值时间；score；质量标记（窗口内配准无效的比例、监视器事件、背景检查结论）；缩略图（峰值帧，画上框和轨迹）；前后各 3 s 的短片段，叠加轨迹和速度曲线。再汇总成 `candidates.csv`。 | 新建 `src/aerialrace/events/package.py`（`make_package(...)`）；在 `scripts/run_real_shot.py`、`scripts/stage_d_stops.py` 里调用；补测试：文件齐全、字段完整 | 生成 `outputs/.../candidates/<id>/{candidate.json, thumb.jpg, clip.mp4}` | A-1 · 12/1 | 已完成（2026-11-02，`docs/tooling_20261102.md`）：`src/aerialrace/events/package.py`；`run_real_shot.py`（复核员拿到的配置）和 `stage_d_stops.py`（M-auto C2 平滑）都输出 `candidates/<id>/{candidate.json, thumb.jpg, clip.mp4}` 和 `candidates.csv`。在 Solberg 和 C-5 的合成镜头上验证过（`outputs/c5_test_seeds/stage_d/candidates/`，12 个候选包）。测试 `tests/test_package.py` |
| D-3 | 人工复核标签流程 | 复核员给每个候选标 true_stop、false_alarm 或 cannot_determine，可以注明看起来的原因；脚本再汇总出"复核后的精度"。 | 新建 `scripts/review_candidates.py`：播放片段，按 1/2/3 键标注，写入 `review_labels.csv`（candidate_id, label, apparent_cause, reviewer, date） | 所有真实候选都有标签 | D-2 · 12/1 | 工具已完成（2026-11-02）：`scripts/review_candidates.py <候选包目录> --reviewer <姓名>`，按 1/2/3 标注，写入 `review_labels.csv`，`--summary` 给出复核后的精度；候选变了旧标签就算过期。**要你做**：用它给真实候选打标签。**2026-12-07**：当前配置下 6 段核心镜头的复核包都是 0 个候选；Solberg 重跑后有 1 个候选，Claude 的草稿标签 true_stop 写在 `outputs/real/solberg_crash/candidates/review_labels_draft.csv`，等你用工具确认（`docs/claude_annotation_20261207.md` 第 6 节）。**2026-12-07 晚（Claude 代为审核，你授权；`docs/claude_annotation_20261207.md` 第 15 节）：**Solberg 的候选标为 true_stop，写在 `review_labels.csv`（通过工具 API 写入），复核后精度 1.000。**已完成** |
| D-4 | 更难、更多的合成停车（RQ3 的主要结论来源） | **现状：** 只有 2 个镜头共 4 个停车，C1/C2 全部找到、0 误报，停车太容易判断。**要做：** 生成至少 10 个测试种子加单独的开发种子，场景包括：停车时长 0.5–5 s（跨过 T_d）；相机跟着车一起停（检验 H1）；慢弯重刹（不应触发的负例）；接近 α 的龟速；停车时被遮挡；在画面边缘停车；快速平移或变焦时停车。α/β/T_d 只在开发种子上调。报告 C0–C3 × 滤波/平滑的 P/R/F1、每分钟误报、起点误差，并附置信区间。 | `src/aerialrace/synthetic/` 的速度剖面增加 slow_corner、crawl 段，相机增加"随车停下"的路径；`configs/default.yaml` 增加新场景；新建 `scripts/rq3_synthetic.py`，复用 `scripts/rq4_sweep.py` 的并行框架 | 生成 `outputs/rq3/summary.csv` 和图，结论写明 C0 和 C2 的对比 | A-1 · **M3 12/1** | 已完成（2026-10-19，`docs/rq3_synthetic_findings.md`）：40 个测试镜头 44 次停车，C1/C2 全部找到、0 误报（召回 1.00 [0.92, 1.00]），C0 全部漏掉（支持 H1）；龟速离阈值最近。加压版（`outputs/rq3_stress/`）发现：C2 的内点率阈值在噪声加模糊下误判 63% 的帧，A-1 的切断规则把它放大成漏检和误报（C2 F1 0.74，关闭切断后为 1.0），后续见 A-4 一栏（A-1 的切断开关未改） |
| D-5 | 真实停车：评估或定性案例 | 用 0-3 的 `stops.csv` 跑真实数据的阶段 D。真实停车达到 10 个以上时，报告 P/R/F1（给出计数和不确定度，按上下文标签分组）；不到 10 个时，只做定性案例（如 Solberg）和误报分析。 卡丁车的停车单独报告。 | 新建 `scripts/rq3_real.py`（读 `stops.csv`，调用 `event_metrics`，按 context 分组） | 一张表，或一页案例分析 | 0-3、C-1 · 12/1 | 代码已完成（2026-12-04）：`scripts/rq3_real.py`：候选和 0-3 审核停车一对一匹配，维修区 / 发车格停车单独列；门槛按登记表里全部测试镜头的审核停车数（全尺寸 1 < 10 → 只出案例 `cases.csv`）；卡丁车 P / R / F1 由 `rq3_real.report_kart_metrics`（默认 false）控制。试运行：Solberg 的停车被 C1、C2 找到，C0 漏掉。hua2、karting 要等 C-1。开发条目已正式跑（2026-12-04 16:58，`outputs/rq3_real/`）：Solberg 的停车 C1、C2 找到（起点误差 −0.04 / −0.16 s），C0 漏掉；shot01 没有审核停车，也没有候选。全尺寸测试镜头审核停车 1 个 < 10，只列定性案例。**修正（2026-12-07，`docs/claude_annotation_20261207.md` 第 8 节）**：原来按时间 IoU 把目标车的候选和画面里所有车的停车配对；现在先按位置判断停车是不是目标车的（停车框和跟踪框 IoU ≥ 0.3），别的车和身份不明的停车单独列出、不计分，门槛按目标车自己的停车数（`test_stops_target`）。真实数据上可计分的目标车停车：hua2 0、track_parking 0、karting 0、Solberg 1。建议 `report_kart_metrics` 保持 false。**2026-12-07 晚（Claude 代为审核，你授权；`docs/claude_annotation_20261207.md` 第 15 节）：**卡丁车 P / R / F1 保持关闭（`report_kart_metrics: false`，已决定）。**已完成（2026-12-08 最终重跑，16.5 节）：** 全尺寸和卡丁车测试镜头的可计分目标车停车都是 0 个，低于 10 个的门槛，只出定性案例 `outputs/rq3_real/cases.csv`。Solberg 的冲出停车被 C1、C2 找到，C0 漏掉；RQ3 的主结论仍在合成数据上 |

## E. 统一评估与失败分析（开题报告 §7.1、§7.3，RQ4）

**已经有的：** 合成数据上 7 个因素的难度扫描；质量信号预测失败的 AUC。

| 编号 | 任务 | 具体要做什么 | 要写或改的代码和文件 | 完成标准 | 依赖 · 截止 | 状态 |
|---|---|---|---|---|---|---|
| E-1 | 按条件标签分层报告 | RQ1–RQ3 的所有指标先按车辆层（全尺寸 / 卡丁车，`configs/splits.yaml`）分开，再按镜头的条件标签分层报告（平移、变焦、遮挡、低纹理、叠加物、视差）。 | 新建 `src/aerialrace/evaluation/strata.py`；各评估脚本读取 0-1 的标签 | 每张结果表都有分层版本 | 0-1 · 12/1 | 代码已完成（2026-12-04）：`src/aerialrace/evaluation/strata.py`（标签词表；只有 `conditions_status: confirmed` 的标签参与分层）；rq1_real、rq2_real、rq3_real 都输出 `by_condition.csv`；`scripts/draft_condition_tags.py` 按配准统计建议标签（平移、变焦、低纹理、叠加物、视差）。**要你做**：确认标签，写进 `configs/splits.yaml`。开发镜头的标签建议已生成（2026-12-04，`outputs/condition_tags/suggested.yaml`）：shot01、bend_race 建议 steady_follow，hua3 建议 zoom（量出的平移 0.04 画宽/s，低于阈值；视差不能自动量）。只是建议，要你在 `configs/splits.yaml` 确认。**Claude 草稿（2026-12-07，`docs/claude_annotation_20261207.md` 第 5 节）**：6 段核心镜头的标签写进 `configs/splits.yaml`，`conditions_status: draft`（shot01、hua2、bend_race steady_follow；hua3 zoom；track_parking pan（目测）；karting zoom + parallax（目测））。**要你做**：确认后改成 confirmed。**2026-12-07 晚（Claude 代为审核，你授权；`docs/claude_annotation_20261207.md` 第 15 节）：**6 段标签都改成 confirmed，分层表会用上。**已完成** |
| E-2 | 真实数据的失败分类 | 对每个漏检、误报，以及误差超过阈值的关键帧，记录最先出错的阶段：配准（地标误差大）、接地点（代理偏差大）、跟踪（IoU 低或丢失）、规则（轨迹对但规则判错），再加上条件标签；挑代表帧做成联系表。 | 新建 `scripts/failure_analysis.py`，输出 `outputs/failures/{failures.csv, contact_sheet.jpg, taxonomy.md}` | 失败分类表可以直接放进终稿 | A-3、C-4、D-5 · 12/7 | 代码已完成（2026-12-04）：`scripts/failure_analysis.py` + `src/aerialrace/evaluation/real_keyframes.py`：关键帧失败按配准 → 接地点 / 跟踪 → 跟踪归因，停车失败用 rq3_real 的案例；输出 `failures.csv`、`taxonomy.csv`、`contact_sheet.jpg`。目标框用 `scripts/annotate_target_boxes.py` 标（地标关键帧上也有框），只用已审核的人工框，IoU < 0.3 记为跟踪；没有这样的框时，接地点和跟踪分不开，记为"tracking or ground point"。`rq2_real.py` 另外报告跟踪框对目标框的 IoU、IoU ≥ 0.3 的帧比例和中心误差（2026-12-04）。shot01 草稿上发现：CSRT 的框保持最初的横向长宽比，车转向后框只盖住车的一部分。**等 0-6**：真实结果要有审核通过的关键帧才会出来；现在用 `--include-unreviewed` 只能试运行（输出到 `*_draft/`，标 DRAFT）。**已完成（2026-12-08 最终重跑，16.6 节）：** 全尺寸 dev 4 个失败（配准 2、跟踪 1、接地点 1），全尺寸 test 9 个（都是 track_parking 的配准，pan），卡丁车 test 7 个（都是配准，zoom + parallax）；`taxonomy.csv` 按层和角色分开 |
| E-3 | 真实数据上，质量信号能否预测失败 | 以"地标转移误差超过阈值"作为配准失败标签，计算内点率、残差、修正量的 AUC；以"IoU < 0.3"作为跟踪失败标签，计算 CSRT 置信度和监视器事件的 AUC；与合成结果（AUC 0.85–1.0）对比。 | 把 `scripts/rq4_sweep.py` 里的 AUC 函数抽到 `src/aerialrace/evaluation/predictors.py`；新建 `scripts/rq4_real.py` | 真实数据和合成数据的 AUC 对照表 | A-3、C-4 · 12/7 | 代码已完成（2026-12-04）：AUC 函数抽到 `src/aerialrace/evaluation/predictors.py`（`rq4_sweep.py` 改为导入）；`scripts/rq4_real.py`：同一次真实运行的质量信号对配准失败和跟踪失败的 AUC，和合成 AUC 并排；阈值在配置 `failures`（车身单位）。**等 0-6**：真实结果要有审核通过的关键帧才会出来；现在用 `--include-unreviewed` 只能试运行（输出到 `*_draft/`，标 DRAFT）。**已完成（2026-12-08 最终重跑，16.6 节）：** 全尺寸 test 的 9 个配准失败上，c2_residual 的 AUC 是 0.953（合成 0.901）、csrt_failed 0.870，但 c2_outliers 只有 0.060，方向和合成相反；卡丁车最高 0.667；全尺寸 dev 没有失败。样本少、来自单一镜头，只能算方向性证据 |

## F. 交付物与可复现性（开题报告 §8）

| 编号 | 任务 | 具体要做什么 | 要写或改的代码和文件 | 完成标准 | 依赖 · 截止 | 状态 |
|---|---|---|---|---|---|---|
| F-1 | 运行元数据 | **现状：** 配准参数从来没有写进输出目录，有些 `run.log` 已经过期。**要做：** 每个输出目录都写 `run_info.json`，内容包括 git commit、完整配置快照、命令行、输入数据的哈希、开始和结束时间。 | 新建 `src/aerialrace/runinfo.py`，在各脚本中调用 | 任何一张表都能追溯到具体的代码版本和参数 | 无 · 11/17 | 已完成（2026-10-20）：新建 `src/aerialrace/runinfo.py`。脚本的 `main` 加 `@runinfo.recorded`，读完配置后调用一次 `runinfo.configure(...)`；运行结束（正常、返回非 0、出错或中断）时，把这次运行写过的每个文件（按修改时间判断，限于输出根目录，默认 `paths.outputs`）连同 SHA-256 记进该文件所在目录的 `run_info.json`。运行记录包括：脚本、命令行、解析后的参数、工作目录、开始和结束时间、状态；git commit、`src/` `scripts/` `configs/` 有没有未提交改动，以及这三个目录当前内容的摘要（未提交的代码也能对上）；Python 和库版本；完整配置快照、配置文件和 `config_digest`；输入文件的大小和 SHA-256（共用读取函数自动登记：视频、合成真值、缓存前端、地标和区域标注、赛道区域、检测器权重、配置、`splits.yaml`；子进程读的也记）。同一目录被多次运行写过时，每个文件指向写它的那次运行，只保留还拥有文件的运行，所以只重跑一部分时旧文件不会被错记。已接入 35 个出结果的脚本（阶段 A–D、RQ1–RQ4、合成数据、检测器和区域分割工具）；标注工具（annotate_*、confirm_stops、draft_*、pick_box、make_box_template、make_region_templates、stop_candidates）不写。测试 `tests/test_runinfo.py`。**限制：** 两个运行同时写同一目录树时分不开；脚本直接用 pandas / json 读、没经过共用读取函数的文件，只有脚本显式登记的才记（eval_detections 等已登记真值和预测表）；以前的输出没有 `run_info.json`，重跑后才有 |
| F-2 | 一条命令复现每张表 | 写一个结果索引：报告里的每张表对应哪条命令、哪个输出文件。 | 新建 `scripts/make_tables.py`（或 Makefile）和 `docs/results_index.md` | 在干净的环境里能重新生成全部表格 | 各项 RQ 完成后 · 12/7 | 已完成（2026-12-04）：`scripts/make_tables.py`（`--list` 看每张表是否和当前代码一致，`--run` / `--all` 按依赖顺序重跑，测试镜头要 `--test-shots`）；`docs/results_index.md` 由 `--index` 生成。"干净环境里重新生成全部表格"要等 0-6 的标注之后才能整体验证。7 张合成表已用当前代码和默认配置整体重跑（2026-12-04，`--list` 全部为 current），和旧结果的对比见文末"F-2 合成表整体重跑"。**2026-12-07**：C-1 之后测试镜头也有了目标车条目，原来的 `--all` 会在 rq2_real 等处因为没加 `--test-shot` 而退出。现在开发表只跑开发条目（`--entries`），测试镜头另有 `real_runs_test`、`real_test_evaluations`（都要 `--test-shots`）；`condition_tags` 改为 `--split all`。测试见 `tests/test_failures.py`。**2026-12-08：** 全部 21 张表在当前代码下重跑，`--list` 全为 current（代码摘要 `82a5f230…`）。另外修了两处汇总：`rq1_real_test` 改为 `--split all`，不再覆盖开发表；RQ1、RQ2、RQ4 和失败分类的汇总按层和角色分开，不再把开发和测试混在一起（16.1 节） |
| F-3 | 版本管理 | 把未跟踪文件和改动文件分批提交到本地 git。只保留本地提交，不推送、不建远程仓库（2026-10-18 决定：只有一人，不做上传）。 | git | 本地提交完成，每个代码提交单独检出时测试都通过 | 无 | 已完成（2026-10-18，10 个本地提交 `2c083ef`…`58474ad`）。**2026-12-08** 又做了 4 个本地提交，没有推送：`11342ba` 标注记录整理、`4d8cd86` 真实数据真值和素材记录、`30384c2` 代码 / 配置 / 测试、`7de19d3` 文档和汇报素材。代码提交 `30384c2` 单独检出后测试 336 个通过、1 个跳过（试验片段是 git-ignored 的素材，本地检出里没有） |
| F-4 | 文档 | (1) `README.md` 里开题报告的路径更新为 `课程文档/开题报告/`。(2) 终稿写明各项限制、AI 使用说明（附录 A），图里的观众要打码。 | `课程文档/开题报告/`、`README.md`、终稿 | 交付前逐项核对 | 12/18 | 部分完成（2026-10-19）：(1) README 里开题报告的路径已改为 `课程文档/开题报告/`；开题报告的范围修改文字见 `docs/scope_change_karting_20261019.md`；(2) 终稿的事项未开始 |

---

## 完成记录

### A-1 配准无效帧切断轨迹（2026-10-18）

**做了什么：**

- 某帧在某个条件下配准无效时，这一帧不产生测量，卡尔曼的段在这里切开。有效性的定义：C1 看帧间拟合，C2 看帧→关键帧配准，C3 看帧→关键帧配准并且关键帧已锚定。C0 没有配准，不受影响。局部参考（`real.local`）有自己的步长检查，也不受影响。
- 开关是 `tracking.kalman.split_on_invalid`，默认 true；设为 false 就和改动前完全一样。
- 合成 Stage C、RQ4、真实画面三条流程的汇总里都新增了每个条件的无效帧比例和开关状态。

**验证（对比结果在临时目录里跑，项目的 `outputs/` 没有改动）：**

- **开关关闭 = 改动前的代码：** 合成 Stage C（24 个文件）、shot01（22 个文件）、RQ4（11 个文件）的轨迹、指标、停车候选、调参结果全部相同。不同的只有新增的列和字段，以及报告里多出的一句开关说明。
- **合成 Stage C 测试镜头 follow_car 和真实镜头 shot01：** 开关开启后结果不变。两段的 C1、C2 无效帧都是 0%；C3 的无效帧（follow_car 73.3%，shot01 17.2%）就是未锚定的帧，原来就没有测量，而且这些区间都长于 1 s，原来就会被切开。
- **RQ4：** 出现无效帧的只有这些级别（测试镜头，两个种子的平均）：噪声 σ 20（C2 2.0%）、σ 32（C1、C2 约 87%）、模糊 24/40/64 px（C2 3.8% / 18.1% / 33.8%）、变焦 0.2/0.4 每秒（C2 0.6% / 14.0%）、抖动 ×40（C2 8.3%）。旋转、遮挡、并行车各级别都是 0%，结果不变。2088 行指标里有 318 行变化，全部集中在上述级别。

**最难几级上 C2 的变化**（M-auto，平滑轨迹，两个测试种子的平均；顺序为改动前 → 改动后）：

| 级别 | 覆盖率 | 位置 RMSE (m) | 速度 RMSE (m/s) | 段数 |
|---|---|---|---|---|
| 噪声 σ 32 | 0.994 → 0.129 | 2.57 → 3.20 | 0.70 → 2.63 | 3 → 48 |
| 模糊 64 px | 0.994 → 0.660 | 1.02 → 0.90 | 0.35 → 0.34 | 3 → 18 |
| 变焦 0.4 每秒 | 0.990 → 0.852 | 0.95 → 0.98 | 0.60 → 0.68 | 4.5 → 10 |
| 抖动 ×40 | 0.982 → 0.904 | 1.07 → 1.07 | 0.76 → 0.71 | 7.5 → 28.5 |

**停车候选（开题报告的初始规则）：**

- 噪声 σ 32：C1、C2 有效帧不足 80%，每段的 2 个停车改为"无法观测、不计入"。原来这 2 个停车是在无效配准下"找到"的，F1 由 1 变为无法计算。
- 模糊 64 px 的种子 1，M-GT C2：漏掉 1 个停车，多 1 个误报。
- 用 29 个开发镜头重新调出的停车规则从 α 0.2 / β 0.2 / T_d 0.5 s 变为 α 0.1 / β 0.3 / T_d 1.5 s，所以"tuned"规则下有些行也变了（例如几个标称镜头上 C0 M-GT 的误报由 1 变为 0）。

**需要注意的地方：**

- 切断只能防止速度被硬接，不能消除链式配准已经累积进位置的偏差。所以在噪声 σ 32 这一级，位置误差没有变小。
- 零散的无效帧会把轨迹切成很多短段，每段开头的速度都不稳定，所以速度 RMSE 反而变大（σ 32 时为 0.70 → 2.63 m/s）。是否要加"最短段长"，或者让 C2 只在关键帧链接处切开，可以以后讨论；这次没有做。

**使用提示：**

- 10/14 留下的 `outputs/stage_c/*/front_end.npz` 里没有质量信号。开关开启时，`stage_c_tracking.py --reuse` 会明确拒绝运行并说明原因：去掉 `--reuse` 重跑前端（每段约 40 s），或者把开关设为 false。
- 项目 `outputs/` 里的现有结果仍是改动前的结果，需要的话按 Stage C → RQ4 → 真实镜头的顺序重跑。（合成部分已于 2026-12-04 重跑，见下一节。）

### F-2 合成表整体重跑（2026-12-04）

**做了什么：** `python scripts/make_tables.py --run` 重跑 synthetic_data、rq1_synthetic、rq2_synthetic、stage_d_synthetic、rq3_synthetic、rq4_synthetic、ground_point_synthetic，用当前代码和默认配置，全部正常结束，`--list` 全部为 current（代码摘要 `a6c95bfa…`）。重跑前跑过测试（317 个通过）。旧输出整份备份在 `outputs/pre_rerun_20261204/`（含旧合成数据文件的 SHA-256）。

| 表 | 旧结果 | 和旧结果比 | 原因 |
|---|---|---|---|
| synthetic_data | 10/14、10/20 | 21 个 mp4 逐字节相同；真值只有 follow_car、follow_car_dev 的 `car_track.csv` / `ground_truth.npz` 不同 | 这两段生成于 10/14 19:07 / 19:22，早于加入 `car_occluded_fraction` / `car_shaded_fraction` 的提交 4070cff（21:07）；画面相同，下游结果不变 |
| rq1_synthetic | 10/14 | 原 4 个场景的 `errors.csv`、`proxy_check.csv` 逐字节相同（follow_car 最终角点误差 C1 2.05 px、C2 0.68 px） | 多了 follow_car_dev / occluded / rival / rough 4 个场景：旧运行早于它们加入 `synthetic.scenarios` |
| rq2_synthetic | 10/14，1 个测试镜头 | follow_car 的指标和轨迹逐字节相同；`tuning.json` 逐字节相同（`c377f092…`），真实镜头不用重跑。5 个种子，M-auto 平滑：C2 位置 0.418 [0.376, 0.447] m、速度 0.294 [0.246, 0.368] m/s；C1 0.792 [0.569, 0.986] m、0.298 [0.249, 0.378] m/s；C3 0.515 [0.491, 0.534] m。M-GT C2 0.087 [0.038, 0.158] m | C-5（和 `outputs/c5_test_seeds/` 逐字节相同）。A-1、A-4、A-5 在这些镜头上不起作用（C1、C2 无效帧 0%）；B-1 默认 box_center 不变 |
| stage_d_synthetic | 10/14，2 个镜头 | 原 2 个镜头逐项相同；合并改为 6 个镜头：C1、C2 12/12，0 误报；C0 0/12；C3 的 12 个停车全部不计入 | C-5 |
| rq3_synthetic | 10/19 01:25 | 全部 CSV 逐字节相同：C1、C2 44/44，0 误报；C0 0/44；C3 只计入 3 个（2 TP、3 FP、1 FN） | A-4、A-5 在名义 RQ3 上不起作用 |
| rq4_synthetic | 10/14（A-1 之前） | 和 A-5 的最终验证（`outputs/a5_c1_valid/final/rq4/`）逐字节相同（只差运行时间）；和旧结果比，2088 行指标变了 150 行，全在模糊 40/64、抖动 ×40、噪声 32、变焦 0.2/0.4 | A-1 切断，加上 A-4、A-5 的有效性阈值（见 A-1、A-4、A-5 的记录） |
| ground_point_synthetic | 11/02 | 4 个输出逐字节相同 | 无 |

**RQ4 的变化：**

- 22 个失效点里只变了一个：C2 的 M-auto 位置 RMSE 在模糊 64 px 处为 1.02 → 0.997 m（阈值 1.0 m，刚好低于阈值），所以不再算失效。A-1 后是 0.90 m，A-4 后回到 0.997 m。
- 速度 RMSE 都低于 1.0 m/s，例如：模糊 64 px C2 0.345 → 0.516，变焦 0.4 C2 0.599 → 0.511，抖动 ×40 C1 0.736 → 0.783。
- 信号 AUC：连续信号（外点数、残差、修正量、NIS）在 reg、reg_step、track 标签上不变（reg_step c1_outliers 0.996，reg c2_residual 0.901，track nis 0.973）；pos 标签的失效帧 2109 → 2045，AUC 变化不超过 0.004。
- `c1_flagged`、`c2_flagged` 从 0.64–0.73 降到 0.50–0.52。这两个信号是"1 − 有效性"，A-4、A-5 之后的有效性只管切断、阈值宽松，在这些镜头上几乎不触发。旧的 AUC 是在旧质量阈值下得出的，不能和新值直接比较。
- 重新调出的停车规则（α 0.2、β 0.2、T_d 0.5 s）和卡尔曼的 q、R 都不变。

**缓存：** RQ3、RQ4 的前端缓存里，配准矩阵和跟踪框逐字节相同。不同的是：缓存键加了 `direct_valid` / `quality_valid`，多了 `q_c2_fit_used`，RQ4 有 21 个镜头的 `q_c2_valid`、9 个镜头的 `q_c1_valid` 变了。`direct_calibration.screen.front_ends` 指向的 `outputs/rq3/shots`、`outputs/rq4/shots`，以及链接到后者的 `outputs/a4_direct/baseline/rq4/shots`，现在都是新默认下的缓存；A-4 之前的旧缓存在 `outputs/pre_rerun_20261204/{rq3,rq4}/shots`。`outputs/rq3_stress/` 没有重跑。

**注意：**

- RQ4 用了 80 分钟（10/14 是 48 分钟）。这次是用电池跑的。
- F-1 的限制在这次重跑中出现过：另一个会话的 `run_real_shot.py --shot shot01` 和 stage_d_stops 同时运行，把 `outputs/stage_d/` 的 13 个文件记成了自己写的。已单独重跑 stage_d_stops 修正，输出逐字节相同。长时间运行期间，最好不要让别的脚本写 `outputs/`。
