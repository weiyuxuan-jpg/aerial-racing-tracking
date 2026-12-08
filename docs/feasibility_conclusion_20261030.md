# 可行性结论（开题报告 §6.1，go / no-go）

- **截止日期：** 2026-10-30。本文 2026-10-19 起草。
- **状态：** 草稿，待 Yuxuan Wei 确认后定稿。
- **依据：** 只用已有的记录，本次没有重跑任何检查或候选生成。每个数字的出处见第 7 节。

## 结论：Go

按 §6.1 的三条逐一检查，结果如下：

| 检查 | 开题报告的标准 | 结果 | 对范围的影响 |
|---|---|---|---|
| (a) 授权 | 拿到 1–2 段授权的、连续的、≥ 30 s 的航拍镜头 | **通过。** ≥ 30 s 的 hua2、track_parking、karting 都已获授权；各段的来源和授权条款还没填。bend_race 的授权 2026-11-02 已确认 | 真实数据加合成数据，按原计划进行；不需要启用无人机素材的退路 |
| (b) 配准 | 叠加物稳定；内点率中位数 ≥ 0.5 | **通过。** 6 段核心镜头（全尺寸 5 段、卡丁车 1 段）的内点率中位数都 ≥ 0.96，无效帧都是 0 | 保留核心管线；不需要只用稳定跟拍镜头，也不需要改 RQ1 的范围 |
| (c) 真实停车 | 测试镜头里至少 10 个标注的真实停车 | **全尺寸赛车：1 个，未达到。** 卡丁车：15 个，单独一层，数字上达到 | 全尺寸赛车的停车检测结论只在合成数据上给出；真实视频用于 RQ1–RQ2，停车只做定性案例。卡丁车层要不要报告真实数据的 P / R / F1，另行决定 |

- **结论是 Go：** 项目按原计划继续。
- **唯一改变范围的是第 (c) 条：** 全尺寸赛车走决策表中 "If no" 那一栏。
- **只写分层的数字：** 全尺寸和卡丁车的停车数不相加，不写成"16 个"。

## 1. 开题报告 §6.1 的要求

10/30 之前要做三件事：

- (a) 拿到 1–2 段授权的、连续的、≥ 30 s 的镜头；
- (b) 在这些镜头上完整跑一遍 Shi–Tomasi / KLT + RANSAC，查看内点率和叠加物是否稳定；
- (c) 统计能授权的素材里有多少真实停车。

决策表：

| 检查 | 达到 | 未达到 |
|---|---|---|
| 能拿到授权的直升机素材 | 真实数据加合成数据，按原计划 | 用获得场地许可的无人机素材（卡丁车或 RC 赛道），结论单独说明，并征求讲师意见 |
| 试点镜头上配准可行（叠加物稳定；内点率中位数 ≥ 0.5） | 保留核心管线 | 只用稳定跟拍镜头；试 ECC 对齐；修改 RQ1 的范围 |
| 测试镜头里至少 10 个标注的真实停车 | 报告真实数据上的停车候选指标（RQ3） | 停车检测的结论只在合成数据上给出；真实视频用于 RQ1–RQ2 和定性停车案例 |

**适用范围：** 研究范围已扩大为"航拍赛车运动"，卡丁车单独一层（Yuxuan Wei 决定，2026-10-19，`docs/scope_change_karting_20261019.md`）。所以三条都按层分别检查，不能用别的层凑数。

## 2. (a) 授权：通过，来源和条款待补

**已获授权的：**

- **2026-10-18 的确认：** Yuxuan Wei 确认 `素材/` 里当时的全部素材都已获授权，共 11 段，包括 ≥ 30 s 的试点镜头 hua2 和 track_parking。
- **karting：** 2026-10-19 新加，已获授权（Yuxuan Wei，2026-10-19）。

所以第 (a) 条达到了，不需要启用无人机素材的退路。karting 是作为单独一层纳入的，不是作为退路，见第 1 节。

**还没完成的：**

- **来源和条款（任务 0-1）：** `data/SOURCES.md` 每一段都还是 TODO，包括：
  - 权利方或来源链接；
  - 授权条款；
  - 授权凭证放在哪里。

  条款写下来之前，按你所知道的条款使用，图里的观众照常打码（§11）。
- **bend_race 的授权已确认（Yuxuan Wei，2026-11-02）：** 它是 2026-10-19 新加的，不在 10-18 那次确认的范围里，这次补上了。它不是试点镜头，不影响第 (a) 条的结论；确认后，授权且配准达标的核心镜头是 6 段（全尺寸 5 段、卡丁车 1 段），满足 §6.2 的最低要求"至少 6 段 ≥ 20 s 的授权镜头"。它和 IMS 是不是同一场地仍未确认，所以不能写"来自 5 个场地"。
- **讲师确认来源：** §6.2 写着来源要在使用前和讲师确认。项目记录里没有这一步，需要的话要补。

## 3. (b) 配准：通过

**方法：**

- 脚本 `scripts/feasibility_check.py`，在全部帧上运行。
- 逐帧做 Shi–Tomasi + KLT + RANSAC，标准是内点率中位数 ≥ 0.5，同时看无效帧的比例。
- 无效帧按 `registration.quality` 判断。A-5 没有改这一组阈值，所以下面的数字仍然有效。

**结果：**

| 镜头 | 层 | 角色 | 时长 | 内点率中位数 | 无效帧 | 画面叠加物 |
|---|---|---|---|---|---|---|
| shot01 | 全尺寸 | 开发 | 23.2 s | 0.968 | 0 | 无 |
| hua2 | 全尺寸 | 测试 | 46.4 s | 0.965 | 0 | 无 |
| hua3 | 全尺寸 | 开发 | 24.1 s | 0.971 | 0 | 无 |
| track_parking | 全尺寸 | 测试 | 35.0 s | 0.992 | 0 | 无 |
| bend_race | 全尺寸 | 开发 | 27.5 s | 0.972 | 0 | 无 |
| karting | 卡丁车 | 测试 | 36.3 s | 0.978 | 0 | 无 |

- **试点镜头（≥ 30 s）：** hua2 0.965，track_parking 0.992，karting 0.978，远高于 0.5。
- **6 段核心镜头：** 全部 ≥ 0.96，无效帧都是 0。
- **复核：** 2026-10-19 对照了 `outputs/feasibility/<镜头>/summary.json`，和记录一致。
- **测试镜头只做了筛查：** hua2、track_parking、karting 上的这几次运行都只是筛查，没有调参，已补记在 `data/test_runs.csv`。

**叠加物：**

- 6 段核心镜头都没有叠加物，所以"叠加物稳定"这一项在核心镜头上没有可检查的内容。
- 有叠加物的 overtaking：补齐遮罩后内点率仍是 0.466，无效帧 76%，原因是快速甩镜和树冠视差，不是叠加物。它不作为核心镜头。

**限制：**

1. 内点率说明配准可行，不说明配准准确。真实数据上的 RQ1 精度要等地标真值（任务 0-6、A-3）。
2. 漂移代理（C1 对直接 SIFT）不是真值。
3. hua2 和 bend_race 的镜头几乎不动，所以 RQ1 的漂移分析主要靠 shot01、hua3、track_parking 三段。
4. shot01、hua3 都在 IMS，bend_race 疑似也在 IMS，未确认。所以不能写"来自 5 个场地"。

## 4. (c) 真实停车：全尺寸未达到，卡丁车单独计数

**统计方法：**

1. `scripts/stop_candidates.py` 生成候选，2026-10-19 只运行了一次。
2. Yuxuan Wei 在 2026-10-19 逐个审核了 13 段的全部 96 个候选：停车 44 个，不是停车 52 个，待定 0 个。
3. 计数规则：
   - 维修区和发车格里的停车不计入（§5.6）；
   - 只算测试镜头；
   - 按层分开，不跨层相加。

**按层计数**（维修区和发车格以外的停车）：

| 层 | 测试镜头 | 停车 | 其中起点在镜头开始之前 | 能评估起点时间的 | 门槛 ≥ 10 |
|---|---|---|---|---|---|
| 全尺寸赛车 | hua2、track_parking | **1**（hua2 s_c01） | 1 | 0 | **未达到** |
| 卡丁车 | karting | **15** | 6 | 9 | 数字上达到；只有一段，参数来自全尺寸开发集 |

**不计入的：**

- **维修区和发车格：** 27 个（hua2 21 个，track_parking 6 个），按 §5.6 不计入。
- **Solberg：** 1 个停在赛道外（s_e01，撞车后停住）。它是补充镜头，不是测试镜头，所以不计入，单独列出。
- **开发镜头和其他补充镜头：** 0 个。

**两层不相加：** 不要写"测试镜头共 16 个停车"。16 是全尺寸的 1 个加卡丁车的 15 个，两层不能相加。卡丁车的 15 个和 Solberg 的 1 个都不能用来凑全尺寸的数量。

### 4.1 全尺寸赛车：1 < 10，走 "If no" 那一栏

- **定量结论只用合成数据：** RQ3 的 P / R / F1、起点误差、按上下文分组，都只在合成数据上给出（任务 D-4，`docs/rq3_synthetic_findings.md`：40 个测试镜头、44 次停车）。按 §6.1 的要求，报告里写明这些结论只来自合成数据。
- **真实视频的用途：**
  - 用于 RQ1 和 RQ2；
  - 停车方面只做定性案例和误报分析（任务 D-5）：hua2 s_c01，以及 Solberg 的赛道外停车（补充镜头）；
  - 维修区和发车格的 27 个停车，可以用来检查维修区排除（任务 D-1）有没有生效，但不计入评估。

### 4.2 卡丁车：15 ≥ 10，但要不要报告 P / R / F1 待定

**三点限制：**

1. 只有一段测试镜头；
2. 参数是在全尺寸开发镜头上定的；
3. 15 个停车里有 6 个起点在镜头开始之前，能评估起点时间的只有 9 个。

**待你决定：** 要不要报告卡丁车层的真实数据 P / R / F1（`docs/real_stops_20261019.md` 第 5 节）。如果报告：

- 只作为卡丁车层的单段案例，给出计数和不确定度；
- 和全尺寸赛车分开写；
- 不作为 RQ3 的主要结论。

### 4.3 起点在镜头开始之前的停车（记录第 6 节）

- **哪些停车：** 计入的停车里有 7 个在镜头开始时已经停着：hua2 s_c01，以及 karting c48、c49、c50、c51、c53、c54。
- **怎么处理（Yuxuan Wei，2026-10-19，规程第 8 节）：**
  - 算停车，审核决定不变；
  - 单独标出；
  - 不参加起点时间评估（起点误差、检测延迟），因为看不到停下之前的速度；
  - 时间 IoU 匹配和 P / R / F1 照常计入。
- **对计数的影响：**
  - 门槛计数不变：全尺寸 1 个，卡丁车 15 个；
  - 能看到起点的停车：全尺寸 0 个，卡丁车 9 个。卡丁车层如果报告真实数据的起点时间，只能用这 9 个，要写明。

### 4.4 计数的限制

1. **只统计了生成的候选：** 数字是"已生成候选中人工确认的停车"。工具可能漏掉停车，没有候选的镜头也没有逐段人工看过或补录。
2. **时间精度：** 起止时间来自采样帧（hua2、karting 每 0.5 s，track_parking 约每 1 s），误差在一个采样间隔以内。做 RQ3 的时间评估之前要逐帧细化。
3. **维修区和发车格靠看图判断：** karting 和 track_parking 没有审核过的区域掩码。
4. **track_parking 的车框表是 AI 草稿，没有审核：** 它的 6 个停车都在维修区或发车格，不影响计数。

### 4.5 复核（2026-10-19）

- **`python scripts/confirm_stops.py --summary` 的输出：**

  ```
  full_size / test: 1 stops outside pit / grid (1 with the onset before the clip), 27 in pit / grid
  kart / test: 15 stops outside pit / grid (6 with the onset before the clip), 0 in pit / grid
  feasibility (c), per stratum (threshold >= 10 test-shot stops outside pit / grid; never pooled across strata):
    full_size: 1 in 2 test shot(s) (hua2, track_parking) -> NOT met (0 with the onset in the clip, for onset timing)
    kart: 15 in 1 test shot(s) (karting) -> met (9 with the onset in the clip, for onset timing; one test shot only; parameters from full_size: reported apart)
  ```

  全部 13 段的 `open` 都是 0。
- **文件没有被改过：** 13 段的 `stop_candidates.csv` 和 `stops.csv` 的 SHA-256 前 12 位，和 `docs/real_stops_20261019.md` 第 2 节的记录逐个相同。
- **没有改动的内容：** 没有重跑 `scripts/stop_candidates.py`；没有改动审核决定、标注、视频或证据图。

## 5. 由此确定的范围

1. **数据：** 真实数据加合成数据，按原计划。没有启用无人机素材的退路。karting 是范围扩大后单独的一层，不是退路。
2. **核心管线：** 保持不变（§5.7）。
3. **RQ1–RQ2：** 在 6 段核心镜头上做（全尺寸 5 段、卡丁车 1 段），按层报告，不跨层取平均。6 段都已获授权（bend_race 2026-11-02 确认）。
4. **RQ3：**
   - 全尺寸赛车：定量结论只用合成数据，真实视频只做定性案例；
   - 卡丁车：单独计数，要不要报告真实数据的 P / R / F1 待定；
   - 起点时间只用起点在镜头里的停车：全尺寸 0 个，卡丁车 9 个。

**还需要你处理的：**

1. 确认 bend_race 是否和 IMS 同一场地（授权已于 2026-11-02 确认）。
2. 在 `data/SOURCES.md` 填各段的来源、条款和凭证位置（任务 0-1）。需要的话，和讲师确认来源（§6.2）。
3. 决定要不要报告卡丁车层的真实数据 P / R / F1。
4. 把下面的 Outcome 段落和 `docs/scope_change_karting_20261019.md` 的其他修改写进开题报告（任务表 P1 第 6 条）。

## 6. 开题报告 §6.1 表下的 "Outcome (October 2026)"（英文草稿）

> Outcome (October 2026). Licensed aerial footage was obtained, so the drone fallback was not needed. Registration works: on the shots of at least 30 s the median frame-to-frame inlier ratio is 0.965 (46 s, top-down), 0.992 (35 s) and 0.978 (36 s, karting), with no invalid frames, and all six shots of at least 20 s that pass the check (five full-size, one karting) have a median of at least 0.96. The karting shot is not used as the fallback; it is added as a separate stratum of a wider aerial-motorsport scope, with conclusions stated for it separately. Human review of the generated stop candidates found one stop outside the pit lane and grid in the two full-size test shots (below ten), so event-detection conclusions for full-size cars stay on synthetic data and real full-size footage gives qualitative stop examples only. The karting test shot has fifteen such stops; they are counted for the karting stratum alone and not added to the full-size count. These counts cover the reviewed candidates, not every stop in the footage. Stops already in progress when a clip begins are counted but left out of the onset-time evaluation.

**和 `docs/scope_change_karting_20261019.md` 第 6 节的建议文字相比：**

- 前三句沿用建议文字。第二句后半加了"6 段核心镜头都 ≥ 0.96"。
- 原来的最后一句（"The count of real stop events is reported with the test shots …; if it is below ten, …"）删掉了：停车数现在已经统计出来，由下面两句直接写结果。
- 插入的停车段落用的是第 6 节建议的原句。
- 最后一句是第 6 节括号里给的、关于起点在镜头开始之前的停车的那句。

**卡丁车 P / R / F1 决定之后，在段末加一句：**

- **如果报告：** For the karting stratum, real-data stop-candidate metrics are reported as a single case, with counts and their uncertainty, and not as a main RQ3 result.
- **如果不报告：** Karting stops are likewise used as qualitative examples only.

**注意：**

- bend_race 的授权 2026-11-02 已确认，所以 §6.2 可以写 "obtained: six licensed shots …"（见 `docs/proposal_revision_20261102.md` 第 12 条）。
- 不要在任何地方写成 "sixteen stops"。

## 7. 数字的出处

| 数字 | 出处 |
|---|---|
| 2026-10-18 确认全部素材已获授权；karting 2026-10-19 已获授权；bend_race 2026-11-02 已获授权；来源和条款都是 TODO | `data/SOURCES.md` |
| 6 段核心镜头的时长、内点率中位数、无效帧、叠加物；overtaking 0.466、无效帧 76% | `docs/shot_check_20261019.md`（逐段检查表、补充检查、更新后的清单）；`outputs/feasibility/<镜头>/summary.json` |
| A-5 没有改 `registration.quality`，可行性检查仍用它 | `docs/a5_c1_quality.md` |
| 测试镜头上的筛查运行 | `data/test_runs.csv` |
| 层、开发 / 测试角色 | `configs/splits.yaml` |
| 96 个候选：停车 44、不是停车 52、待定 0 | `docs/real_stops_20261019.md` 第 1–2 节 |
| 全尺寸 1、卡丁车 15、维修区和发车格 27（hua2 21 + track_parking 6）、Solberg 1 | `docs/real_stops_20261019.md` 第 3–4 节；`confirm_stops.py --summary` |
| 镜头开始时已经停着的 7 个（hua2 s_c01，karting c48–c51、c53、c54），能看到起点的全尺寸 0 个、卡丁车 9 个；对这类停车的处理 | `docs/real_stops_20261019.md` 第 6 节；`docs/annotation_protocol.md` 第 8 节 |
| 合成数据 RQ3：40 个测试镜头、44 次停车 | `docs/rq3_synthetic_findings.md` |
| Outcome 段落的原句 | `docs/scope_change_karting_20261019.md` 第 6 节 |
