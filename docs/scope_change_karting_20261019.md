# 开题报告的范围修改文字：卡丁车单独分层纳入（2026-10-19）

**决定（Yuxuan Wei，2026-10-19）：** karting（`素材/航拍卡丁车赛道比赛.mp4`）作为单独的卡丁车层纳入 RQ1–RQ2，研究范围从"直升机航拍赛车"扩大为"航拍赛车运动"。karting 的授权已确认。

下面按开题报告（`课程文档/开题报告/Project_Proposal_Aerial_Racing_Tracking.pdf`）的章节，逐处给出原文和替换文字。替换文字是英文，可以直接替换进英文版；中文版 PDF 照同样的位置改。本文件只提供文字，没有生成 PDF。

**贯穿全文的四条原则：**

1. 每段镜头属于一个层：全尺寸赛车（full_size）或卡丁车（kart），登记在 `configs/splits.yaml`。
2. RQ1–RQ2 的所有结果按层分开报告，不跨层取平均。
3. 卡丁车层只有 karting 一段：只能作测试镜头，参数沿用全尺寸开发集，结果只算一个案例，不作推广。
4. 满足"至少 6 段"的是全尺寸 5 段加卡丁车 1 段，报告里如实这样写，不写成 6 段同类镜头。

---

## 1. 标题

**原文：** Racing-Car Trajectory Tracking and Anomalous-Motion Candidate Detection from a Moving Aerial Viewpoint

**改为：** Racing-Vehicle Trajectory Tracking and Anomalous-Motion Candidate Detection from a Moving Aerial Viewpoint

说明：车辆不再只有全尺寸赛车。如果想保留原标题，就在副标题里注明 "full-size cars and a karting stratum"。

## 2. 摘要（Abstract）

**第一句原文：** Helicopter footage is one of the most informative views of a motor race, but the camera pans, tilts, zooms and translates while it follows the cars, …

**改为：** Aerial footage, from helicopters and drones, is one of the most informative views of a motor race, but the camera pans, tilts, zooms and translates while it follows the vehicles, …

**在 "We will evaluate on authorized real clips and on synthetic sequences with exact ground truth;" 之前插入：**

> Full-size race cars form the main stratum; one karting race filmed by a low-altitude drone forms a separate stratum, and every result is reported per stratum, never pooled.

说明：只改这两处，摘要其余部分不动。

## 3. §2 目标与研究问题

**Goal 原文：** For each authorized helicopter shot, produce …

**改为：** For each authorized aerial shot (helicopter or drone), produce …

**RQ1 原文：** … estimated in helicopter racing footage, …

**改为：** … estimated in aerial motorsport footage, for full-size race cars and, as a separate stratum, karting, …

说明：RQ2–RQ4 的措辞不用改，因为分层的要求写在 §7.1。

## 4. §3 范围（Scope and Non-Goals 表）

**In scope 第一行原文：** Offline processing of authorized, pre-recorded helicopter clips and synthetic sequences

**改为：** Offline processing of authorized, pre-recorded aerial clips of motor races (helicopter and drone; full-size cars, and karting as a separate stratum) and synthetic sequences

**Out of scope 新增一行：** Pooling results across vehicle strata; claims that the karting results generalise (a single karting shot)

## 5. §5.4 接地点

**在 "This first-order estimate favours the box centre for aerial views, …" 一段后面加一句：**

> For karts the body is lower (about 0.3 m), but the seated driver is part of the box seen from above, so the box centre may lie higher than for cars; the proxy comparison is reported separately for the karting stratum, and the karting shot is not used to choose the proxy.

说明：对应任务 B-2，以及标注规程第 15 节"卡丁车框包含车手"这条暂定规则。

## 6. §6.1 可行性检查

决策表**不用改**："拿不到授权的直升机素材时，用卡丁车 / RC 赛道无人机素材"这条退路仍然成立，只是这次没有触发。

**在表下加一段 "Outcome (October 2026)"：**

> Outcome (October 2026). Licensed aerial footage was obtained, so the drone fallback was not needed. Registration works: on the shots of at least 30 s the median frame-to-frame inlier ratio is 0.965 (46 s, top-down), 0.992 (35 s) and 0.978 (36 s, karting), with no invalid frames. The karting shot is not used as the fallback; it is added as a separate stratum of a wider aerial-motorsport scope, with conclusions stated for it separately. The count of real stop events is reported with the test shots (Section 6.3); if it is below ten, event-detection conclusions stay on synthetic data as planned.

说明：数字来自 `docs/shot_check_20261019.md`。真实停车数已由任务 0-3 统计（2026-10-19，`docs/real_stops_20261019.md`），按层分别写，不要相加成 16 个。可以在最后一句之前加：

> Human review of the generated stop candidates found one stop outside the pit lane and grid in the two full-size test shots (below ten), so event-detection conclusions for full-size cars stay on synthetic data and real full-size footage gives qualitative stop examples only. The karting test shot has fifteen such stops; they are counted for the karting stratum alone and not added to the full-size count. These counts cover the reviewed candidates, not every stop in the footage.

（起点在镜头开始之前的停车算停车，但不参加起点时间评估（Yuxuan Wei 决定，`docs/real_stops_20261019.md` 第 6 节）。如果要写进去，可以在这段末尾加：Stops already in progress when a clip begins are counted but left out of the onset-time evaluation.）

## 7. §6.2 素材

**原文：** Real footage. Helicopter shots are used only with documented permission …

**改为：** Real footage. Aerial shots (helicopter shots of full-size races, and one low-altitude drone shot of a karting race) are used only with documented permission …

**在 "Minimum: six licensed shots of at least 20 s (enough for RQ1–RQ2);" 之后插入：**

> obtained: six shots of at least 20 s that pass the registration check, five of full-size cars and one of karts, reported per stratum;

说明：5 段全尺寸镜头里，shot01、hua3 是同一场地（IMS），bend_race 可能也是。所以不要写"来自 5 个场地"。目标"15–25 shots from at least two events"保持不变。

## 8. §7.1 评估：新增"车辆层"一段

**在 §7.1 第一段之后插入：**

> Vehicle strata. Each shot belongs to one stratum, full-size cars or karts. All RQ1–RQ2 metrics are computed and reported per stratum and are never averaged across strata. The karting stratum has a single shot: it is a test shot only, uses the parameters and thresholds tuned on full-size development shots, and its results are reported as a single case, without claims that they generalise.

**§7.2 表下加一句：** All metrics in this table are reported per vehicle stratum.

**§7.3 失败分析末尾加一句：** The failure taxonomy records the vehicle stratum of every case.

## 9. §8 预期成果

**原文：** Minimum viable result: the core pipeline, RQ1–RQ2 for C0 vs. C2 on at least six real shots and on synthetic data, and RQ3 on synthetic data.

**改为：** Minimum viable result: the core pipeline, RQ1–RQ2 for C0 vs. C2 on at least six real shots (five full-size and one karting shot, reported per stratum) and on synthetic data, and RQ3 on synthetic data.

## 10. §10 风险：新增三行

| Risk | Mitigation |
|---|---|
| Only one karting shot | Karting reported as a separate single-case stratum, with parameters transferred from full-size development shots; no claims of generalisation |
| Thresholds expressed in car sizes may not transfer to karts | Tracker-monitor thresholds kept from full-size shots and checked by a sensitivity analysis on the karting shot; reported, not tuned on it |
| Low-altitude drone parallax (light poles, trees, tents) | Landmarks only on the track surface; parallax reported as an RQ4 condition |

## 11. §11 伦理

**在 "Spectators may appear in aerial footage; …" 一条后面加：**

> The karting shot also shows drivers and team members near the paddock; the same rule applies.

## 12. 与本次修改无关、但定稿前也要改的一处

- **附录 A（AI 使用说明）：** 要写明真实画面的地标由 AI 起草、人工审核，并报告盲点核查的误差（标注规程第 14 节）。
