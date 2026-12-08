# 开题报告修改清单（11/4 提交前，2026-11-02 整理）

对照的是 `课程文档/开题报告/Project_Proposal_Aerial_Racing_Tracking.pdf`，10/14 的版本，共 11 页。项目里没有它的源文件，所以下面给出每处的原文和可以直接替换的英文；中文版 PDF 在同样的位置照改。

这份清单合并了三份材料：

- `docs/scope_change_karting_20261019.md`：卡丁车分层；
- `docs/feasibility_conclusion_20261030.md` 第 6 节：可行性检查结果；
- 这次对照 PDF 新发现的问题：一人组队、损坏的图片、缺少的附录 A。

数字已更新到 11/2。

## 提交前要你先定的事

| 事项 | 影响哪几处 | 现在的情况 |
|---|---|---|
| ~~bend_race 的授权~~ | 第 12、16 条 | **已确认可用（Yuxuan Wei，2026-11-02）**：核心镜头是全尺寸 5 段加卡丁车 1 段，满足"至少 6 段"。第 12、16 条已改为这个版本。它是不是 IMS 场地仍未确认，不影响这份清单 |
| **要不要报告卡丁车层的真实数据 P / R / F1** | 第 11 条末尾的一句 | 未决定，两种写法都给了 |

另外请确认：课程允许一人组队，或者已经和讲师说明过。第 1、9、17 条按一人组队改写。

## 总表

| # | 页 | 位置 | 改什么 | 必改 / 可选 |
|---|---|---|---|---|
| 1 | 1 | 标题下的 Team 行 | 改为一人 | **必改** |
| 2 | 1 | 标题 | Racing-Car → Racing-Vehicle | 建议 |
| 3 | 1 | 摘要第一句 | 直升机 → 航拍（直升机和无人机） | **必改** |
| 4 | 1 | 摘要倒数第二句 | 加分层；写明可行性检查的结果 | **必改** |
| 5 | 2 | §2 Goal | helicopter shot → aerial shot | **必改** |
| 6 | 2 | §2 RQ1 | 加卡丁车分层 | **必改** |
| 7 | 2 | §2 RQ3 括号 | 写明全尺寸的真实停车不足 10 个 | 可选 |
| 8 | 2 | §3 范围表 | 改 In scope 第一行；Out of scope 加一行 | **必改** |
| 9 | 6 | §5.7 第一句 | four-person team → one-person project | **必改** |
| 10 | 5 | §5.4 末尾 | 加卡丁车接地点一句 | **必改** |
| 11 | 7 | §6.1 表下 | 加 "Outcome (October 2026)" 段 | **必改** |
| 12 | 7 | §6.2 Real footage | 改第一句；加 "obtained" 一句 | **必改** |
| 13 | 7 | §6.2 Synthetic | 加"每个测试场景多次随机实现" | 可选 |
| 14 | 7 | §6.3 第一段末 | 写明地标由程序起草、人工逐点审核 | **必改**（和附录 A 对应） |
| 15 | 8 | §7.1、§7.2、§7.3 | 加"按车辆层报告"三句 | **必改** |
| 16 | 9 | §8 Minimum viable result | 写明 5 + 1 | **必改** |
| 17 | 9 | §9 角色表 | R1–R4 [name] 改为一人 | **必改** |
| 18 | 10 | §10 风险表 | 加四行 | **必改** |
| 19 | 10 | §11 伦理 | 加卡丁车人员一句 | **必改** |
| 20 | 11 | 参考文献后 | 删掉黑色的损坏图片 | **必改** |
| 21 | 11 | 文末 | 补附录 A（AI 使用说明） | **必改** |
| 22 | 4 | §5.3 第 1 步 | 叠加物掩膜由程序起草、人工确认 | 可选 |

---

## 逐条修改

### 1. Team 行（第 1 页）

**原文：** Team: Yuxuan Wei, [Member 2], [Member 3], [Member 4] | Instructor: Dr. Dipanjan Saha

**改为：** Team: Yuxuan Wei (one-person project) | Instructor: Dr. Dipanjan Saha

### 2. 标题（第 1 页，建议改）

**原文：** Racing-Car Trajectory Tracking and Anomalous-Motion Candidate Detection from a Moving Aerial Viewpoint

**改为：** Racing-Vehicle Trajectory Tracking and Anomalous-Motion Candidate Detection from a Moving Aerial Viewpoint

如果想保留原标题，就在下面加一行副标题：Full-size race cars, with karting as a separate stratum

### 3. 摘要第一句（第 1 页）

**原文：** Helicopter footage is one of the most informative views of a motor race, but the camera pans, tilts, zooms and translates while it follows the cars, …

**改为：** Aerial footage, from helicopters and drones, is one of the most informative views of a motor race, but the camera pans, tilts, zooms and translates while it follows the vehicles, …

### 4. 摘要倒数第二句（第 1 页）

**原文：** We will evaluate on authorized real clips and on synthetic sequences with exact ground truth; if real stop events prove too scarce, event-detection conclusions will be limited to synthetic data.

**改为：** Full-size race cars form the main stratum; one karting race filmed by a low-altitude drone forms a separate stratum, and every result is reported per stratum, never pooled. We evaluate on authorized real clips and on synthetic sequences with exact ground truth; the feasibility check found only one real stop in the full-size test shots, so event-detection conclusions for full-size cars rest on synthetic data, and real stops serve as qualitative examples.

### 5. §2 Goal（第 2 页）

**原文：** For each authorized helicopter shot, produce …

**改为：** For each authorized aerial shot (helicopter or drone), produce …

### 6. §2 RQ1（第 2 页）

**原文：** How accurately can frame-to-frame camera motion be estimated in helicopter racing footage, …

**改为：** How accurately can frame-to-frame camera motion be estimated in aerial motorsport footage, for full-size race cars and, as a separate stratum, karting, …

### 7. §2 RQ3 的括号（第 2 页，可选）

**原文：** (Synthetic data; real data only if enough real stops are available, Section 6.1.)

**改为：** (Synthetic data; the full-size test shots contain one real stop, below the threshold of Section 6.1, so real full-size stops are used as qualitative examples.)

### 8. §3 范围表（第 2 页）

**In scope 第一行，原文：** Offline processing of authorized, pre-recorded helicopter clips and synthetic sequences

**改为：** Offline processing of authorized, pre-recorded aerial clips of motor races (helicopter and drone; full-size cars, and karting as a separate stratum) and synthetic sequences

**Out of scope 新增一行：** Pooling results across vehicle strata; claims that the karting results generalise (a single karting shot)

### 9. §5.7 第一句（第 6 页）

**原文：** To keep the first version achievable for a four-person team, one pipeline is fixed and everything else is attempted only after the core results exist.

**改为：** To keep the first version achievable for a one-person project, one pipeline is fixed and everything else is attempted only after the core results exist.

### 10. §5.4 末尾（第 5 页）

在 "… A constant offset largely cancels in speed, but a heading-dependent one does not; the comparison quantifies this." 之后加：

> For karts the body is lower (about 0.3 m), but the seated driver is part of the box seen from above, so the box centre may lie higher than for cars; the proxy comparison is reported separately for the karting stratum, and the karting shot is not used to choose the proxy.

### 11. §6.1 表下加 "Outcome (October 2026)"（第 7 页）

决策表不改。在 "Synthetic car sprites with programmed stops …" 那段之前或之后，插入：

> **Outcome (October 2026).** Licensed aerial footage was obtained, so the drone fallback was not needed. Registration works: on the shots of at least 30 s the median frame-to-frame inlier ratio is 0.965 (46 s, top-down), 0.992 (35 s) and 0.978 (36 s, karting), with no invalid frames, and all six shots of at least 20 s that pass the check (five full-size, one karting) have a median of at least 0.96. The karting shot is not used as the fallback; it is added as a separate stratum of a wider aerial-motorsport scope, with conclusions stated for it separately. Human review of the generated stop candidates found one stop outside the pit lane and grid in the two full-size test shots (below ten), so event-detection conclusions for full-size cars stay on synthetic data and real full-size footage gives qualitative stop examples only. The karting test shot has fifteen such stops; they are counted for the karting stratum alone and not added to the full-size count. These counts cover the reviewed candidates, not every stop in the footage. Stops already in progress when a clip begins are counted but left out of the onset-time evaluation.

**段末再加一句，按你的决定二选一：**

- 报告卡丁车层：For the karting stratum, real-data stop-candidate metrics are reported as a single case, with counts and their uncertainty, and not as a main RQ3 result.
- 不报告：Karting stops are likewise used as qualitative examples only.

**注意：**

- 不要写成 "sixteen stops"：全尺寸的 1 个和卡丁车的 15 个不能相加。

### 12. §6.2 Real footage（第 7 页）

**第一句，原文：** Helicopter shots are used only with documented permission from the rights holder …

**改为：** Aerial shots (helicopter shots of full-size races, and one low-altitude drone shot of a karting race) are used only with documented permission from the rights holder …

**在 "Minimum: six licensed shots of at least 20 s (enough for RQ1–RQ2);" 之后插入**（bend_race 的授权 2026-11-02 已确认）：

> obtained: six licensed shots of at least 20 s that pass the registration check, five of full-size cars and one of karts, reported per stratum;

**不要写"来自 5 个场地"**：shot01 和 hua3 是同一场地（IMS），bend_race 可能也是。"15–25 shots from at least two events" 这个目标不改。

### 13. §6.2 Synthetic sequences 末尾（第 7 页，可选）

> Each synthetic test scenario is rendered in several random realisations (camera vibration and sensor noise); results are given as the mean and range over them.

对应任务 C-5：合成 RQ2 现在用 5 个测试种子，见 `docs/c5_stage_c_seeds.md`。

### 14. §6.3 第一段末尾（第 7 页）

在 "… and the added ground-truth uncertainty is reported from the evaluation set." 之后加：

> To make the annotation feasible for one person, landmarks on keyframes other than the reference are proposed by an automatic matcher from the landmarks marked on the reference keyframe, and tyre-contact points may be drafted automatically; every proposed point is checked, moved or deleted by the annotator before a keyframe is approved, and only approved keyframes are used (Appendix A).

依据：标注规程第 14 节和 `docs/tutorial_0-6_shot01.md`。shot01 决定不做盲点核查，所以这里没写盲点核查。如果其余镜头做了盲点核查，到时候再补一句结果。

### 15. §7.1、§7.2、§7.3（第 8 页）

**§7.1 第一段之后插入：**

> **Vehicle strata.** Each shot belongs to one stratum, full-size cars or karts. All RQ1–RQ2 metrics are computed and reported per stratum and are never averaged across strata. The karting stratum has a single shot: it is a test shot only, uses the parameters and thresholds tuned on full-size development shots, and its results are reported as a single case, without claims that they generalise.

**§7.2 表下加：** All metrics in this table are reported per vehicle stratum.

**§7.3 末尾加：** The failure taxonomy records the vehicle stratum of every case.

### 16. §8 Minimum viable result（第 9 页）

**原文：** Minimum viable result: the core pipeline, RQ1–RQ2 for C0 vs. C2 on at least six real shots and on synthetic data, and RQ3 on synthetic data.

**改为：** Minimum viable result: the core pipeline, RQ1–RQ2 for C0 vs. C2 on at least six real shots (five full-size and one karting shot, reported per stratum) and on synthetic data, and RQ3 on synthetic data.

### 17. §9 角色表（第 9 页）

**表题：** "9 Timeline and Team Roles" 改为 "9 Timeline and Responsibilities"。

**角色表（R1–R4 和 [name] 那张）整张换成一段话：**

> The project is carried out by one person, Yuxuan Wei, who is responsible for all work packages in Table 2: registration (Stages A–B, RQ1), tracking (Stage C, RQ2), stop candidates (Stage D, RQ3), and data, annotation and evaluation (licensing, annotation protocol, synthetic generator, metrics, failure analysis, RQ4), as well as the presentation and the report.

**表下那句 "All members share annotation, failure analysis, slides and the report, …"：** 删掉。

**时间表（Table 2）：** 可以不改。如果想写进度：标注规程、合成数据生成器、阶段 A–D 的合成数据部分都已经在 10 月完成；真实数据的标注从 10 月下旬开始（shot01 已接近完成）。可以在表下加一句：

> As of November 2, the annotation protocol, the synthetic generator and the synthetic-data parts of Stages A–D already exist; annotation of the real shots is under way.

### 18. §10 风险表新增四行（第 10 页）

| Risk | Mitigation |
|---|---|
| One-person team | Core-first plan (Section 5.7); landmarks drafted automatically and checked by hand (Section 6.3); extensions only after the minimum viable result |
| Only one karting shot | Karting reported as a separate single-case stratum, with parameters transferred from full-size development shots; no claims of generalisation |
| Thresholds expressed in car sizes may not transfer to karts | Tracker-monitor thresholds kept from full-size shots and checked by a sensitivity analysis on the karting shot; reported, not tuned on it |
| Low-altitude drone parallax (light poles, trees, tents) | Landmarks only on the track surface; parallax reported as an RQ4 condition |

另外，原表 "Too few real stops" 一行的应对措施可以改成已经发生的情况（可选）：

> Occurred for full-size cars (one stop in the test shots): event conclusions limited to synthetic data and stated as such; real video used for RQ1–RQ2 and qualitative stop examples

### 19. §11 伦理（第 10 页）

在 "Spectators may appear in aerial footage; …" 一条后面加：

> The karting shot also shows drivers and team members near the paddock; the same rule applies.

### 20. 删掉第 11 页的损坏图片

参考文献 [14] 和 "Bibliographic details …" 那行下面，有一张黑底、画着白色对角线叉的图片。这是没加载出来的图片占位，内容是空的，删掉。如果原本是要放图，换成真正的图片。

### 21. 补附录 A（AI 使用说明）

§11 最后一条写着 "Use of generative AI is disclosed as required by the course policy (Appendix A)"，但 PDF 里没有附录 A。下面是按项目实际情况起草的文字，**请对照课程的 AI 政策核对后再用**：

> **Appendix A. Use of generative AI**
>
> Claude (Anthropic), used through Claude Code, assisted with the following, always under the author's direction:
>
> - **Code.** Drafting and testing the Python/OpenCV implementation of the pipeline, the synthetic generator, the evaluation scripts and the annotation tools.
> - **Annotation drafts.** Proposing landmark positions on non-reference keyframes, tyre-contact points, car boxes, overlay masks and stop candidates. Each draft is marked as such in the data files and is checked, corrected or rejected by the author before use; only human-approved annotations count as ground truth.
> - **Writing.** Drafting and editing documentation and parts of this proposal.
>
> The research questions, the decisions on scope, data and parameters, every review decision on annotations and stop candidates, and the final text are the author's.

**依据：**

- **代码和文档：** 项目里的代码和文档大部分由 Claude Code 起草。
- **标注草稿：** 地标传播、轮胎点、车框（`boxes_ai_draft.csv`）、叠加物掩膜、停车候选都有 AI 草稿，并且都标了草稿状态。
- **人工决定：** 0-3 的审核决定、A-2 的掩膜确认都由你本人完成。

如果课程要求写到具体工具版本或对话记录，再补。

### 22. §5.3 第 1 步 Masks（第 4 页，可选）

在 "… so each shot gets a static overlay mask." 后面加：

> Masks are drafted automatically from texture that stays fixed on screen while the camera moves and are confirmed by hand.

对应任务 A-2：4 段有叠加物的补充镜头，掩膜已由你在 2026-10-20 确认。

---

## 数字的出处

| 数字 | 出处 |
|---|---|
| 内点率 0.965 / 0.992 / 0.978，6 段都 ≥ 0.96，无效帧 0 | `docs/shot_check_20261019.md` |
| 全尺寸测试镜头停车 1 个，卡丁车 15 个，镜头开始前已在停的停车照算 | `docs/real_stops_20261019.md`；标注规程第 8 节 |
| 合成 RQ2 用 5 个测试种子 | `docs/c5_stage_c_seeds.md` |
| 叠加物掩膜已确认 | `docs/a2_overlay_masks.md`；`configs/splits.yaml` |
| bend_race 授权已确认（2026-11-02） | `data/SOURCES.md` |
| 一人组队（2026-10-18 起） | 你 2026-10-18 的说明 |

## 交之前再核对一遍

- 全文搜索 "helicopter"：只在说直升机镜头的地方保留，泛指的地方都改成 aerial。
- 全文搜索 "four-person"、"members"、"[name]"、"[Member"：一处都不留。
- 全文没有 "sixteen" 或 "16 stops"。
- 中文版 PDF 照同样的位置改。
