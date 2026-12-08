# 叠加物掩膜和单镜头区间（任务 A-2，2026-10-20）

## 结论

1. **镜头登记现在写明区间和掩膜。** `configs/splits.yaml` 的 13 段镜头都有 `segments`（单镜头区间，首尾帧）和 `overlay_mask`（叠加物掩膜，没有就写 `null`）。按 0-2 的结论，每段只有 1 个区间。代码支持多个区间：区间之间不链接、不滤波、不匹配，区间外的帧不用。
2. **single_lap 的区间改为第 0–2582 帧。** 0-2 只排除了最后一帧（2584）；这次逐帧看过，第 2583 帧右下角已经出现播放器结束画面的图标，所以一起排除。
3. **有叠加物的是 4 段补充镜头，掩膜你已确认（2026-10-20，见下一节）。** 核心 6 段，以及 topdown、woodland、truck，都没有叠加物。
4. **配准和评估脚本都按镜头读区间和掩膜：** `compare_registration.py`、`feasibility_check.py`、`run_real_shot.py`（`pipeline/real.py`），还有 `eval_reinit.py`。`real_shots` 里原有的 `overlay_boxes` 照常起作用：它们仍然用于 CSRT 涂掉、监视器和重新捕获；阶段 A 用的是它和登记掩膜的并集。
5. **没改的地方结果不变。** shot01 没有掩膜、只有 1 个区间，可行性检查、RQ1 代理、整条真实数据流水线的输出逐字节相同。solberg_crash 的登记掩膜就是它原来的 `overlay_boxes`，整条流水线的输出也逐字节相同。新增的只有元数据（`summary.json` 的 `shot_setup`、`segment`，`front_end.npz` 的 `shot_segment`）。
6. **完成标准达到了。**
   - **配准不再被叠加物拉向"没有运动"。** 不加掩膜时，overtaking 内点中位数有 16% 落在叠加物上；有 98 帧叠加物占内点的多数，这些帧估计的相机位移中位数只有 5.2 px/帧，几乎就是"没有运动"。加掩膜后，叠加物上的点不再参加拟合，这 98 帧的估计是 41.8 px/帧，跟着画面在动。single_lap 也是这样：7 帧，3.1 px 对 95.3 px。
   - **轨迹不跨区间。** 把 shot01 人为切成 0–250 和 262–556 两段测试：轨迹在切点结束，14 条轨迹（frame 0 和 local，guarded 和 naive）的 Kalman 段都不跨切点，切点之间也没有状态。
7. **overtaking 和 single_lap 加了掩膜仍然不能作为核心镜头。** 问题出在镜头本身：快速甩镜，single_lap 还是穿越机。这和 0-2 的判断一致。

## 掩膜的确认

**已确认（Yuxuan Wei，2026-10-20）：** 你看过预览图后，确认了下面 4 个掩膜和 single_lap 的区间 0–2582。`configs/splits.yaml` 里 4 个掩膜都改为 `status: confirmed`，`data/reference/` 里对应 JSON 的 `review` 也已更新。

预览图里，红框是起草的区域，蓝线是登记里的掩膜。以后要改范围，就改 PNG，或者在 `boxes` 里加框、删框；改完要再确认一次。

| 镜头 | 掩膜 | 盖住什么 | 排除比例 | 来源 | 预览 |
|---|---|---|---|---|---|
| overtaking | `data/reference/overtaking_overlay_mask.png`（0-2 做的，原样保留） | 右上角 ADAC、纽北标志和比赛计时；右下角 B 站水印；开头约 0.7 s 的头像按钮、进度条、控件条 | 9.6% | Claude 于 0-2 逐帧补齐。起草工具独立找到了前两块，和原掩膜一致（起草的区域 97% 在原掩膜内）；开头那三块只出现不到 1 s，起草工具找不到 | `outputs/feasibility/overtaking_masked/mask_preview.jpg`（0-2），`outputs/overlay_masks/overtaking/preview.jpg` |
| single_lap | `data/reference/single_lap_overlay_mask.png`（起草）+ 登记里的 2 个框（Claude 看帧后补） | 左上角头像和"发现《F1》"音乐标签；右上角"还是那颗米 bilibili"水印；底边一条半透明的波形带（像 B 站的"高能进度条"）；右下角的小图标 | 4.7% | 起草工具找到前三块。波形带在 x 约 500–900 之间太淡，起草工具没找到，所以补了框 `[0, 1520, 920, 48]`；右下角小图标补了框 `[2800, 1536, 140, 32]` | `outputs/overlay_masks/single_lap/preview.jpg` |
| f1_start_crash | `data/reference/f1_start_crash_overlay_mask.png`（起草） | 左上角 F1 标志 | 0.8% | 起草工具。放大看过：标志在 x 120–273、y 83–123，全部在框 `[104, 0, 184, 137]` 内 | `outputs/overlay_masks/f1_start_crash/preview.jpg` |
| solberg_crash | 登记里的 2 个框，和 `real_shots.solberg_crash.overlay_boxes` 相同 | RTBF 台标、WRC 台标 | 2.1% | 2026-10-15 手工设定的框，以前没有正式确认过，这次一起确认。起草工具独立找到了同样两块：原框的 95% 被起草区域盖住，起草区域稍大一些，`[94, 94, 474, 180]` 对 `[100, 105, 470, 160]`。没有换成起草结果，这样以前的结果不变 | `outputs/overlay_masks/solberg_crash/preview.jpg` |

single_lap 的区间改为 0–2582（见结论 2），也已确认。

## 做了什么

**镜头登记**（`src/aerialrace/shots.py`、`configs/splits.yaml`）：
- 每个 `Shot` 新增 `segments` 和 `overlay`（`OverlayMask`）。
- `OverlayMask` 可以由 PNG（0 = 叠加物）、`boxes`、`polygons` 组成，三者取并集；`status` 只能是 `draft` 或 `confirmed`；PNG 尺寸不对会报错。
- `load_shots` 会检查：区间必须是整数、按顺序、不重叠；掩膜不能有未知的键，PNG 必须存在。
- 新函数：
  - `shot_segments(shot, n)`：区间按运行长度截断；没登记的视频算整段；
  - `segment_index`：每帧属于哪个区间；
  - `shot_mask(shot, size)`：掩膜数组；
  - `shot_setup(...)`：写进结果文件的区间和掩膜信息，包括状态和是否用上了。

**脚本：**
- `scripts/feasibility_check.py`：
  - 新增 `--shot NAME`；用 `--video` 给的视频如果是登记过的镜头，也会读它的掩膜和区间。
  - 有掩膜时默认用上，结果写到 `<镜头>_masked/`，和以前一样。`--mask PNG` 换成别的掩膜，`--no-mask` 不用掩膜。
  - `--no-mask` 而镜头有掩膜时，`registration.csv` 多两列 `overlay_tracked`、`overlay_inliers`，`summary.json` 多一项 `overlay_pull`，用来记叠加物把拟合拉偏了多少。
  - 每个区间从它的第一帧重新开始，参考帧和角点都重新来；有多个区间时，`registration.csv` 多一列 `segment`。
  - **行为变化：** `--video data/raw/overtaking.mp4` 现在默认加掩膜，结果写到 `overtaking_masked/`。
- `scripts/compare_registration.py`：
  - 镜头的掩膜用于 C1–C3 的配准和 SIFT 检查，`--no-mask` 关掉。
  - 每个区间单独跑一次，以区间的第一帧为参考，帧号和时间仍然按整段视频算。
  - 输出放在 `outputs/rq1/<镜头>[_seg<k>][_masked]/`：只有一个区间时没有 `_seg<k>`，有掩膜时加 `_masked`。
  - 视频从第 0 帧顺序解码，不跳读，因为录屏里跳读可能不准。
- `src/aerialrace/pipeline/real.py`，以及 `scripts/run_real_shot.py`、`scripts/eval_reinit.py`（这两个脚本只把区间和掩膜放进目标设置，改动很小）：
  - 每个区间的第一帧作为该区间的参考，阶段 A 从那里重新开始。
  - 碰到切点或区间外的帧，轨迹结束，丢失原因记为 `shot_cut`；监视器和重新捕获也从头开始。
  - 只有复核员在新区间里给的框（`init_frame` 或 `reinit_boxes`）才能恢复跟踪。这个框算一次重新框选。
  - 后端：
    - Kalman 加了 `cuts` 参数（`tracking/kalman.py`）。和 `breaks` 一样会断开，但切点之后连速度也不沿用；
    - local 参考里，跨切点的那一步作废，车长轨迹按区间分开平滑；
    - 停车候选的背景检查只用同一区间的帧。
  - 只有一个区间、从第 0 帧开始时，这些路径都不走，结果和以前完全一样（有测试）。

**起草工具**（`src/aerialrace/overlay_draft.py`、`scripts/draft_overlay_mask.py`）：
- **配对和配准：** 在每个区间里取成对的帧（a, b），间隔 0.2 s 和 1 s，每秒 8 对。用 SIFT + RANSAC 在缩小到 960 px 宽的副本上配准。
- **逐格比较：** 帧 b 切成 12 px 的格子，只看有纹理、而且画面在这里移动了至少 12 px 的格子。每个格子用归一化互相关和帧 a 比两次：
  - 原位比：和帧 a 同一位置比，对得上，说明这块在屏幕上没动，算"叠加物票"；
  - 补偿后比：和帧 a 里按相机运动算出的来源位置比，对得上，说明这块随场景一起动，算"场景票"。
  - 视差、运动的车、配错的帧两边都对不上，不投票。
  - 被叠加物带偏的配对（H 约等于 I）算出来的位移小于 12 px，也不投票。所以被叠加物拉偏的估计，不会被拿来当判断叠加物的证据。
- **按时间窗汇总：** 每 4 s 一个窗。某个窗里，至少 3 对投了叠加物票，而且叠加物票占这个格子所有票的 80% 以上，这个格子就是候选格。
- **定为草稿：** 候选格要在整段里叠加物票占 90% 以上，并且至少 3 个格子连在一起，才进入草稿；其余的作为"被否决的候选"写进 `draft.json`。
- **阈值怎么来的：**
  - 阈值是在 overtaking 上定的，它的掩膜 0-2 时逐帧看过；然后在其他录屏和没有叠加物的镜头上检查。
  - 最小位移原来设 6 px。这样在 woodland 末尾会把一块景物当成叠加物：那里相机几乎不动，场景又不是平面，单应差几个像素。所以改成 12 px。
- **输出：** `outputs/overlay_masks/<镜头>/` 下的 `draft_mask.png`、`draft.json`、`preview.jpg`。
- **写入登记：** `--install` 把草稿写到 `data/reference/<镜头>_overlay_mask.png/.json`，状态为 draft；那里已有掩膜时不覆盖，`--force` 才覆盖。`configs/splits.yaml` 的条目要手工改。

**测试：**
- `tests/test_shots.py`：区间和掩膜的解析与检查，项目登记表本身；
- `tests/test_overlay_draft.py`：合成平移视频。不透明和半透明的台标都能找到，而且只找到台标；没有台标时什么也不起草；相机不动时没有证据；配对不跨区间；
- `tests/test_real.py`：切点处轨迹结束、阶段 A 重新开始、后端不跨切点；只有一个区间时和不给区间完全相同；登记掩膜进了阶段 A；
- `tests/test_tracking.py`：Kalman 的 `cuts`。

## 检查

所有对比都用临时配置跑，`paths.outputs` 指向临时目录，没有覆盖 `outputs/` 里已有的结果。基线是改代码之前，用当时的代码跑的同一组命令。

### 没改的地方结果不变

| 运行 | 对比的文件 | 结果 |
|---|---|---|
| `feasibility_check.py`（shot01） | `registration.csv`、`drift_proxy.csv`、`homographies.npz` | 逐字节相同 |
| `feasibility_check.py --shot overtaking`（登记掩膜，对比基线 `--mask` 同一个 PNG） | 同上 | 逐字节相同 |
| `compare_registration.py --shot shot01` | `per_frame.csv`、`drift_eval.csv`、`homographies.npz` | 逐字节相同 |
| `run_real_shot.py --shot shot01` | 22 个结果文件（轨迹、tracker、events、stops、local、naive 等） | 逐字节相同；`front_end.npz` 里所有数组相同 |
| `run_real_shot.py --shot solberg_crash` | 同上 | 逐字节相同；`front_end.npz` 里所有数组相同 |

`summary.json` 只多了 `shot_setup`（RQ1 还多了 `segment`），其他值都相同（运行时间除外）。

### 加掩膜前后：录屏和台标镜头

用 `feasibility_check.py` 逐帧配准（KLT + RANSAC），阈值不变。"叠加物占内点"是不加掩膜时，落在掩膜区域里的内点占全部内点的比例。

| 镜头 | 掩膜排除 | 叠加物占内点（中位数 / 90% 分位） | 叠加物占内点多数的帧 | 这些帧估计的相机位移（不加 / 加，px/帧） | 内点率中位数（不加 / 加） | 无效帧（不加 / 加） |
|---|---|---|---|---|---|---|
| overtaking | 9.6% | 0.16 / 0.49 | 98 / 1148 | 5.2 / 41.8 | 0.467 / 0.466 | 808 / 870 |
| single_lap | 4.7% | 0.007 / 0.12 | 7 / 2582 | 3.1 / 95.3 | 0.515 / 0.582 | 2280 / 2234 |
| f1_start_crash | 0.8% | 0.007 / 0.015 | 0 / 416 | – | 0.952 / 0.957 | 0 / 0 |
| solberg_crash | 2.1% | 0.001 / 0.004 | 0 / 329 | – | 0.893 / 0.924 | 56 / 50 |

**怎么看这张表：**
- 叠加物的点在屏幕上不动，所以有两种作用。
  - **当离群点：** 拟合跟着场景走时，它们是离群点，把内点率压低。single_lap 加掩膜后内点率中位数从 0.515 升到 0.582，就是这个原因。
  - **把拟合拉向"没有运动"：** 场景的点配不上时（快速甩镜、模糊），叠加物的点占了多数，拟合就跟着它们，得到"相机没动"。表里第 4 列就是这些帧：不加掩膜时位移只有几个像素。
- 加了掩膜，这两种作用都没有了。
- **single_lap：** 用相邻帧核对过。这 7 帧里，有 6 帧的前后 3 帧不受叠加物影响，可以拿来比。加掩膜后的估计和相邻帧的相机运动只差 5.8 px（中位数），不加掩膜时差 31.5 px。
- **overtaking：** 配准本身很差（快速甩镜），加掩膜后这些帧仍多数无效，所以只能说估计不再是"没有运动"，不能说加掩膜后就对了。它的无效帧从 808 增加到 870，和 0-2 的复查一致：以前有些帧靠叠加物的点凑够了内点。
- **f1_start_crash、solberg_crash：** 叠加物很小，镜头里大部分区域的纹理足够，影响很小。

### 切点测试（shot01 人为切成两段）

用临时的镜头登记，把 shot01 改成两个区间，0–250 和 262–556，第 251–261 帧不属于任何区间。第二段第 262 帧给一个复核员框。

- **`compare_registration.py`：**
  - 得到 `shot01_seg0/` 和 `shot01_seg1/` 两组输出。
  - 第一段的单应和逐帧数值，与基线第 0–250 帧完全相同。
  - 第二段从第 262 帧开始：H = I，关键帧从 262 起，评估帧从 274 起。
- **`feasibility_check.py`：** 第 251–262 帧没有帧对。第一段的逐帧结果和基线完全相同。
- **`run_real_shot.py`：**
  - 轨迹在第 251 帧结束，丢失原因 `shot_cut`；第 262 帧的复核员框恢复跟踪，直到第 346 帧车开出画面。
  - 14 条轨迹（frame 0 的 C0–C3、local 的 C0–C2，guarded 和 naive 各一组）的 Kalman 段都不跨切点。第 251–261 帧没有状态；`H_C1` 在这几帧是 NaN，第 262 帧是 I。
  - 第 240 帧以前，frame 0 的滤波位置和基线完全相同。
  - local 的车长轨迹按区间分开平滑后，第 0–250 帧的车长和基线相差不超过 0.4%，速度相差不超过 0.02 车长/s（速度中位数 8.1 车长/s）。这正是切点之后的信息不再传回切点之前的结果。

### 起草工具在 10 段镜头上的表现

"有证据的格子"：格子在某个时间窗里至少有 3 对投票。

| 镜头 | 有证据的格子 | 起草结果 |
|---|---|---|
| overtaking | 27% | 标志和计时、水印（和 0-2 的掩膜一致） |
| single_lap | 100% | 头像和音乐标签、水印、底边波形带（左段） |
| f1_start_crash | 100% | F1 标志 |
| solberg_crash | 100% | RTBF、WRC 台标（和手设的框一致） |
| shot01 | 12% | 无 |
| hua3 | 95% | 无 |
| bend_race | 0% | 无（镜头几乎不动，没有证据） |
| truck | 94% | 无 |
| topdown | 59% | 无 |
| woodland | 34% | 无 |

没有在测试镜头（hua2、track_parking、karting）上跑。0-2 已经看过四角，它们没有叠加物；在测试镜头上跑也算一次筛查，要记进 `data/test_runs.csv`。

## 限制

- **短暂出现的叠加物找不到。** 例如录屏开头不到 1 s 的播放器界面，要人看第一帧和最后几帧。overtaking 开头的三块在 0-2 里手工补过，这次保留。
- **几乎不动的镜头没有证据**，比如 bend_race。好在这种镜头里，"没有运动"本来就接近事实，叠加物把拟合拉偏得也少。
- **起草出来的都是矩形框。** 半透明、很淡的部分可能漏掉，比如 single_lap 的底边波形带。
- **一次运行有多个区间时，`run_real_shot.py` 的有些图还没跟上。**
  - `trajectory_frame0.png` 只画在第 0 帧上，后面区间的轨迹是该区间第一帧的坐标，位置画不对；
  - 丢失标记把 `shot_cut` 写成 "CSRT failed"。
  - 现在 13 段都只有一个区间，没有影响。另一个会话（D-2）在改这个脚本，这次没动它的图。以后真有多段镜头时再改。
- **区间外的帧在 `stage_c.registration_valid` 里算"有效"。** 那里没有测量，所以不影响结果，只是 `invalid_fractions` 的分母里多了几帧。
- **`eval_reinit.py` 读区间和掩膜后没有重跑。** 它调的是 shot01 和 solberg_crash，两段都是一个区间；solberg 的登记掩膜就是原来的 `overlay_boxes`，所以结果不会变。

## 复现命令

起草（在默认的 `outputs/overlay_masks/` 下）：

```bash
.venv/bin/python scripts/draft_overlay_mask.py --shot overtaking single_lap f1_start_crash solberg_crash shot01 hua3 bend_race truck topdown woodland
```

把草稿写进 `data/reference/`（已有的不覆盖）：

```bash
.venv/bin/python scripts/draft_overlay_mask.py --shot single_lap f1_start_crash --install
```

加掩膜和不加掩膜的可行性检查：

```bash
.venv/bin/python scripts/feasibility_check.py --shot overtaking --no-video
```

```bash
.venv/bin/python scripts/feasibility_check.py --shot overtaking --no-mask --no-video
```

带掩膜的 RQ1 代理：

```bash
.venv/bin/python scripts/compare_registration.py --shot overtaking --no-video
```
