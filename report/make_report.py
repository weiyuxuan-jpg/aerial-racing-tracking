# ruff: noqa: E501
"""Build the EECE 5639 final report PDF (IEEE two-column, 11 pt Times New Roman, at most 8 pages).

    .venv/bin/python report/make_report_figures.py
    uv run --offline --frozen --with reportlab python report/make_report.py

Writes outputs/report/EECE5639_Final_Report_Wei_Tong.pdf. The tables are read from the result
files in outputs/ at build time, so they cannot drift from the reported runs; the numbers in the
running text were copied from the same files (docs/results_index.md lists the command for each).
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout import COL, Spacer, Story, abstract, author, build, title  # noqa: E402
from layout import Paragraph as P  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.platypus import FrameBreak, NextPageTemplate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = OUT / "report" / "figures"
PDF = OUT / "report" / "EECE5639_Final_Report_Wei_Tong.pdf"
REPO = "https://github.com/weiyuxuan-jpg/aerial-racing-tracking"


def H(a: str, b: str, sym: str = "Ĥ") -> str:
    return f"<i>{sym}</i><sub><i>{a}</i>←<i>{b}</i></sub>"


def f(x: float, nd: int = 2) -> str:
    return "–" if pd.isna(x) else f"{x:.{nd}f}"


def ci(s: str) -> tuple[float, float]:
    lo, hi = ast.literal_eval(s)
    return lo, hi


# ---------------------------------------------------------------------------------------- tables
def table_data() -> list[list[str]]:
    rq1 = pd.read_csv(OUT / "rq1_real" / "shots.csv")
    kf = rq1[rq1.condition == "C2"].set_index("shot").keyframes
    rows = [["Shot", "Stratum", "Role", "Length", "Venue", "RQ1 kf."]]
    for shot, strat, role, length, venue in (
        ("shot01", "full-size", "dev", "23.2 s", "IMS"),
        ("hua3", "full-size", "dev", "24.1 s", "IMS"),
        ("bend_race", "full-size", "dev", "27.5 s", "IMS"),
        ("hua2", "full-size", "test*", "46.4 s", "IMS"),
        ("track_parking", "full-size", "test", "35.0 s", "unseen"),
        ("karting", "kart", "test", "36.3 s", "unseen"),
    ):
        rows.append([shot.replace("_", "_"), strat, role, length, venue, str(int(kf[shot]))])
    return rows


def table_rq1() -> list[list[str]]:
    d = pd.read_csv(OUT / "rq1_real" / "shots.csv")
    rows = [["Shot (role)", "C0", "C1", "C2", "C3", "Floor <i>G</i>"]]
    for shot in ("shot01", "hua3", "bend_race", "hua2", "track_parking", "karting"):
        r = d[d.shot == shot].set_index("condition")
        role = r.role.iloc[0]
        c3 = f(r.loc["C3", "median_px"]) if r.loc["C3", "keyframes"] else "–"
        if r.loc["C3", "keyframes"] and r.loc["C3", "keyframes"] < r.loc["C2", "keyframes"]:
            c3 += f" ({int(r.loc['C3', 'keyframes'])})"
        rows.append([f"{shot} ({role})", f(r.loc["C0", "median_px"], 1), f(r.loc["C1", "median_px"]),
                     f(r.loc["C2", "median_px"]), c3, f(r.loc["C2", "floor_px_median"])])  # fmt: skip
    s = pd.read_csv(OUT / "rq1_real" / "strata.csv")
    for (strat, role), g in s.groupby(["stratum", "role"], sort=False):
        g = g.set_index("condition")
        col = "median_px" if "median_px" in g.columns else g.columns[-1]
        name = {"full_size": "full-size", "kart": "kart"}[strat]
        rows.append([f"<i>{name} {role}</i>", f(g.loc["C0", col], 1), f(g.loc["C1", col]),
                     f(g.loc["C2", col]), f(g.loc["C3", col]), ""])  # fmt: skip
    return rows


def table_rq3() -> list[list[str]]:
    p = pd.read_csv(OUT / "rq3" / "pooled.csv")
    p = p[(p.rule == "proposal") & (p.source == "M-auto") & (p.trajectory == "smoothed")]
    rows = [["Cond.", "Stops", "TP", "FP", "Precision", "Recall [95 % CI]", "Onset"]]
    for _, r in p.iterrows():
        lo, hi = ci(r.recall_ci)
        rows.append([r.condition, str(int(r.stops)), str(int(r.tp)), str(int(r.fp)), f(r.precision),
                     f"{r.recall:.2f} [{lo:.2f}, {hi:.2f}]",
                     "–" if pd.isna(r.onset_mean_abs_s) else f"{r.onset_mean_abs_s:.3f} s"])  # fmt: skip
    return rows


def table_rq4() -> list[list[str]]:
    b = pd.read_csv(OUT / "rq4" / "breakpoints.csv")
    b = b[b.stage.str.startswith("A ")]
    lv = pd.read_csv(OUT / "rq4" / "levels.csv")
    levels = lv.groupby("factor").level_label.apply(
        lambda s: ", ".join(dict.fromkeys(s.astype(str)))
    )
    name = {"noise_sigma": "Noise <i>σ</i>", "blur_px": "Blur (px)", "zoom_rate": "Zoom (1/s)",
            "jitter_scale": "Jitter (×)", "rotation_deg_s": "Roll (°/s)", "occlusion_s": "Occlusion (s)",
            "rival_offset_m": "Look-alike (m)"}  # fmt: skip
    rows = [["Factor", "Levels", "C1", "C2", "C3"]]
    for fac in name:
        g = b[b.factor == fac].set_index("condition").breaks_at

        def v(c: str, g=g) -> str:
            x = g.get(c)
            return "–" if x is None or pd.isna(x) else f"{x:g}"

        rows.append([name[fac], levels[fac], v("C1"), v("C2"), v("C3")])
    return rows


# ---------------------------------------------------------------------------------------- text
def front(s: Story) -> None:
    s.items.append(
        P(
            "Tracking Race Cars from a Moving Aerial Camera:<br/>Camera-Motion Compensation for "
            "Trajectories and Stops",
            title,
        )  # fmt: skip
    )
    s.items.append(Spacer(1, 8))
    s.items.append(P("Yuxuan Wei and Tong Xiaoxing", author))
    s.items.append(
        P(
            "<i>Department of Electrical and Computer Engineering, Northeastern University, Boston, "
            "MA, USA</i>",
            author,
        )  # fmt: skip
    )
    s.items.append(P("<i>EECE 5639 Computer Vision, Fall 2026 — Final Project Report</i>", author))
    s.items.append(FrameBreak())
    s.items.append(NextPageTemplate("later"))


ABSTRACT = (
    "<i>Abstract</i>—In an aerial follow shot the camera pans and zooms with the car, so a car's "
    "motion in image coordinates mixes its own motion with the camera's: a stopped car can appear "
    "to move, and a moving car can appear to stop. We built an offline pipeline that registers "
    "every frame to one reference frame of the ground with homographies from background corners "
    "(Shi–Tomasi, KLT, RANSAC), tracks one car with CSRT and a Kalman smoother, and flags "
    "stop candidates for a reviewer. We compare four conditions: no compensation (C0), "
    "frame-to-frame chaining (C1), keyframe chaining (C2) and direct anchoring to the "
    "reference (C3). The data are synthetic follow shots with exact ground truth and six real "
    "aerial shots (three for development, three held out as tests), whose ground truth was "
    "drafted and reviewed with an AI assistant. On a synthetic 30 s shot, frame-to-frame "
    "chaining drifts to 13.9 px while keyframe chaining stays at 0.11 px, and C2 beats C1 on all "
    "six real shots. Compensation reduces the target car's median position error on full-size "
    "moving-camera shots from 2.2–3.1 to 0.29–0.36 car sizes, and raises stops found on 40 "
    "synthetic test shots from 0/44 to 44/44, with no false alarm. Registration, not the "
    "stop rule, is the first stage to break under noise, blur and zoom, and the C2 residual "
    "flags registration failures (AUC 0.90 on synthetic data, 0.95 on nine real failures). Real "
    "stop metrics remain open: the test shots contain no scorable target-car stop."
)


def introduction(s: Story) -> None:
    s.section("Introduction")
    s.p(
        "Aerial footage from helicopters and drones is often the first view of an incident on a "
        "race track, and computer vision already supports race control as a filter in front of "
        "human judgement: the FIA screens track-limit reports with a vision layer that reduced "
        "about 800 potential cases to about 50 for officials to review [2], [3]. A car that stops "
        "on track after a crash or a failure is a safety-relevant event. A tool that turns an "
        "aerial shot into the trajectory of a target car in track coordinates, plus a short list "
        "of time-stamped stop candidates with evidence, would let a reviewer check minutes of "
        "footage in seconds. The system proposes and a person decides: it makes no penalty "
        "decision and raises no alarm."
    )
    note = s.footnote(
        f" Code, configurations, annotations and project records: <a href='{REPO}'>{REPO}</a>. "
        "The recorded presentation and an unedited live demo of the pipeline are in the "
        "supporting zip file."
    )
    s.p(
        "The obstacle is the camera. In a follow shot the camera pans, zooms and drifts with the "
        "car, so anything measured in image coordinates mixes the car's motion with the camera's "
        "(Fig. 1). Our central idea is to estimate the camera motion from the background, "
        "register every frame to one fixed reference frame of the ground, and only then measure "
        f"the car's trajectory, speed and stops.{note} The project asks how much this "
        "compensation helps, which way of chaining the registration should be used, and where the "
        "approach fails.",
        notes=(note,),
    )
    s.figure(
        FIG / "fig_trajectory.png",
        1,
        "shot01 (Indianapolis Motor Speedway infield): the target car's smoothed trajectory drawn "
        "on frame 0. Without compensation (C0, black) the car seems to cross the grass; with "
        "keyframe chaining (C2, red) it follows the track. Dots every 2 s; the car leaves the view "
        "at 14.4 s.",
    )
    s.p("The problem is hard for five reasons.", indent=True)
    s.bullet(
        "<i>The camera moves with the car.</i> A car at racing speed can sit almost still in the "
        "frame, and a parked car seems to drive during a pan, so image speed hides real stops and "
        "creates false ones. Zoom changes the pixel scale within one shot."
    )
    s.bullet(
        "<i>The background must be estimated while the most salient object moves</i> [1, §9.2.1]; "
        "here that object is the car we track."
    )
    s.bullet(
        "<i>Chained registration drifts</i> [1, §8.2.4], and stands, light poles and trees violate "
        "the planar model (parallax). Overlays, blur and fast pans corrupt correspondences."
    )
    s.bullet(
        "<i>Targets are small and look alike:</i> about 45–110 px long in 4K frames, often in a pack of "
        "similar cars, and hidden by bridges and trees."
    )
    s.bullet("<i>Real video has no ground truth,</i> and real stops of the target car are rare.")
    s.p(
        "Related work covers parts of this problem. Video stabilisation estimates camera paths for "
        "visual smoothness rather than for measurement [12], and mosaicing chains and anchors "
        "homographies as we do [1, §8.2]. Sports-field registration maps broadcast frames to a "
        "known field template [13]; race tracks have no standard template, so we register to a "
        "frame of the same shot. Drone benchmarks such as VisDrone [14] and UAVDT [15] score "
        "detection and tracking in image coordinates, and multi-object trackers such as ByteTrack "
        "[16] associate boxes there as well. Our contribution is a measured comparison of "
        "registration strategies for <i>measurement</i>: every condition is scored against the same "
        "ground truth, built without our registration, with trajectories and stop detection as the downstream tasks."
    )
    s.p(
        "Three groups benefit. Race officials and marshals get stop candidates with clips and "
        "speed curves instead of raw video; teams and broadcasters get trajectories in track "
        "coordinates for post-race analysis; and vision engineers get a measured account of how "
        "fast each registration strategy drifts and when internal signals warn of failure. We "
        "chose the project because it exercises the core of the course (corners, optical flow, "
        "RANSAC, homographies, mosaics and Kalman filtering) [21] on a real problem. It is not an "
        "extension of an earlier project."
    )


def objectives(s: Story) -> None:
    s.section("Objectives and Scope")
    s.subsection("Objective and research questions")
    s.p(
        "Given one continuous aerial shot and a box around one target car in its first frame, the "
        "objective is to output (i) a homography "
        f"{H('r', 't')} from every valid frame <i>t</i> to the reference frame <i>r</i>, with "
        "quality flags; (ii) the car's trajectory and speed in the reference frame; and (iii) stop "
        "candidates, i.e. segments in which a moving car stays below a fraction of its preceding "
        "speed for a minimum time. Four research questions structure the study. "
        "<b>RQ1:</b> how accurately is camera motion estimated, and how fast does the error grow "
        "under C1, C2 and C3? <b>RQ2:</b> how much does compensation reduce position and speed "
        "error compared with C0? <b>RQ3:</b> how does it change precision, recall and onset error "
        "of stop candidates? <b>RQ4:</b> under which conditions does the pipeline fail, and do "
        "internal signals predict it? Our hypotheses were: H1, without compensation follow shots "
        "hide true stops; H2, C1 drifts, C2 drifts more slowly, and only C3 bounds the error; H3, "
        "failures concentrate in zoom, blur and low texture."
    )
    s.subsection("Levels")
    s.head("<b>Level 1 (primer, done).</b>")
    s.bullet("Stages A–D run end to end on synthetic shots for C0–C3 from one configuration and one "
             "command.")  # fmt: skip
    s.bullet("Feasibility: six real continuous shots of at least 20 s pass the registration check.")
    s.bullet("The annotation protocol is fixed, and shot01 is fully annotated.")
    s.head("<b>Level 2 (main milestone, done).</b>")
    s.bullet(
        "RQ1 on all six real shots against annotated landmarks, with the annotation error floor."
    )
    s.bullet("RQ2 against tyre-contact points, separating registration error from tracking error, "
             "and a comparison of ground-point proxies.")  # fmt: skip
    s.bullet("RQ3 on synthetic data (real stops as cases), and RQ4 difficulty sweeps with a "
             "failure taxonomy and warning signals.")  # fmt: skip
    s.head("<b>Level 3 (extensions, partly done; Section V).</b>")
    s.bullet("Automatic re-acquisition of a lost target, and a fine-tuned learned detector.")
    s.bullet("Mosaic anchoring with global alignment, metric speeds and multi-car tracking.")
    s.subsection("Assumptions")
    s.p(
        "(i) The visible track surface is locally planar, so two views of it are related by a "
        "3×3 homography [1, Eq. 2.71], [11]; parallax from raised objects is measured as a failure "
        "condition, not modelled. (ii) Lens distortion is negligible. (iii) Analysis stays within "
        "one continuous shot. (iv) One target car per run, processed offline. (v) Broadcast "
        "overlays are fixed on screen and masked. (vi) The car's ground point is approximated by "
        "its box centre, and distances are in reference-frame pixels or car sizes, because no "
        "shot is metrically calibrated."
    )
    s.subsection("Out of scope")
    s.p(
        "Why a car stopped, penalties and live alerts; camera cuts and first-person chase footage; "
        "shots shorter than 20 s; anything about spectators, whose faces are blurred in any "
        "published frame. Multi-car tracking and metric speeds are Level 3 extensions."
    )


def results(s: Story) -> None:
    s.section("Results and Discussion")
    s.subsection("RQ1: registration")
    s.p(
        "On synthetic shots the error of every condition is known exactly (Fig. 2). In a steady "
        "follow shot, each frame-to-frame step is off by only 0.024 px (median), yet C1 "
        "accumulates 13.9 px after 30 s, while C2 and C3 stay at 0.11 px. In a rough follow shot "
        "with strong jitter and blur, C1 reaches 30.7 px and even C2 drifts to 19.9 px, because "
        "its keyframe links themselves become noisy; C3 covers only 20 % of that shot."
    )
    s.figure(
        FIG / "fig_drift_synthetic.png",
        2,
        "RQ1 on synthetic 30 s follow shots (1080p): corner error against the exact homography. "
        "C1 accumulates step errors; C2 and C3 stay sub-pixel in (a). C3 is shown only where the "
        "frame can be anchored.",
    )
    s.table(
        "II",
        "RQ1 on real shots: median landmark transfer error (px of R)",
        table_rq1(),
        [62, 32, 30, 30, 44, 37],
        note="Evaluation landmarks only. C3 is scored on anchored keyframes (count in brackets "
        "where fewer). Floor <i>G</i>: error of the ground-truth homography itself. Italic rows: "
        "medians per stratum and role. *hua2 is a test shot at the development venue.",
        align=["l", "r", "r", "r", "r", "r"],
    )
    s.p(
        "Table II and Fig. 3 give the real-footage results. C2 beats C1 on all six shots, and C3 is "
        "best or tied wherever it can anchor, which supports H2. On the full-size test shots the "
        "median error is 19.9 px for C1, 3.09 px for C2 and 0.84 px for C3, against an annotation "
        "floor of 0.2–0.5 px. Fig. 3 shows why: C1's error grows with every frame, C2's grows "
        "with every keyframe, and C3 stays flat but loses coverage once the camera has moved away "
        "from the reference view (7 of 12 keyframes on track_parking, 6 of 18 on karting). The "
        "surprise is hua2, a near-static hover: there the camera barely moves, so C0 is only "
        "9.3 px off, but C1 still drifts to 26.7 px. Chaining when it is not needed hurts. On the "
        "real shots with camera motion C2 stays at 1–6 px, far above its synthetic sub-pixel "
        "level. The synthetic world is exactly planar, so we attribute the gap to non-planar "
        "ground and parallax, but we did not test this directly."
    )
    s.figure(
        FIG / "fig_drift_real.png",
        3,
        "RQ1 on the two real test shots with camera motion: landmark transfer error per "
        "keyframe. Dotted grey: error "
        "floor of the ground truth. C3 ends where the view no longer overlaps the reference.",
    )
    s.subsection("RQ2: position and speed")
    s.p(
        "Fig. 4 shows the target car's median position error against the tyre-contact ground "
        "truth. On the three full-size shots with camera motion (shot01, hua3, track_parking), "
        "compensation lowers it from 2.17, 3.12 and 2.63 car sizes (C0) to 0.36, 0.29 and 0.34 "
        "(C2). On the near-static hua2 even C0 is good (0.22), and C2 still improves it to 0.08. "
        "The kart shot improves from 0.75 to 0.37. The median speed error on shot01 falls from "
        "10.7 to 1.9 px/s (C0 to C2)."
    )
    s.figure(
        FIG / "fig_position_real.png",
        4,
        "RQ2 on real shots: median position error of the tracked car (RTS-smoothed) against "
        "tyre-contact ground truth, log scale. *hua2 is a test shot at the development venue. "
        "bend_race has no tyre points.",
    )
    s.p(
        "Most of the error that remains under C2 is not registration error. Mapping the "
        "<i>annotated</i> ground point through the estimated homographies (M-GT) gives 0.66 px on "
        "shot01 and 0.47 px on track_parking under C2, whereas the full pipeline (M-auto) is "
        "13.1 px and 4.3 px off. The rest comes from the tracker's box and from using the box "
        "centre as the ground point. Synthetic data, which have a metric scale, agree: over five "
        "test realisations the median position error is 58.8 m for C0, 0.65 m for C1, 0.40 m for "
        "C2 and 0.51 m for C3 (on its 27 % coverage), while M-GT under C2 is only 0.02 m. Among "
        "ground-point proxies, the box bottom-centre was clearly worst on synthetic data (its "
        "offset changes with the car's heading, giving 5 times the C2 position error of the box "
        "centre); a lower-centre point was slightly better than the box centre, but on real "
        "keyframes the two differ by only 0.015 car sizes, so we kept the box centre."
    )
    s.subsection("RQ3: stop candidates", need=125)
    s.table(
        "III",
        "RQ3 on 40 synthetic test shots (44 stops, 36 decoys)",
        table_rq3(),
        [27, 27, 18, 18, 40, 66, 36],
        note="Tracker measurements (M-auto), RTS-smoothed, rule α = 0.1, β = 0.3, "
        "<i>T</i><sub>d</sub> = 1 s. Onset: mean absolute onset error of matched stops. C3 is "
        "scored only inside anchored segments (41 stops excluded).",
        align=["l", "r", "r", "r", "r", "r", "r"],
    )
    s.p(
        "Table III confirms H1. Without compensation no stop is found at all: in a follow shot the "
        "camera stops with the car, so in image coordinates the car's speed is mostly camera "
        "jitter and never stays low for <i>T</i><sub>d</sub> (Fig. 5). With C1 or "
        "C2 all 44 stops are found with no false alarm, including the 36 decoys (brief stops, "
        "crawls and slow corners), and the mean onset error is 0.03 s on the smoothed trajectory "
        "(0.11 s with the causal filter). C3 can score only the 3 stops inside anchored segments. "
        "On real footage the rule could not be scored: the full-size test shots hold no scorable "
        "target-car stop and the kart shot none either, below the 10 we required before "
        "reporting real precision and recall. On hua2, 21 stops belong to other cars queueing in "
        "the pit lane, and the target itself waits in that queue for its first 21 s. We therefore report real stops as cases: in a rally clip, a car's off-track "
        "stop is found under C1 and C2 and missed under C0, as on synthetic data."
    )
    s.figure(
        FIG / "fig_stop_example.png",
        5,
        "RQ3 on one synthetic test shot (camera family, seed 0): speed of the tracked car in the "
        "reference frame, divided by each curve's median because the rule uses only ratios. "
        "Grey: slow intervals. The brief stop is shorter than <i>T</i><sub>d</sub> = 1 s and is "
        "not a stop by definition; C2 flags only the true stop, C0 flags nothing.",
    )
    s.subsection("RQ4: failures and warning signals", need=150)
    s.table(
        "IV",
        "RQ4 break points in single-factor synthetic sweeps",
        table_rq4(),
        [50, 82, 30, 30, 30],
        note="First level at which registration fails (position RMSE of the annotated ground point "
        "above 0.25 m); – means it never failed in the tested range. Two test seeds per level.",
        align=["l", "l", "r", "r", "r"],
    )
    s.p(
        "Table IV lists where each condition breaks. C1 fails much earlier than C2 (noise σ 12 vs "
        "32, blur 24 vs 40 px, zoom 0.05/s vs 0.2/s), and C3 never failed in the tested range. "
        "Under C1 and C2 the stop rule kept F1 = 1.0 in every sweep, so it never failed first: "
        "where anything broke, registration or the trajectory broke before it. On real shots the "
        "taxonomy supports H3 only in part. All 9 failures on the full-size test shots are "
        "registration failures on track_parking, a shot tagged with pans, and all 7 on the kart "
        "shot fall on a shot tagged with zoom and parallax; the tags are per shot, and no core "
        "shot is tagged with blur or low texture, so those factors could not be tested on real "
        "footage. On the development shots, 2 of 4 failures are registration, 1 tracking and 1 "
        "ground point."
    )
    s.figure(
        FIG / "fig_auc.png",
        6,
        "RQ4: AUC with which each internal signal ranks registration failures. Synthetic: frames "
        "with C2 corner error above 10 px (3,809 of 41,760). Real: full-size test keyframes with "
        "C2 landmark error above 0.1 car sizes (9 of 35, all from one shot).",
    )
    s.p(
        "Can failures be seen in advance? Fig. 6 compares the internal signals. The C2 residual "
        "ranks registration failures with an AUC of 0.90 on synthetic data and 0.95 on the "
        "full-size test shots. The C2 keyframe correction is close behind on synthetic data "
        "(0.88) but weaker on real footage (0.79), where the CSRT failure flag comes second "
        "(0.87). The binary registration quality flags carry no information (AUC 0.5), and the "
        "C2 outlier count reverses on real footage (0.06): RANSAC fits the failed real keyframes "
        "with few outliers, so a clean fit is not a correct one. On the kart shot no signal "
        "exceeds 0.67. With 9 failures from one shot, the real AUC is directional "
        "evidence only."
    )
    s.subsection("Limitations")
    s.bullet(
        "The real ground truth (landmarks, tyre points, target boxes and stops) was drafted and "
        "reviewed by an AI assistant. A person checked only shot01's landmarks and tyre points "
        "and the stop candidates, the blind re-measurement covered 10 % of the landmarks, and "
        "the tyre points on three shots are estimates."
    )
    s.bullet(
        "There are few test shots: two full-size (one at the development venue) and one kart. "
        "Test shots were evaluated many times and every run is logged. Parameters were changed "
        "only on development evidence, but one bound (the direct-fit RMS limit, 2.0 → 2.5 px) "
        "was changed after early test runs had been seen. RQ2 rests on 2–7 annotated keyframes "
        "per moving-camera shot."
    )
    s.bullet("No real stop could be scored, so RQ3's main result is synthetic.")
    s.bullet(
        "There is no metric calibration: real distances are in reference pixels and car sizes."
    )
    s.bullet("The ground is modelled as a plane; parallax is measured, not modelled.")


def level3(s: Story) -> None:
    s.section("Extra Credit Component: Level 3")
    s.p(
        "Level 3 targeted the manual effort that remains after Level 2: re-initialising a lost "
        "target. We built and evaluated the parts below; mosaic anchoring and metric speeds were "
        "not done."
    )
    s.subsection("Automatic re-acquisition")
    s.p(
        "After a loss, candidates are searched around the position predicted through the "
        "homographies: template matches (normalised cross-correlation ≥ 0.6) to the last good "
        "patch, and blobs from motion-compensated frame differencing. Each candidate gets a short "
        "CSRT probe, which must move at least 1.5 car sizes/s on 3 of 4 frames, with at least 20 % "
        "of its box in the target's colours against a surrounding ring, before the track resumes. "
        "The cost is the number of interventions of a simulated reviewer. On synthetic shots "
        "where the car passes under a bridge, interventions fell from 9 to 0 on seeds 2–4 and "
        "from 7 to 0 on seeds 0–1, and no shot got worse; seeds 0–1 informed the thresholds and "
        "seed 2 one size limit, so this is not a clean held-out result. On a rally clip with heavy occlusion they fell from 9 to 7 with the new monitor "
        "checks and to 5 with re-acquisition, but those thresholds were fitted on that clip, and "
        "without review 13 of 35 boxes were wrong, so the gain on real footage is not "
        "established. The step is enabled in the pipeline; on the six core shots it never had "
        "to fire."
    )
    s.subsection("Learned detector")
    s.p(
        "We evaluated official COCO-trained YOLOX-S and YOLOX-L [17] on 4K aerial frames in "
        "640 px tiles (class car, score ≥ 0.3, IoU ≥ 0.5) against reviewed boxes. On shot01, "
        "YOLOX-L reached precision 0.14 and recall 0.33 (YOLOX-S: 0.20 and 0.20), and recall on "
        "the rally clip was 0.19: top-down cars do not look like COCO cars. Most false boxes were "
        "parked and road cars; keeping only boxes inside a hand-drawn race-area polygon raised "
        "precision to 0.81 at the same recall (F1 0.20 → 0.47), which filters boxes rather than "
        "improving the detector. Fine-tuning (frozen backbone, 500 iterations) on two "
        "reviewed videos, holding out one video per fold, raised recall on one video from 0.05 to "
        "0.54 but lowered it on the other from 0.88 to 0.63 (YOLOX-S) and from 0.98 to 0.52 "
        "(YOLOX-L): no consistent gain. A longer multi-view fine-tune with rotation augmentation "
        "beat the official model's AP on six held-out videos (one a truck race), and a tile-merge rule that drops boxes contained in larger ones "
        "raised F1 on all nine evaluation rows (by 0.01–0.12). Because the results were mixed, the "
        "detector was not wired into tracking, and the planned comparison of learned and "
        "motion-based re-detection was not run."
    )
    s.subsection("Multi-car association and region segmentation")
    s.p(
        "A ByteTrack-style tracker [16] associates moving-object candidates (no detector) in the "
        "reference frame. With no ground truth for every car it has no MOTA or IDF1; against "
        "single-target runs it covers shot01's target on 304 of 346 frames (88 %) with one "
        "identity switch, but two other reference cars on only 47 % and 0 % of their frames. To tag boxes as track, pit or parking, we "
        "trained a segmentation head on the YOLOX-S backbone with 38 reviewed masks from six "
        "videos. Leaving one video out, the mean IoU was 0.13–0.45 (0.28–0.41 on the three videos "
        "from venues not seen in training) and the pit-lane IoU at most 0.06, so it is not usable "
        "yet."
    )


def conclusion(s: Story) -> None:
    s.section("Conclusion and Future Work")
    s.p(
        "Registering every frame to a fixed reference frame of the ground turns aerial follow "
        "shots into measurable trajectories. How the registration is chained matters as much as "
        "whether it is done: frame-to-frame chaining drifts even when each step is accurate, and "
        "can be worse than no compensation on a near-static camera, while keyframe "
        "chaining keeps the median error between 0.25 and 6 px on every real shot, and anchoring "
        "is best or tied wherever the view still overlaps the reference. Compensation cut the target car's "
        "position error from 2–3 car sizes to about a third of one, and was the difference "
        "between finding none and all of the synthetic stops. In the synthetic sweeps "
        "registration is the stage that breaks first, and its own residual warns of it."
    )
    s.p(
        "Next, we will (i) re-annotate a random sample of keyframes by hand to put an error bar on "
        "the AI-reviewed ground truth; (ii) collect footage with at least ten real target-car "
        "stops to score RQ3 on real data; (iii) anchor to a stitched mosaic of the track to extend "
        "C3's coverage; (iv) calibrate shots with known track dimensions to report speeds in m/s; "
        "and (v) feed a race-tuned detector into re-acquisition and compare it with the "
        "motion-based re-detector, as planned for Level 3."
    )


def acknowledgment(s: Story) -> None:
    s.section("Acknowledgment", numbered=False)
    s.p(
        "Claude (Anthropic) was used under Yuxuan Wei's direction for code, for drafting and "
        "reviewing the real-data annotations, and for drafting the figures, slides and this "
        "report; every number comes from a logged run in the project repository. Footage: Pexels "
        "License, and online clips whose authors allow their use."
    )


REFS = [
    "R. Szeliski, <i>Computer Vision: Algorithms and Applications</i>, 2nd ed. Springer, 2022.",
    "FIA, “FIA Insights – Computer Vision,” Nov. 23, 2023. [Online]. Available: "
    "https://www.fia.com/news/fia-insights-computer-vision",
    "FIA, “15 years of FIA and Catapult: How RaceWatch is powering the future of motor sport,” "
    "Apr. 30, 2025.",
    "M. A. Fischler and R. C. Bolles, “Random sample consensus: A paradigm for model fitting with "
    "applications to image analysis and automated cartography,” <i>Commun. ACM</i>, vol. 24, no. 6, "
    "pp. 381–395, 1981.",
    "J. Shi and C. Tomasi, “Good features to track,” in <i>Proc. IEEE CVPR</i>, 1994, pp. 593–600.",
    "B. D. Lucas and T. Kanade, “An iterative image registration technique with an application to "
    "stereo vision,” in <i>Proc. IJCAI</i>, 1981, pp. 674–679.",
    "J.-Y. Bouguet, “Pyramidal implementation of the affine Lucas Kanade feature tracker,” Intel "
    "Corp., 2001.",
    "A. Lukežič, T. Vojíř, L. Čehovin Zajc, J. Matas, and M. Kristan, “Discriminative correlation "
    "filter with channel and spatial reliability,” in <i>Proc. IEEE CVPR</i>, 2017, pp. 6309–6318.",
    "R. E. Kalman, “A new approach to linear filtering and prediction problems,” <i>J. Basic Eng.</i>, "
    "vol. 82, no. 1, pp. 35–45, 1960.",
    "H. E. Rauch, F. Tung, and C. T. Striebel, “Maximum likelihood estimates of linear dynamic "
    "systems,” <i>AIAA J.</i>, vol. 3, no. 8, pp. 1445–1450, 1965.",
    "R. Hartley and A. Zisserman, <i>Multiple View Geometry in Computer Vision</i>, 2nd ed. "
    "Cambridge Univ. Press, 2004.",
    "M. Grundmann, V. Kwatra, and I. Essa, “Auto-directed video stabilization with robust L1 "
    "optimal camera paths,” in <i>Proc. IEEE CVPR</i>, 2011, pp. 225–232.",
    "N. Homayounfar, S. Fidler, and R. Urtasun, “Sports field localization via deep structured "
    "models,” in <i>Proc. IEEE CVPR</i>, 2017, pp. 5212–5220.",
    "P. Zhu <i>et al.</i>, “Detection and tracking meet drones challenge,” <i>IEEE Trans. Pattern "
    "Anal. Mach. Intell.</i>, vol. 44, no. 11, pp. 7380–7399, 2022.",
    "D. Du <i>et al.</i>, “The unmanned aerial vehicle benchmark: Object detection and tracking,” in "
    "<i>Proc. ECCV</i>, 2018, pp. 370–386.",
    "Y. Zhang <i>et al.</i>, “ByteTrack: Multi-object tracking by associating every detection box,” "
    "in <i>Proc. ECCV</i>, 2022, pp. 1–21.",
    "Z. Ge, S. Liu, F. Wang, Z. Li, and J. Sun, “YOLOX: Exceeding YOLO series in 2021,” "
    "arXiv:2107.08430, 2021.",
    "E. B. Wilson, “Probable inference, the law of succession, and statistical inference,” "
    "<i>J. Amer. Statist. Assoc.</i>, vol. 22, no. 158, pp. 209–212, 1927.",
    "T. Fawcett, “An introduction to ROC analysis,” <i>Pattern Recognit. Lett.</i>, vol. 27, no. 8, "
    "pp. 861–874, 2006.",
    "G. Bradski, “The OpenCV library,” <i>Dr. Dobb's J. Softw. Tools</i>, 2000.",
    "EECE 5639 Computer Vision, lecture notes, Northeastern University, Fall 2026.",
    "Anthropic, “Claude,” AI assistant used through Claude Code, 2026. [Online]. Available: "
    "https://www.anthropic.com/claude",
    "Pexels, “Pexels License.” [Online]. Available: https://www.pexels.com/license/",
]


def references(s: Story) -> None:
    from layout import ref

    s.section("References", numbered=False)
    for i, r in enumerate(REFS, 1):
        s.items.append(P(f"[{i}]&nbsp;&nbsp;{r}", ref))


def methods(s: Story) -> None:
    s.section("Methods")
    s.subsection("Data")
    s.p(
        "<b>Synthetic shots.</b> A planar world (frame 0 of shot01, about 10 px/m) is warped along "
        "programmed camera paths, i.e. smoothed constant-rate segments of pan, zoom and roll plus "
        "jitter, and rendered at 1920×1080, 24 fps and 30 s. A car sprite (46×20 px, body offset "
        "from its footprint, with a shadow) follows a traced centre line with programmed braking "
        "and stops, and the camera follows it with a 0.25–0.3 s lag. Motion blur averages three "
        "sub-frame warps, and Gaussian noise has σ = 2. Every frame has an exact homography, ground "
        "point and stop time. RQ1 uses eight 30 s scenarios (one for development). RQ2 uses one development shot and "
        "five test realisations. RQ3 uses 40 test and 16 development shots in four families "
        "(plain, occluded, camera motion, edge cases), each with up to two stops of 1–5 s and up to "
        "two decoys "
        "(brief stops, crawls, slow corners). RQ4 varies one of 7 factors over 5 levels at a time "
        "(two test seeds per level)."
    )
    note = s.footnote(
        " Pexels videos 9737825, 9737833, 9737823, 9737824 and 34430977, under the Pexels "
        "License [23]; track_parking and a rally clip were found online with their authors' "
        "statement that they are free to use. Footage is never redistributed."
    )
    s.p(
        "<b>Real shots.</b> Table I lists the six core shots: single continuous aerial shots of at "
        f"least 20 s at 4K, except track_parking (720p).{note} They are split by venue. The three "
        "shots from the Indianapolis Motor Speedway (IMS) are for development. The test shots are "
        "hua2 (held out but, as we found late, filmed at IMS), track_parking (an unseen venue) and "
        "karting, which forms its own kart stratum and is never pooled with full-size cars.",
        notes=(note,),
    )
    s.table(
        "I",
        "Core real shots",
        table_data(),
        [58, 40, 30, 32, 36, 30],
        note="RQ1 kf.: keyframes scored for RQ1. *hua2 is held out but at the development venue.",
        align=["l", "l", "l", "r", "l", "r"],
    )
    s.subsection("Ground truth for real video")
    s.p(
        "On keyframes every 2 s we mark at least 8 static ground landmarks (kerb corners, ends and "
        "crossings of painted lines; never stands, poles or trees). Per keyframe they are split at "
        "random with a fixed seed into an evaluation set of max(3, ⌊<i>n</i>/3⌋) points and an "
        f"estimation set of the rest (at least 5). Only the estimation set fits the ground-truth "
        f"homography {H('r', 't', 'G')} (least squares), and only the evaluation set scores "
        "registration, so no point both fits and scores. The median evaluation residual of "
        "<i>G</i> is the error floor of the annotation. The four tyre-contact points of the target "
        "car (hidden ones mirrored and flagged) give its reference ground point <i>g</i>*, their "
        "centroid. On hua2, track_parking and karting the points were estimated from the car's "
        "proportions, so there <i>g</i>* is not independent of the box. Reference speeds are chords between consecutive keyframes about 2 s apart, so "
        "they are biased low under braking."
    )
    s.p(
        "Annotating about 100 keyframes by hand was beyond our time. Landmarks, tyre points, "
        "target boxes and stops were therefore drafted by an AI assistant [22] (landmarks by "
        "normalised cross-correlation from the reference, never by our own registration) and "
        "reviewed by it under Yuxuan Wei's direction. Yuxuan Wei annotated shot01's reference "
        "frame, checked all 327 drafted shot01 landmarks and its tyre points by hand, and reviewed "
        "all 96 real stop candidates. As a check, context-isolated AI reviewers re-measured a "
        "blind 10 % sample of the landmarks without seeing the drafts: the median disagreement "
        "per shot was 0.14–1.46 px. One draft about 6 px off was moved after this check, and one "
        "about 4 px off after a leave-one-out check between keyframes."
    )
    s.subsection("Stage A: registration")
    s.p(
        "Frames are processed at half resolution (1920×1080 for 4K). We detect 1500 Shi–Tomasi "
        "corners [5] spread over an 8×6 grid (quality 0.01 relative to each cell, minimum "
        "distance 8 px), so that one region such as a grandstand cannot dominate, and track them "
        "with pyramidal KLT [6], [7] (21×21 window, 3 levels) with a forward–backward check of 1 px. "
        "The target's box, dilated by 20 px, and any broadcast overlay are masked. RANSAC [4] "
        "(2 px threshold, confidence 0.99) fits the homography, which is then refined by least "
        "squares on the inliers; all functions are from OpenCV [20]. The conditions compose these "
        "estimates into the map to the reference frame <i>r</i> (frame 0):"
    )
    s.eq(f"C1: {H('r', 't')} = {H('r', 't−1')} {H('t−1', 't')}", 1)
    s.eq(f"C2: {H('r', 't')} = {H('r', 'k')} {H('k', 't')},&nbsp; {H('r', 'k′')} = {H('r', 'k')} "
         f"{H('k', 'k′')}", 2)  # fmt: skip
    s.p(
        f"C0 uses {H('r', 't')} = <i>I</i>. C1 chains one estimate per frame. C2 starts a new "
        "keyframe <i>k</i> every 2 s and registers each frame <i>directly</i> to its keyframe: the "
        "chained prediction warps the frame onto the keyframe, KLT tracks the keyframe's corners, "
        "and RANSAC fits the residual correction, so errors accumulate once per keyframe instead "
        "of once per frame. C3 registers each keyframe directly to <i>r</i> while they still "
        "overlap, and is undefined after that, so it is reported with its coverage. A direct fit "
        "is accepted only with at least 100 inliers, an inlier ratio of at least 0.5, an RMS "
        "residual of at most 2.5 px and a correction of at most 50 px; otherwise the prediction is "
        "kept. A frame whose registration fails its validity bounds yields no measurement, and the "
        "trajectory is split there rather than bridged by a wrong transform. The bounds were set "
        "on synthetic and real development data."
    )
    s.subsection("Stages B and C: units, tracking and filtering")
    s.p(
        "Positions are in pixels of the reference frame. Because no shot is metrically calibrated, "
        "errors are also reported in <i>car sizes</i>, the square root of the area of the target's "
        "initial box (smaller than a car length). The car's ground point is "
        "its box centre; the box bottom-centre and a lower-centre point were compared on synthetic "
        "data and on annotated keyframes. The target's first-frame box was drawn by hand on "
        "shot01; on the other shots it is the detector candidate seen driving longest, picked and "
        "checked by the AI assistant. CSRT [8] follows it on full-resolution frames. A monitor ends the track when CSRT fails "
        "for 0.5 s, the box reaches the image border, the box locks onto the background (its "
        "speed relative to the ground drops faster than any car can brake), or the car is occluded "
        "or under an overlay. After a loss, an automatic re-acquisition step (Section V) searches "
        "for the car again. A constant-velocity Kalman filter [9] runs in the reference frame with "
        "state <i>s</i> = [<i>x</i>, <i>y</i>, <i>v</i><sub><i>x</i></sub>, "
        "<i>v</i><sub><i>y</i></sub>]<super>T</super>:"
    )
    s.eq("<i>s</i><sub><i>t</i></sub> = <i>A s</i><sub><i>t</i>−1</sub> + <i>w</i><sub><i>t</i></sub>,"
         "&nbsp;&nbsp; <i>z</i><sub><i>t</i></sub> = <i>C s</i><sub><i>t</i></sub> + "
         "<i>v</i><sub><i>t</i></sub>", 3)  # fmt: skip
    s.p(
        "with white-acceleration process noise <i>q</i>, measurement noise <i>R</i>, and a "
        "Mahalanobis gate (χ² = 9.21) that rejects outliers and restarts the filter after three "
        "rejections or a gap of more than 1 s. <i>q</i> was chosen on the synthetic development "
        "shot to minimise the filtered speed error, and <i>R</i> = 2.99 px² was measured there "
        "from CSRT's centre error; on real shots both are rescaled by the square of the car's "
        "size relative to the synthetic car. We keep the causal estimate and the "
        "Rauch–Tung–Striebel smoothed one [10]."
    )
    s.subsection("Stage D: stop candidates")
    s.p(
        "With <i>v</i><sub>ref</sub>(<i>t</i>) the median speed over [<i>t</i>−3, <i>t</i>−1] s, a "
        "candidate starts at <i>t</i> if the car was moving (<i>v</i><sub>ref</sub> ≥ "
        "β<i>v</i><sub>shot</sub>) and"
    )
    s.eq("<i>v</i>(τ) ≤ α <i>v</i><sub>ref</sub>(<i>t</i>)&nbsp; ∀ τ ∈ [<i>t</i>, <i>t</i> + "
         "<i>T</i><sub>d</sub>]", 4)  # fmt: skip
    s.p(
        "with at least 80 % valid frames in the window; α = 0.1, β = 0.3 and <i>T</i><sub>d</sub> = "
        "1 s were fixed in the proposal and confirmed by a grid search on development shots. "
        "Candidates less than 2 s apart are merged, and each gets the score (1 − "
        "<i>v</i><sub>min</sub>/<i>v</i><sub>ref</sub>)·<i>q</i><sub><i>v</i></sub>, with "
        "<i>q</i><sub><i>v</i></sub> the fraction of valid frames, plus a clip and a speed curve "
        "for the reviewer."
    )
    s.subsection("Evaluation and protocol")
    s.p(
        "All conditions are scored in the same frame against the same ground truth. The position "
        "error of the target car is"
    )
    s.eq(f"<i>e</i><sub><i>t</i></sub> = ‖ {H('r', 't')} <i>g</i><sub><i>t</i></sub> − "
         f"{H('r', 't', 'G')} <i>g</i>*<sub><i>t</i></sub> ‖", 5)  # fmt: skip
    s.p(
        "so C0 is penalised exactly by the camera motion it ignores. With the tracker's ground "
        "point <i>g</i><sub><i>t</i></sub> this is the full pipeline (M-auto); with the annotated "
        "<i>g</i>*<sub><i>t</i></sub> in both terms it isolates registration (M-GT). RQ1 uses the "
        "corner error against the exact homography (synthetic) and the transfer error of "
        "evaluation landmarks (real). For RQ3, candidates and true stops are matched one to one "
        "at a temporal IoU of at least 0.3, greedily by decreasing IoU; precision and recall get "
        "Wilson 95 % intervals [18]. For RQ4, a sweep level <i>breaks</i> a condition when the "
        "position RMSE of the annotated ground point exceeds 0.25 m. A synthetic frame is a "
        "registration failure when C2's corner error exceeds 10 px, and a real keyframe when "
        "C2's landmark error exceeds 0.1 car sizes; how well a signal "
        "ranks failures is its AUC [19]. Parameters were tuned only on development shots. Test "
        "shots can only be run through a guard in the code that refuses tuning, and every test "
        "run is logged with the configuration's hash. One command rebuilds all 21 result tables, "
        "and each output records its inputs, code version and configuration. A live demo runs "
        "the whole pipeline on shot01 in about 88 s on a laptop and reproduces the reported output "
        "files byte for byte."
    )


def main() -> int:
    s = Story()
    front(s)
    s.items.append(P(ABSTRACT, abstract))
    s.items.append(Spacer(1, 3))
    s.items.append(
        P(
            "<i>Index Terms</i>—aerial video, homography, video registration, object tracking, "
            "Kalman filter, motorsport.",
            abstract,
        )  # fmt: skip
    )
    introduction(s)
    objectives(s)
    methods(s)
    results(s)
    level3(s)
    conclusion(s)
    acknowledgment(s)
    references(s)
    PDF.parent.mkdir(parents=True, exist_ok=True)
    build(
        s,
        PDF,
        title_h=1.48 * inch,
        meta={
            "title": "Tracking Race Cars from a Moving Aerial Camera",
            "author": "Yuxuan Wei, Tong Xiaoxing",
            "subject": "EECE 5639 Computer Vision, Fall 2026, final project report",
        },
    )
    print(PDF)
    _ = COL
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
