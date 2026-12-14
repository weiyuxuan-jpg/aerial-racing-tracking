"""Build the 10-minute recorded presentation (EECE 5639 final presentation guideline).

    .venv/bin/python presentation/make_deck.py           # the deck, with the demo video embedded
    .venv/bin/python presentation/make_deck.py --qa DIR  # one single-slide deck per slide, no video

The deck is written to outputs/presentation/EECE5639_aerial_racing_tracking.pptx.

Every number on the slides is copied from the result tables listed in presentation/README.md
("数字从哪来"); figures come from outputs/presentation/ (make_figures.py) and outputs/real/shot01/.
The deck embeds frames of shot01 (Pexels) and the live-demo recording, so it stays in outputs/
(git-ignored). The yellow [square bracket] fields on slide 1 (INTROS) are for the team to fill in.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pptx_writer import Para, Run, Slide, write_pptx  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "presentation"
ASSETS = OUT / "deck_assets"
FIG = {
    "traj": ROOT / "outputs/real/shot01/trajectory_frame0.png",
    "review": ASSETS / "review_frame278.jpg",
    "poster": ASSETS / "live_demo_poster.jpg",
    # The 2000x1238 variable-frame-rate .mov re-encoded to 1080p, 30 fps H.264 MP4 (no cuts): plays
    # in PowerPoint on Windows as well, and shrinks the deck from 180 MB to about 20 MB.
    "demo": OUT / "live_demo_20261208_0936.mp4",
    "rq1": OUT / "rq1_real_landmarks.png",
    "rq2": OUT / "rq2_real_position.png",
    "rq4": OUT / "rq4_signal_auc.png",
}

# Palette: asphalt charcoal dominates, white content slides, and the accent is C2's green (the
# method), so the accent colour means the same thing as in every chart.
INK, SLATE, MUTED = "1F2933", "52606D", "C9D3DB"
CARD, DARKCARD = "EEF2F4", "2A3742"
GREEN, GREEN_TINT, YELLOW_TINT, ORANGE = "00A884", "E3F6F0", "FDF3DC", "D9622B"
BLUE = "257DE0"
THEME = {
    "name": "Aerial Racing",
    "head": "Arial",
    "body": "Arial",
    "colors": {
        "dk1": INK,
        "lt1": "FFFFFF",
        "dk2": "2E3A45",
        "lt2": CARD,
        "accent1": GREEN,
        "accent2": "257DE0",
        "accent3": "F47230",
        "accent4": "F2A600",
        "accent5": SLATE,
        "accent6": "8E44AD",
        "hlink": "257DE0",
        "folHlink": SLATE,
    },
}
FONT = "Arial"
TEAM = ("Yuxuan Wei", "Tong Xiaoxing")  # Tong Xiaoxing = 童晓星
ROLES = ("Code, data and experiments", "Presentation lead")
# Slide 1 intro lines per member: degree and program, societies, interests. None keeps the yellow
# placeholders. Yuxuan Wei's were given on 2026-12-08. Tong Xiaoxing's role and lines are copied
# from slide 1 of the team's recorded video (2026-12-08), as Tong Xiaoxing edited it in PowerPoint.
INTROS = (
    (
        "MS student, Electrical and Computer Engineering",
        "Member of the Badminton Club",
        "Interests: fitness, badminton",
    ),
    ("Slides, narration and editing", "Annotation checks and figures"),
)
INTRO_PLACEHOLDERS = ("[Degree and program]", "[Societies or clubs, if any]", "[Special interests]")
# The public repository (a curated snapshot, tools/publish_snapshot.py), linked on slides 1 and 14.
REPO_URL = "https://github.com/weiyuxuan-jpg/aerial-racing-tracking"
REPO_SHOWN = REPO_URL.removeprefix("https://")
BLUE_TINT = "E6F0FC"
PLACEHOLDER = "F2C14E"  # yellow italic text = still to be filled in by the team
X0, W0 = 0.6, 12.133  # left margin and content width (13.333 in slide)


def T(
    text,
    size=16,
    *,
    bold=False,
    italic=False,
    color=INK,
    bullet=None,
    after=4,
    before=0,
    align="l",
    spacing=0,
    line=1.0,
    bullet_color=None,
    bullet_font="Arial",
) -> Para:
    return Para(
        [Run(text, size, bold, italic, color, FONT, spacing)],
        bullet,
        bullet_color,
        align,
        after,
        before,
        line,
        0.25,
        bullet_font,
    )


def label(text, color=GREEN, size=12, after=4) -> Para:
    return T(text.upper(), size, bold=True, color=color, spacing=120, after=after)


def runs(*parts, after=4, bullet=None) -> Para:
    """parts: (text, size, bold, color)."""
    return Para([Run(t, s, b, False, c, FONT) for t, s, b, c in parts], bullet, None, "l", after)


def repo_link(s: Slide, size, color=GREEN) -> Run:
    """The repository address as a clickable run."""
    return Run(REPO_SHOWN, size, True, False, color, FONT, 0, s.hyperlink(REPO_URL))


def header(s: Slide, kicker: str, title: str) -> None:
    s.text(X0, 0.32, W0, 0.34, label(kicker, size=12, after=0), name="Kicker", inset=0)
    s.text(X0, 0.64, W0, 0.75, T(title, 30, bold=True, after=0), name="Title", inset=0)


def slide_number(s: Slide, n: int) -> None:
    number = T(str(n), 10, color=SLATE, align="r", after=0)
    s.text(12.23, 7.02, 0.5, 0.3, number, name="Slide number", inset=0)


def card(s: Slide, x, y, w, h, paras, fill=CARD, **kw) -> None:
    s.text(
        x,
        y,
        w,
        h,
        paras,
        fill_color=fill,
        geom="roundRect",
        radius=0.06,
        inset=0.2,
        name="Card",
        **kw,
    )


def badge(s: Slide, x, y, n: str, color=GREEN, d=0.46) -> None:
    s.text(
        x,
        y,
        d,
        d,
        T(n, 16, bold=True, color="FFFFFF", align="ctr", after=0),
        fill_color=color,
        geom="ellipse",
        anchor="ctr",
        inset=0,
        name="Badge",
    )


def stat(s: Slide, x, y, w, big: str, text: str, size=44) -> None:
    s.text(
        x,
        y,
        w,
        0.8,
        T(big, size, bold=True, color=GREEN, after=0),
        name="Stat",
        inset=0,
        anchor="b",
    )
    s.text(x, y + 0.85, w, 0.75, T(text, 14, color=INK, after=0), name="Stat label", inset=0)


# ------------------------------------------------------------------------------------ slides
def slide_title() -> Slide:
    s = Slide(bg=INK)
    s.text(
        X0,
        0.62,
        6.3,
        0.36,
        label("EECE 5639 Computer Vision  ·  Fall 2026", size=12, after=0),
        inset=0,
        name="Kicker",
    )
    s.text(
        X0,
        1.05,
        6.2,
        1.95,
        T(
            "Tracking race cars from a moving aerial camera",
            40,
            bold=True,
            color="FFFFFF",
            line=0.95,
            after=0,
        ),
        inset=0,
        name="Title",
    )
    s.text(
        X0,
        3.05,
        6.0,
        0.8,
        T(
            "Camera-motion compensation for car trajectories and stop detection",
            18,
            color=MUTED,
            after=0,
        ),
        inset=0,
        name="Subtitle",
    )
    card(s, X0, 4.1, 6.0, 2.3, [label("Team  ·  Northeastern University", size=11)], fill=DARKCARD)
    for i, (member, role, intro) in enumerate(zip(TEAM, ROLES, INTROS, strict=True)):
        style = {"color": "FFFFFF"} if intro else {"italic": True, "color": PLACEHOLDER}
        lines = intro or INTRO_PLACEHOLDERS
        s.text(
            X0 + 0.2 + i * 2.9,
            4.58,
            2.7,
            2.0,
            [
                T(member, 20, bold=True, color="FFFFFF", after=2),
                T(role, 13, color=MUTED, after=8),
                *(
                    T(t, 13, after=0 if k == len(lines) - 1 else 3, **style)
                    for k, t in enumerate(lines)
                ),
            ],
            inset=0,
            name="Member",
        )
    s.text(
        X0,
        6.6,
        6.0,
        0.3,
        Para(
            [Run("Project on GitHub: ", 12, False, False, MUTED, FONT), repo_link(s, 12)],
            None,
            None,
            "l",
            0,
        ),
        inset=0,
        name="Repository",
    )
    s.image(
        6.95,
        1.35,
        5.78,
        2.85,
        FIG["traj"],
        descr="Trajectories of the target car on frame 0 of shot01",
    )
    s.text(
        6.95,
        4.32,
        5.78,
        0.9,
        T(
            "shot01, Indianapolis Motor Speedway infield. Without compensation (C0, black) "
            "the car seems to cross the grass; with keyframe chaining (C2, red) it follows "
            "the track.",
            12,
            color=MUTED,
            after=0,
        ),
        inset=0,
        name="Caption",
    )
    s.notes = (
        "[about 0:45]\nHello, I'm Yuxuan Wei, a master's student in Electrical and Computer "
        "Engineering at Northeastern. I'm a member of the badminton club, and I enjoy fitness "
        "and badminton. I'm Tong Xiaoxing, the presentation lead, responsible for the slides, "
        "narration and editing, and for annotation checks and figures.\nOur EECE 5639 project "
        "tracks race cars in aerial footage when the camera itself moves. The picture shows "
        "the core problem: measured in the image, the car seems to cut across the grass; once "
        "we compensate for the camera motion, the same car follows the track."
    )
    return s


def slide_meet_team() -> Slide:
    s = Slide()
    header(s, "Meet our team", "Meet Our Team")
    # Same-size profile cards; the share chips carry our own estimate of the effort (2/3, 1/3).
    # Tasks marked "next week" are assigned, not done yet (they match the upcoming-work slide).
    people = [
        (
            TEAM[0],
            "YW",
            "Project lead: code, data and experiments",
            "about 2/3",
            GREEN,
            [
                (
                    "Pipeline and code",
                    [
                        "Registration: KLT features, RANSAC homographies, C0–C3 chaining",
                        "Tracking: CSRT with a health monitor and re-acquisition",
                        "Kalman + RTS smoothing; the stop rule and matching",
                    ],
                ),
                (
                    "Data and ground truth",
                    [
                        "Footage selection, licence records, dev / test split",
                        "Synthetic shots: 44 test stops, 7 difficulty factors",
                        "Annotation protocol and the AI-assisted labels",
                    ],
                ),
                (
                    "Experiments and demo",
                    [
                        "RQ1–RQ4 runs; test shots with frozen parameters",
                        "21 result tables and the figures",
                        "The live demo, checked byte for byte",
                    ],
                ),
                (
                    "Final report  ·  next week",
                    [
                        "Methods and results chapters",
                        "Limitations and the AI-use appendix",
                        "Stretch goal: metric speeds on shot01",
                    ],
                ),
            ],
        ),
        (
            TEAM[1],
            "TX",
            "Presentation lead: slides, recording and checks",
            "about 1/3",
            BLUE,
            [
                (
                    "Slides",
                    [
                        "Storyline checked against the course brief (a)–(g)",
                        "Final edits to text, figures and layout (first draft by Claude)",
                        "Demo clips: which parts to play and where to cut",
                    ],
                ),
                (
                    "Recording",
                    [
                        "Speaker script and rehearsal to under 10 minutes",
                        "Narration, recording and video editing",
                        "Export and upload of the final video",
                    ],
                ),
                (
                    "Ground-truth check  ·  next week",
                    [
                        "Hand re-annotation of a random sample of keyframes",
                        "An AI-vs-hand error for each label type",
                    ],
                ),
                (
                    "Figures and submission  ·  next week",
                    [
                        "Spectator blurring and figure polish",
                        "Proof-reading, formatting and submission by Dec 18",
                    ],
                ),
            ],
        ),
    ]
    cw, top, ch = (W0 - 0.23) / 2, 1.5, 5.35
    for i, (name, initials, role, share, col, groups) in enumerate(people):
        x = X0 + i * (cw + 0.23)
        card(s, x, top, cw, ch, [])
        avatar = T(initials, 20, bold=True, color="FFFFFF", align="ctr", after=0)
        s.text(
            x + 0.25,
            top + 0.22,
            0.8,
            0.8,
            avatar,
            fill_color=col,
            geom="ellipse",
            anchor="ctr",
            inset=0,
            name="Avatar",
        )
        s.text(
            x + 1.25,
            top + 0.2,
            cw - 2.85,
            0.45,
            T(name, 20, bold=True, after=0),
            inset=0,
            name="Name",
        )
        s.text(
            x + 1.25,
            top + 0.64,
            cw - 1.45,
            0.4,
            T(role, 13, color=SLATE, after=0),
            inset=0,
            name="Role",
        )
        chip = T(share, 12, bold=True, color="FFFFFF", align="ctr", after=0)
        s.text(
            x + cw - 1.45,
            top + 0.26,
            1.2,
            0.34,
            chip,
            fill_color=col,
            geom="roundRect",
            radius=0.5,
            anchor="ctr",
            inset=0,
            name="Share",
        )
        gw, gh = (cw - 0.55) / 2, 1.95
        for j, (title, tasks) in enumerate(groups):
            gx, gy = x + 0.2 + (j % 2) * (gw + 0.15), top + 1.25 + (j // 2) * (gh + 0.05)
            paras = [label(title, color=col, size=11, after=5)]
            paras += [T(t, 12, bullet="•", bullet_color=col, after=4) for t in tasks]
            s.text(gx, gy, gw, gh, paras, inset=0, name="Tasks")
    note = T(
        "Shares are our own estimate of the effort. How AI was used is on the last slide.",
        11,
        color=SLATE,
        after=0,
    )
    s.text(X0, 6.93, 10.5, 0.3, note, inset=0, name="Note")
    s.notes = (
        "[about 0:30]\n"
        "Meet our team. Yuxuan Wei led the project work, about two thirds: the pipeline and its "
        "code, the data and ground truth, the experiments and the live demo, and next week the "
        "main chapters of the report. Tong Xiaoxing leads the presentation, about one third: the "
        "slides, the script and this recording, and next week the hand check of the AI labels, "
        "the figures and the final submission."
    )
    return s


def slide_overview() -> Slide:
    s = Slide()
    header(s, "Project overview and impact", "A follow shot mixes car motion with camera motion")
    s.text(
        X0,
        1.55,
        6.0,
        2.05,
        [
            T(
                "In an aerial follow shot the camera pans and zooms with the car. Measured in "
                "image coordinates:",
                16,
                after=8,
            ),
            T(
                "a car that stops while the camera stops still seems to move",
                16,
                bullet="•",
                bullet_color=GREEN,
            ),
            T(
                "a parked car seems to drive when the camera pans",
                16,
                bullet="•",
                bullet_color=GREEN,
            ),
            T(
                "speeds mix the car's motion with the camera's",
                16,
                bullet="•",
                bullet_color=GREEN,
                after=0,
            ),
        ],
        inset=0,
        name="Problem",
    )
    card(
        s,
        X0,
        3.72,
        6.0,
        1.36,
        [
            label("Our idea", after=4),
            T(
                "Register every frame to one fixed reference frame of the ground (one homography "
                "per frame), then "
                "track the car and measure it there.",
                15,
                after=0,
            ),
        ],
        fill=GREEN_TINT,
    )
    s.image(
        6.95,
        1.55,
        5.78,
        3.25,
        FIG["review"],
        descr="Review video frame: tracked car and its trajectory",
    )
    s.text(
        6.95,
        4.86,
        5.78,
        0.4,
        T(
            "Our review video for shot01: tracked car (green box) and its C2 trajectory (red line)",
            12,
            color=SLATE,
            after=0,
        ),
        inset=0,
        name="Caption",
    )
    who = [
        (
            "For race officials",
            "Stop candidates with clips and speed curves, instead of raw video to scrub through.",
        ),
        (
            "For teams and broadcasters",
            "Car trajectories and speeds in track coordinates for post-race analysis.",
        ),
        (
            "For vision engineers",
            "A measured comparison of how registration strategies drift, and when they fail.",
        ),
    ]
    for i, (h, b) in enumerate(who):
        card(
            s,
            X0 + i * 4.143,
            5.4,
            3.85,
            1.45,
            [T(h, 15, bold=True, after=4), T(b, 14, color=SLATE, after=0)],
        )
    s.notes = (
        "[about 0:50]\n"
        "In a follow shot the helicopter or drone moves with the car, so anything we measure in "
        "image "
        "coordinates mixes the car's motion with the camera's. A stopped car can seem to move, "
        "and a parked car "
        "can seem to drive during a pan.\n"
        "Our idea: register every frame to one fixed reference frame of the ground, one "
        "homography per frame, "
        "and track and measure the car there.\n"
        "Who benefits: race officials get a short list of stop candidates instead of raw video; "
        "teams and "
        "broadcasters get trajectories in track coordinates; and vision engineers get a measured "
        "comparison of "
        "how registration strategies drift and fail."
    )
    return s


def slide_hard_scope() -> Slide:
    s = Slide()
    header(s, "Why it is hard  ·  Scope", "Why it is hard, and what is in scope")
    hard = [
        (
            "The camera moves with the car",
            "Pans, zooms and follow shots: the camera often moves more than the car does relative "
            "to the track.",
        ),
        (
            "Small errors add up",
            "Chained frame-to-frame homographies are off by only about 0.02 px per step, yet "
            "drift to 13.9 px "
            "after 30 s.",
        ),
        (
            "The track is not a perfect plane",
            "Grandstands, light poles and trees cause parallax. We measure it as a failure "
            "condition rather than "
            "model it.",
        ),
        (
            "No ground truth on real footage",
            "Landmarks, tyre points, target boxes and stops all had to be annotated; look-alike "
            "cars and occlusion "
            "make tracking hard.",
        ),
    ]
    for i, (h, b) in enumerate(hard):
        x, y = X0 + (i % 2) * 3.6, 1.55 + (i // 2) * 2.75
        card(s, x, y, 3.3, 2.5, [])
        badge(s, x + 0.2, y + 0.22, str(i + 1))
        s.text(
            x + 0.8,
            y + 0.17,
            2.35,
            0.62,
            T(h, 15, bold=True, after=0, line=0.95),
            inset=0,
            anchor="ctr",
            name="Card title",
        )
        s.text(
            x + 0.2, y + 0.92, 2.9, 1.5, T(b, 14, color=SLATE, after=0), inset=0, name="Card text"
        )
    tick = {"bullet": "✓", "bullet_color": GREEN, "bullet_font": "Arial Unicode MS"}
    cross = {"bullet": "✗", "bullet_color": SLATE, "bullet_font": "Arial Unicode MS"}
    card(
        s,
        7.95,
        1.55,
        4.78,
        5.25,
        [
            label("In scope", after=8),
            T("One continuous shot, one target car, offline", 15, after=6, **tick),
            T("Full-size race cars: follow shots and hovers", 15, after=6, **tick),
            T("Karting as a separate stratum", 15, after=6, **tick),
            T("Synthetic shots with known camera paths and stops", 15, after=6, **tick),
            T("Zoom, fast pans, blur, occlusion", 15, after=6, **tick),
            T("OUT OF SCOPE", 12, bold=True, color=SLATE, spacing=120, after=8, before=16),
            T("Why a car stopped; penalties; live alerts", 15, after=6, **cross),
            T("Camera cuts; first-person chase footage", 15, after=6, **cross),
            T("Anything about spectators", 15, after=6, **cross),
            T("Multi-car tracking, metric speeds (Level 3)", 15, after=0, **cross),
        ],
    )
    s.notes = (
        "[about 0:50]\n"
        "Why is this hard? First, the camera often moves more than the car. Second, small errors "
        "add up: each "
        "frame-to-frame step is off by only two hundredths of a pixel, but after 30 seconds the "
        "chain is off by "
        "about 14 pixels. Third, the track is not a perfect plane, so grandstands and trees cause "
        "parallax. "
        "Fourth, real footage has no ground truth, so it had to be annotated.\n"
        "In scope: one continuous shot and one target car, offline, with karting as a separate "
        "stratum and "
        "synthetic shots with known camera paths. Out of scope: why a car stopped, camera cuts "
        "and spectators; "
        "multi-car tracking and metric speeds are Level 3."
    )
    return s


def slide_approach() -> Slide:
    s = Slide()
    header(s, "Approach and steps", "Four pipeline stages, built up in three levels")
    stages = [
        ("A", "Registration", "Every frame to a reference frame: C0, C1, C2, C3"),
        (
            "B",
            "Reference and units",
            "Reference-frame pixels and car sizes; ground point = box centre",
        ),
        ("C", "Tracking", "CSRT with a health monitor; Kalman filter + RTS smoother"),
        ("D", "Stop candidates", "Speed below α × previous speed for ≥ T_d; one-to-one matching"),
    ]
    for i, (k, h, b) in enumerate(stages):
        x = X0 + i * 3.15
        card(s, x, 1.55, 2.7, 1.55, [], fill=GREEN_TINT)
        badge(s, x + 0.18, 1.7, k, d=0.42)
        s.text(
            x + 0.7,
            1.7,
            1.9,
            0.42,
            T(h, 15, bold=True, after=0),
            inset=0,
            anchor="ctr",
            name="Stage",
        )
        s.text(x + 0.18, 2.2, 2.4, 0.85, T(b, 13, color=INK, after=0), inset=0, name="Stage text")
        if i < 3:
            s.shape(x + 2.78, 2.15, 0.3, 0.34, "rightArrow", SLATE, name="Arrow")
    levels = [
        (
            "Level 1  ·  Primer",
            "Done",
            GREEN,
            [
                "Stages A–D run end to end on synthetic data from one command",
                "Feasibility: 6 real shots pass the registration check",
                "Annotation protocol fixed; shot01 fully annotated",
            ],
        ),
        (
            "Level 2  ·  Main",
            "Done",
            GREEN,
            [
                "RQ1: registration error on 6 real shots, C0–C3",
                "RQ2: position error, separating registration from tracking",
                "RQ3: stop detection on synthetic data, real cases",
                "RQ4: difficulty sweeps, failure taxonomy, warning signals",
            ],
        ),
        (
            "Level 3  ·  Extensions",
            "Partly",
            "C98A00",
            [
                "Automatic re-acquisition and a fine-tuned YOLOX detector: tried, mixed results",
                "Multi-car association prototype",
                "Not done: mosaic anchoring, metric speeds",
            ],
        ),
    ]
    for i, (h, status, col, items) in enumerate(levels):
        x = X0 + i * 4.143
        card(
            s,
            x,
            3.4,
            3.85,
            3.45,
            [label(h, size=12, after=10)]
            + [T(t, 14, bullet="•", bullet_color=GREEN, after=7) for t in items],
        )
        s.text(
            x + 2.75,
            3.55,
            0.9,
            0.32,
            T(status, 12, bold=True, color="FFFFFF", align="ctr", after=0),
            fill_color=col,
            geom="roundRect",
            radius=0.5,
            anchor="ctr",
            inset=0,
            name="Status",
        )
    s.notes = (
        "[about 0:50]\nThe pipeline has four stages. A registers every frame to a reference "
        "frame under four conditions: C0 no compensation, C1 frame-to-frame chaining, C2 "
        "keyframe chaining, and C3 direct anchoring. B measures in reference-frame pixels and "
        "car sizes, the square root of the first box's area. C tracks the car with CSRT and "
        "smooths it with a Kalman filter and an "
        "RTS smoother. D flags a stop when the speed stays below a fraction of its previous "
        "value.\nWe built it in three levels. Level 1 ran end to end on synthetic data and "
        "checked six real shots. Level 2 answers the four research questions. Level 3 was only "
        "partly done, with mixed results."
    )
    return s


def slide_algorithms() -> Slide:
    s = Slide()
    header(s, "Algorithms and data", "Classical vision on synthetic and real aerial footage")
    rows = [
        ["Step", "Method"],
        [
            "Features",
            "Grid-bucketed Shi–Tomasi corners, pyramidal KLT with a forward–backward check",
        ],
        ["Model", "RANSAC homography + least-squares refinement; broadcast overlays masked"],
        ["Chaining", "C1 frame-to-frame · C2 keyframes every 2 s · C3 direct to the reference"],
        [
            "Tracking",
            "CSRT guided by the background, with a health monitor and automatic re-acquisition",
        ],
        ["Smoothing", "Constant-velocity Kalman filter (Mahalanobis gate) + RTS smoother"],
        [
            "Stops",
            "Speed < α × preceding speed for ≥ T_d; one-to-one matching at temporal IoU ≥ 0.3",
        ],
        [
            "Scoring",
            "Landmark transfer error, tyre-point position error, precision / recall / F1, AUC",
        ],
    ]
    s.table(X0, 1.55, [1.3, 4.55], rows, row_h=0.62, body_size=14, header_fill="2E3A45")
    card(
        s,
        6.8,
        1.55,
        5.93,
        1.08,
        [
            label("Synthetic  ·  exact ground truth", after=3),
            T(
                "30 s, 1080p, 24 fps follow shots. RQ3: 40 test shots with 44 stops plus decoys. "
                "RQ4: 7 difficulty "
                "factors × 5 levels.",
                14,
                after=0,
            ),
        ],
    )
    real = [
        ["Real shot", "Stratum", "Role", "Length", "Venue"],
        ["shot01", "full-size", "dev", "23 s", "IMS"],
        ["hua3", "full-size", "dev", "24 s", "IMS"],
        ["bend_race", "full-size", "dev", "28 s", "IMS"],
        ["hua2", "full-size", "test *", "46 s", "IMS"],
        ["track_parking", "full-size", "test", "35 s", "unseen"],
        ["karting", "kart", "test", "36 s", "unseen"],
    ]
    s.table(
        6.8,
        2.78,
        [1.58, 1.17, 0.95, 0.9, 1.25],
        real,
        row_h=0.33,
        body_size=13,
        header_fill="2E3A45",
    )
    s.text(
        6.8,
        5.22,
        5.93,
        0.42,
        T(
            "* same venue as the dev shots. Parameters tuned on dev shots only; each test "
            "shot runs with frozen parameters and every run is logged.",
            11,
            color=SLATE,
            after=0,
        ),
        inset=0,
        name="Note",
    )
    card(
        s,
        6.8,
        5.72,
        5.93,
        1.13,
        [
            label("AI-made ground truth", color="9A6B00", after=3),
            T(
                "Real-data ground truth (landmarks, tyre points, target boxes, stop labels) was "
                "drafted and reviewed by AI (Claude) on Yuxuan Wei's behalf; only shot01's "
                "reference frame was annotated by hand.",
                13,
                after=0,
            ),
        ],
        fill=YELLOW_TINT,
    )
    s.notes = (
        "[about 0:50]\nThe algorithms are classical vision from the course: Shi-Tomasi corners "
        "tracked with pyramidal KLT, a RANSAC homography refined by least squares, and the "
        "three chaining strategies. The tracker is CSRT, smoothed by a Kalman filter and an "
        "RTS smoother.\nThe data: synthetic shots with exact ground truth, including 44 test "
        "stops and seven difficulty factors; and six real shots, three for development and "
        "three held-out tests. We tuned only on the development shots. One caveat: the test "
        "shot hua2 turned out to be filmed at the development venue.\nImportant: the real-data "
        "ground truth was drafted and reviewed by AI, Claude, on Yuxuan's behalf."
    )
    return s


def slide_demo(qa: bool) -> Slide:
    s = Slide()
    header(s, "Live demo", "Live demo: the whole pipeline on shot01, in one take")
    if qa:
        s.image(
            X0,
            1.55,
            7.75,
            4.8,
            FIG["poster"],
            radius=None,
            border=None,
            descr="Live demo (poster frame)",
        )
    else:
        s.video(
            X0,
            1.55,
            7.75,
            4.8,
            FIG["demo"],
            FIG["poster"],
            name="Live demo",
            descr="Unedited screen recording of the live demo",
        )
    s.text(
        X0,
        6.42,
        7.75,
        0.45,
        T(
            "Unedited screen recording, 8 Dec 2026, commit 09139b5. Outputs go to a "
            "separate folder; nothing is cached.",
            12,
            color=SLATE,
            after=0,
        ),
        inset=0,
        name="Caption",
    )
    steps = [
        ("0:08", "Register 557 4K frames, C0–C3"),
        ("0:44", "Score against landmarks: C0 174.7 px → C2 1.01 px"),
        ("0:47", "Track the car, smooth, detect stops, write the review video"),
        ("1:28", "8 of 8 output files byte-identical to the reported run"),
        ("1:34", "Play the review video it wrote"),
    ]
    s.text(8.75, 1.55, 3.98, 0.36, label("What you see", after=0), inset=0, name="Label")
    for i, (t, txt) in enumerate(steps):
        y = 1.98 + i * 0.6
        s.text(8.75, y, 0.62, 0.55, T(t, 14, bold=True, color=GREEN, after=0), inset=0, name="Time")
        s.text(9.4, y, 3.33, 0.55, T(txt, 14, after=0), inset=0, name="Step")
    card(
        s,
        8.75,
        5.0,
        3.98,
        1.85,
        [
            T("88 s", 40, bold=True, color=GREEN, after=2),
            T(
                "wall-clock time the demo reports, from a clean start to trajectories, stops and "
                "the review video, "
                "on a laptop",
                14,
                after=0,
            ),
        ],
        fill=GREEN_TINT,
    )
    s.notes = (
        "[about 0:50 - play part of the video]\n"
        "This is an unedited recording of the whole pipeline running on shot01 from nothing. "
        "Click the video to "
        "play. To stay within time, let it run for about 10 seconds, then drag to 0:44 for the "
        "landmark scores, "
        "and to 1:28 for the check and the review video. Stop at about 2:05, when the end card "
        "appears.\n"
        "Registration of all 557 4K frames takes about half a minute. The landmark score drops "
        "from 175 pixels "
        "without compensation to about 1 pixel with keyframe chaining. Then the car is tracked, "
        "smoothed and "
        "checked for stops, and the run writes its review video. Finally the script compares its "
        "output files "
        "with the ones behind our result tables: all eight are byte-identical."
    )
    return s


def slide_rq1() -> Slide:
    s = Slide()
    header(s, "Results  ·  RQ1 registration", "Keyframe chaining stops the drift")
    stat(
        s,
        X0,
        1.5,
        4.0,
        "0.11 px",
        "C2 error after 30 s on a synthetic follow shot; frame-to-frame chaining (C1): 13.9 px",
    )
    stat(
        s,
        X0,
        3.15,
        4.0,
        "6 of 6",
        "real shots where C2 beats C1. C2 median 0.25–5.9 px; C3 ≤ 1.4 px where it can anchor",
    )
    card(
        s,
        X0,
        4.95,
        4.0,
        1.9,
        [
            label("Surprise", color=ORANGE, after=4),
            T(
                "Chaining when you don't need to hurts: on the near-static hua2, C1 drifts to "
                "26.7 px, worse than no "
                "compensation (9.3 px).",
                14,
                after=0,
            ),
        ],
    )
    s.image(
        4.95,
        1.55,
        7.78,
        3.9,
        FIG["rq1"],
        radius=None,
        border=None,
        descr="RQ1 real landmark errors per shot",
    )
    s.text(
        4.95,
        5.6,
        7.78,
        1.2,
        T(
            "H2 holds on every real shot: C1 drifts, C2 stays within a few pixels, and C3 "
            "is lowest where it can anchor. Dashed lines: the error floor of our own "
            "annotation (0.2–0.5 px).",
            14,
            after=0,
        ),
        inset=0,
        name="Takeaway",
    )
    s.notes = (
        "[about 0:45]\n"
        "RQ1 asks how accurate the camera motion is and how fast error accumulates. On a "
        "synthetic follow shot, "
        "frame-to-frame chaining reaches 13.9 pixels after 30 seconds, while keyframe chaining "
        "and anchoring stay "
        "at 0.11 pixels.\n"
        "On real footage the ranking holds on all six shots: C2 beats C1, and C3 is lowest "
        "wherever it can "
        "anchor. Note the log scale; the dashed lines are the error floor of the annotation "
        "itself.\n"
        "One surprise: on the near-static hua2 shot, frame-to-frame chaining drifts to 27 pixels, "
        "worse than "
        "doing nothing. Chaining when you don't need to only adds error."
    )
    return s


def slide_rq2_rq3() -> Slide:
    s = Slide()
    header(
        s,
        "Results  ·  RQ2 position and RQ3 stops",
        "Compensation fixes positions and reveals stops",
    )
    s.image(
        X0,
        1.55,
        6.6,
        3.73,
        FIG["rq2"],
        radius=None,
        border=None,
        descr="RQ2 real position error per shot",
    )
    card(
        s,
        X0,
        5.42,
        6.6,
        1.43,
        [
            label("Where the rest comes from", after=4),
            T(
                "Registration alone (annotated ground point) is 0.66 px on shot01 under C2; the "
                "full pipeline is "
                "13.1 px. What remains is tracking and the ground-point proxy.",
                14,
                after=0,
            ),
        ],
    )
    stat(
        s,
        7.55,
        1.45,
        5.18,
        "2–3 → 0.35",
        "car sizes (√ of box area): median position error, C0 → C2, full-size shots with "
        "camera motion",
        size=40,
    )
    stat(
        s,
        7.55,
        3.05,
        5.18,
        "0 vs 44 of 44",
        "synthetic stops found: C0 finds none because the camera stops with "
        "the car; C1 and C2 find all 44, with no false alarm",
        size=40,
    )
    card(
        s,
        7.55,
        4.95,
        5.18,
        1.9,
        [
            label("Real stops: cases only", color="9A6B00", after=4),
            T(
                "The test shots hold 0 scorable target-car stops (we required 10), so RQ3's main "
                "result is synthetic. "
                "Case: Solberg's off-track stop is found by C1 and C2, missed by C0.",
                14,
                after=0,
            ),
        ],
        fill=YELLOW_TINT,
    )
    s.notes = (
        "[about 0:50]\nRQ2: how much does compensation reduce position error? Against annotated "
        "tyre-contact points, the median error drops from two to three car sizes without "
        "compensation to about a third of a car size with keyframe chaining. The rest is not "
        "registration: with the annotated ground point, registration alone is 0.66 pixels on "
        "shot01, against 13 pixels for the full pipeline.\nRQ3, stops: without compensation "
        "none of the 44 synthetic stops is found, because the camera stops with the car. With "
        "C1 or C2 all 44 are found, with no false alarm. The real test shots hold no scorable "
        "stops, so on real footage we only show cases, such as Solberg's off-track stop."
    )
    return s


def slide_rq4() -> Slide:
    s = Slide()
    header(s, "Results  ·  RQ4 failures", "Where it breaks, and the warning signal")
    s.image(X0, 1.55, 6.6, 3.14, FIG["rq4"], radius=None, border=None, descr="RQ4 signal AUC")
    card(
        s,
        X0,
        4.85,
        6.6,
        2.0,
        [
            label("Can we tell in advance?", after=4),
            T(
                "The C2 residual flags registration failures: AUC 0.90 on synthetic data and 0.95 "
                "on the full-size "
                "test shots. Outlier counts do not transfer (0.06). Only 9 real failures, all "
                "from one shot: "
                "directional evidence.",
                14,
                after=0,
            ),
        ],
    )
    s.text(
        7.55,
        1.5,
        5.18,
        0.36,
        label("Breakpoints  ·  synthetic, one factor at a time", after=0),
        inset=0,
        name="Label",
    )
    rows = [
        ["Factor", "C1 breaks at", "C2 breaks at"],
        ["Image noise σ", "12", "32"],
        ["Blur", "24 px", "40 px"],
        ["Zoom rate", "0.05 /s", "0.2 /s"],
        ["Rotation", "6 °/s", "no break"],
        ["Camera jitter", "× 40", "× 40"],
    ]
    s.table(7.55, 1.92, [2.18, 1.5, 1.5], rows, row_h=0.36, body_size=14, header_fill="2E3A45")
    s.text(
        7.55,
        4.15,
        5.18,
        0.5,
        T(
            "C3 never broke in the tested range; the stop rule never broke first.",
            12,
            color=SLATE,
            after=0,
        ),
        inset=0,
        name="Note",
    )
    card(
        s,
        7.55,
        4.85,
        5.18,
        2.0,
        [
            label("Real failures  ·  20 keyframes", color=ORANGE, after=4),
            T(
                "Full-size dev 4, test 9 (all during pans on track_parking), kart 7 (zoom plus "
                "parallax). As H3 "
                "predicted: pans, zoom and parallax.",
                14,
                after=0,
            ),
        ],
    )
    s.notes = (
        "[about 0:50]\nRQ4: when does the pipeline fail, and can we tell in advance? In the "
        "synthetic sweeps, frame-to-frame chaining breaks much earlier than keyframe chaining, "
        "for example at a zoom rate of 0.05 per second instead of 0.2, and the stop rule never "
        "broke first.\nOn real footage, failures concentrate in pans, zoom and parallax, as "
        "hypothesis H3 predicted.\nThe best warning signal is the C2 residual, with an AUC of "
        "0.90 on synthetic data and 0.95 on the full-size test shots. But it rests on only "
        "nine real failures from one shot, so it is directional evidence; outlier counts do "
        "not transfer at all."
    )
    return s


def slide_takeaways() -> Slide:
    s = Slide()
    header(s, "Conclusions", "Take-home points and limitations")
    points = [
        (
            "Anchor or use keyframes",
            "Frame-to-frame chaining drifts 3–87 px on real shots; keyframe chaining stays near "
            "the annotation floor.",
        ),
        (
            "Compensate before you measure",
            "Position error falls from 2–3 car sizes to about a third of one; the rest is "
            "tracking, not registration.",
        ),
        (
            "Without compensation, stops vanish",
            "In follow shots the camera stops with the car: recall 0 vs 1.00 on synthetic stops.",
        ),
        (
            "Watch the C2 residual",
            "It warns of registration failure on both synthetic and real footage.",
        ),
    ]
    for i, (h, b) in enumerate(points):
        y = 1.55 + i * 1.33
        badge(s, X0, y + 0.05, str(i + 1), d=0.5)
        s.text(
            X0 + 0.75,
            y,
            5.9,
            1.25,
            [T(h, 16, bold=True, after=3), T(b, 14, color=SLATE, after=0)],
            inset=0,
            name="Point",
        )
    card(
        s,
        7.55,
        1.55,
        5.18,
        5.3,
        [label("Limitations", color=SLATE, after=10)]
        + [
            T(t, 15, bullet="•", bullet_color=SLATE, after=14)
            for t in [
                "Real ground truth was drafted and reviewed by AI, not checked point by point by "
                "a person",
                "Few test shots: 2 full-size (one at the dev venue, IMS) and 1 kart",
                "No scorable real stops: RQ3's main result is synthetic",
                "No metric calibration: speeds in reference px/s and car sizes",
                "Planar ground: parallax is measured, not modelled",
            ]
        ],
    )
    s.notes = (
        "[about 0:45]\n"
        "Four take-home points. One: anchor or use keyframes; frame-to-frame chaining drifts by 3 "
        "to 87 pixels on "
        "real shots. Two: compensate before you measure; position error falls to about a third of "
        "a car size, "
        "and what remains is tracking. Three: without compensation, stops in follow shots simply "
        "vanish. Four: "
        "the keyframe-chain residual is a useful early warning.\n"
        "The limitations: the real ground truth was drafted and reviewed by AI, not checked point "
        "by point by a "
        "person; there are few test shots, one at the development venue; no scorable real stops; "
        "no metric "
        "calibration; and parallax is not modelled."
    )
    return s


def slide_upcoming() -> Slide:
    s = Slide()
    header(s, "Upcoming work", "Next week: who does what before the final report")
    s.shape(X0 + 0.4, 2.37, W0 - 0.8, 0.05, "rect", "C5CED6", name="Timeline")
    plan = [
        (
            "Dec 9–11",
            "Check the AI ground truth",
            "Re-annotate a random sample of keyframes by hand to put an error bar on the "
            "AI-reviewed labels.",
            "an AI-vs-hand error for each label type",
            [1],
        ),
        (
            "Dec 11–14",
            "Write the final report",
            "Methods, every result with its limitations, and an appendix on how AI was used.",
            "a complete draft",
            [0],
        ),
        (
            "Dec 14–16",
            "Finish the figures",
            "Blur spectators; add per-shot drift curves and failure examples.",
            "every report figure final",
            [1],
        ),
        (
            "Dec 16–18",
            "Stretch goal, then submit",
            "Metric speeds on shot01 (Yuxuan); proof-reading and submission by Dec 18 (Tong "
            "Xiaoxing).",
            "report submitted",
            [0, 1],
        ),
    ]
    for i, (d, h, b, done, owners) in enumerate(plan):
        x = X0 + i * 3.094
        s.text(x, 1.7, 2.8, 0.4, T(d, 14, bold=True, color=GREEN, after=0), inset=0, name="Date")
        s.shape(x + 0.05, 2.22, 0.34, 0.34, "ellipse", GREEN, name="Node")
        card(
            s,
            x,
            2.8,
            2.8,
            3.4,
            [
                T(h, 16, bold=True, after=6),
                T(b, 14, color=SLATE, after=12),
                label("Done when", size=11, after=2),
                T(done, 14, after=10),
                label("Owner", size=11, color=SLATE, after=2),
                *[T(TEAM[o], 14, bold=True, color=(GREEN, BLUE)[o], after=0) for o in owners],
            ],
        )
    s.text(
        X0,
        6.4,
        W0,
        0.45,
        T("The final report is due on December 18.", 14, color=SLATE, after=0),
        inset=0,
        name="Note",
    )
    s.notes = (
        "[about 0:30]\nNext week, Tong Xiaoxing puts an error bar on the AI-reviewed ground "
        "truth by re-annotating a random sample of keyframes by hand, and then finishes the "
        "figures, including blurring spectators. Yuxuan Wei writes the final report, with "
        "every result and its limitations and an appendix on how AI was used, and tries metric "
        "speeds as a stretch goal. Tong Xiaoxing proof-reads and submits it by December 18."
    )
    return s


def slide_learning() -> Slide:
    s = Slide()
    header(s, "Learning curve", "What we learned along the way")
    lessons = [
        (
            "Drift lives in the chain, not the step",
            "0.02 px per step looked harmless; after 720 frames it was 13.9 px. Test whole chains,"
            " not single pairs.",
        ),
        (
            "Separate the error sources",
            "Scoring registration alone against the full pipeline showed the remaining error is "
            "tracking.",
        ),
        (
            "Freeze the test set, then audit it",
            "Test shots only ever ran with frozen parameters, every run logged; still, one "
            "'unseen' shot was the dev "
            "venue.",
        ),
        (
            "Make every number reproducible",
            "One command per table and a code fingerprint on every output; the demo reproduces "
            "the files byte for byte.",
        ),
        (
            "AI help needs independent checks",
            "AI drafts sped up code and annotation, but blind checks still caught wrong points: "
            "verify and disclose.",
        ),
        (
            "Scope to the minimum viable result",
            "We finished Level 2 before any extension; real stops were too few, so RQ3 honestly "
            "stays synthetic.",
        ),
    ]
    for i, (h, b) in enumerate(lessons):
        x, y = X0 + (i % 3) * 4.143, 1.55 + (i // 3) * 2.72
        card(s, x, y, 3.85, 2.5, [])
        badge(s, x + 0.2, y + 0.22, str(i + 1), d=0.42)
        s.text(
            x + 0.78,
            y + 0.15,
            2.9,
            0.58,
            T(h, 15, bold=True, after=0, line=0.95),
            inset=0,
            anchor="ctr",
            name="Card title",
        )
        s.text(
            x + 0.2, y + 0.88, 3.45, 1.55, T(b, 14, color=SLATE, after=0), inset=0, name="Card text"
        )
    s.notes = (
        "[about 0:35]\nWhat did we learn? Drift lives in the chain, not in a single step, so "
        "test whole chains. Separate the error sources before optimising. Freeze the test set, "
        "then audit it: one shot we believed was new was filmed at the development venue. Make "
        "every number reproducible; the demo reproduced our files byte for byte. AI help needs "
        "independent checks and honest disclosure. And reach the main milestone before any "
        "extension."
    )
    return s


def slide_close() -> Slide:
    s = Slide(bg=INK)
    s.text(
        X0,
        1.3,
        8.2,
        1.0,
        T("Thank you", 48, bold=True, color="FFFFFF", after=0),
        inset=0,
        name="Title",
    )
    s.text(
        X0,
        2.3,
        8.2,
        0.5,
        T("Questions are welcome.", 20, color=MUTED, after=0),
        inset=0,
        name="Subtitle",
    )
    s.text(
        X0,
        3.1,
        8.2,
        1.2,
        T(
            "Register to a fixed reference first; then trajectories, speeds and stops become "
            "measurable.",
            22,
            color="FFFFFF",
            after=0,
        ),
        inset=0,
        name="Takeaway",
    )
    s.image(8.95, 1.3, 3.78, 2.13, FIG["review"], border=None, descr="Review video frame")
    card(
        s,
        X0,
        4.2,
        W0,
        1.25,
        [
            label("Project on GitHub", size=11, after=4),
            Para([repo_link(s, 22)], None, None, "l", 6),
            T(
                "Code, configs, annotations, the test-run log and the project records; start "
                "with README.md.",
                14,
                color=MUTED,
                after=0,
            ),
        ],
        fill=DARKCARD,
    )
    card(
        s,
        X0,
        5.6,
        W0,
        1.45,
        [
            label("AI use", size=11, after=4),
            T(
                "Code, annotation drafts and their review were done with Claude (Anthropic) under "
                "Yuxuan Wei's direction; the slides and speaker notes were also drafted with "
                "Claude. "
                "Real-data ground truth is AI-drafted and AI-reviewed; every step is logged in "
                "the project records.",
                14,
                color=MUTED,
                after=6,
            ),
            T(
                "Footage: Pexels License, and online material whose authors allow its use.",
                12,
                color="9AA5B1",
                after=0,
            ),
        ],
        fill=DARKCARD,
    )
    s.notes = (
        "[about 0:15]\nThank you for watching. All our code, annotations and project records "
        "are on GitHub, at the link on this slide, next to the AI-use statement."
    )
    return s


def build(qa: bool) -> list[Slide]:
    slides = [
        slide_title(),
        slide_meet_team(),
        slide_overview(),
        slide_hard_scope(),
        slide_approach(),
        slide_algorithms(),
        slide_demo(qa),
        slide_rq1(),
        slide_rq2_rq3(),
        slide_rq4(),
        slide_takeaways(),
        slide_upcoming(),
        slide_learning(),
        slide_close(),
    ]
    for n, s in enumerate(slides, 1):
        if s.bg != INK:  # the dark title and closing slides carry no number
            slide_number(s, n)
    return slides


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--qa", metavar="DIR", help="write one single-slide deck per slide (video as a still)"
    )
    ap.add_argument("--out", default=str(OUT / "EECE5639_aerial_racing_tracking.pptx"))
    args = ap.parse_args()
    missing = [str(p) for p in FIG.values() if not p.exists()]
    if missing:
        sys.exit("missing inputs: " + ", ".join(missing))
    meta = dict(
        theme=THEME, title="Tracking race cars from a moving aerial camera", author=", ".join(TEAM)
    )
    if args.qa:
        d = Path(args.qa)
        d.mkdir(parents=True, exist_ok=True)
        for i, s in enumerate(build(qa=True), 1):
            write_pptx(d / f"slide{i:02d}.pptx", [s], **meta)
        print(f"{i} single-slide decks in {d}")
        return
    write_pptx(Path(args.out), build(qa=False), **meta)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
