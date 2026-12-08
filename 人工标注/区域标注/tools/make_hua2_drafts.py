"""hua2 AI region drafts (helper): polygons drawn on frame 0, shifted to the other frames.

    python 人工标注/region_segmentation/tools/make_hua2_drafts.py
    python 人工标注/region_segmentation/tools/apply_ai_drafts.py --video hua2 --keep-existing

The camera is nearly fixed: each frame gets the frame-0 polygons shifted by its measured offset
(dy fitted linearly along x on the pit-wall line at x = 1300 / 2300 / 3750, dx from phase
correlation; at most ~21 px). Edges from column / row colour probes on frame 0. The pit lane
(between the garage work strip and the pit wall, where the cars drive) is TRACK and the work
strip above it is PIT, as the user asked on 2026-10-18; the split is the pit lane's inner white
line (y ~1047 on frame 0). The polygons reviewed on 2026-10-17 are kept on top by
apply_ai_drafts.py --keep-existing. Output: <root>/hua2/ai_draft_polygons.yaml (AI draft).
"""

from pathlib import Path

import numpy as np
import yaml

SPLIT = 1047  # pit lane's inner white line (frame 0): above = garage work strip, below = pit lane
BASE = [
    (
        "uncertain",
        "base: narrow dark strip between the track line and the grass (wall shadow / "
        "kerb: unclear), walkway in front of the stands, small lawns between the canopies, "
        "shadowed area at the far left",
        [[0, 0], [3840, 0], [3840, 2160], [0, 2160]],
    ),
    (
        "pit",
        "garage work strip and the pit-entry area left of the garages, down to the pit "
        "lane's inner white line",
        [[0, 780], [3840, 780], [3840, SPLIT], [0, SPLIT]],
    ),
    (
        "track",
        "pit lane (the lanes where the cars drive and queue), from its inner white line "
        "to the pit wall: track at the user's request (2026-10-18)",
        [[0, SPLIT], [3840, SPLIT], [3840, 1214], [2300, 1206], [0, 1206]],
    ),
    (
        "fixed_scene",
        "pit wall (the wall itself)",
        [[0, 1206], [2300, 1206], [3840, 1214], [3840, 1235], [2300, 1241], [0, 1242]],
    ),
    (
        "track",
        "main straight with the empty grid boxes (incl. the wall's shadow on it), down to "
        "the white edge line",
        [
            [0, 1242],
            [2300, 1241],
            [3840, 1235],
            [3840, 1576],
            [3300, 1572],
            [2300, 1555],
            [1300, 1555],
            [0, 1556],
        ],
    ),
    (
        "runoff_grass",
        "grass strip between the track and the walkway",
        [
            [0, 1615],
            [1300, 1585],
            [2300, 1586],
            [3300, 1607],
            [3840, 1608],
            [3840, 1655],
            [3300, 1640],
            [2300, 1638],
            [1300, 1638],
            [0, 1648],
        ],
    ),
    (
        "fixed_scene",
        "grandstands (seats and roof structure)",
        [
            [0, 1725],
            [1300, 1714],
            [2300, 1693],
            [3030, 1693],
            [3030, 1778],
            [3840, 1778],
            [3840, 2160],
            [0, 2160],
        ],
    ),
    (
        "fixed_scene",
        "start / finish gantry pole at the track edge",
        [[745, 1520], [860, 1520], [860, 1630], [745, 1630]],
    ),
]
# frame -> ((dy at x = 1300, 2300, 3750), dx)
SHIFT = {
    0: ((0, 0, 0), 0.0),
    336: ((0, 4, 9), 0.7),
    648: ((7, 9, 12), 4.1),
    816: ((13, 14, 16), 3.8),
    1056: ((-2, 5, 14), 8.7),
    1104: ((4, 11, 21), -5.3),
}
XS = np.array([1300, 2300, 3750], float)


def shifted(pts, dys, dx):
    b, a = np.polyfit(XS, np.array(dys, float), 1)
    out = []
    for x, y in pts:
        nx = float(np.clip(x + dx, 0, 3839)) if 0 < x < 3840 else float(x if x == 0 else 3839)
        ny = (
            float(np.clip(y + a + b * x, 0, 2159)) if 0 < y < 2160 else float(y if y == 0 else 2159)
        )
        out.append([round(nx, 1), round(ny, 1)])
    return out


def main() -> None:
    frames = {
        f: [
            {"label": lab, "note": note, "points": shifted(pts, dys, dx)} for lab, note, pts in BASE
        ]
        for f, (dys, dx) in SHIFT.items()
    }
    header = "".join(f"# {line}\n" for line in __doc__.strip().splitlines())
    header += "# Status: draft_pending_review. NOT ground truth until a person reviews it.\n"
    out = Path(__file__).resolve().parents[1] / "hua2" / "ai_draft_polygons.yaml"
    out.write_text(
        header + yaml.safe_dump({"frames": frames}, allow_unicode=True, sort_keys=False, width=120),
        encoding="utf-8",
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
