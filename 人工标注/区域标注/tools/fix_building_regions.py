"""Relabel buildings, roofs and stands drawn as parking_paddock to fixed_scene (helper, 2026-10-18).

    python 人工标注/region_segmentation/tools/fix_building_regions.py           # dry run
    python 人工标注/region_segmentation/tools/fix_building_regions.py --apply   # reopen + add

The dry run only checks and writes change images; --apply reopens the frames and adds the shapes.

User rule (2026-10-18): buildings, roofs and walls are fixed_scene, also inside the paddock. Only
pixels that are parking_paddock now AND fall inside a building outline change; every other pixel
stays as reviewed. The outlines were placed by an AI assistant from zoomed frame views (no model):
- hua2: the garage / pit building (roof with AC units, rooftop seating, garage fronts down to the
  garage doors) and the tower building with the round tower on the left, drawn on frame 0 and
  shifted with the measured camera offsets (tools/make_hua2_drafts.py).
- shot01: the low stands top left of the left paddock and the stand piece below them, and the
  small walled enclosure, drawn on frame 0; the green-roofed building in the bottom paddock, drawn
  on frame 552; both carried to the other frames with the video's homography (H_C2 in
  outputs/reinit_eval/reference/shot01_front_end_v2.npz). The tall Gainbridge sign structure
  (frames 372 / 432 / 552) and the booth beside it (552) are drawn on each frame (a ground-plane
  homography would misplace a tall structure).
Frames are reopened (history says why) and saved as draft_pending_review: NOT reviewed. Only the
user can approve them again (scripts/annotate_regions.py --approve).
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from aerialrace import regions as R
from aerialrace.region_store import VideoDir

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
WHO = "Claude (AI revision)"
SOURCE = "ai_revision:claude_buildings_20261018"
WHY = ("user rule 2026-10-18: buildings, roofs and walls are fixed_scene; building areas drawn "
       "as parking_paddock are relabelled (only those pixels)")  # fmt: skip
PARK, FIXED = R.BY_NAME["parking_paddock"].id, R.BY_NAME["fixed_scene"].id

HUA2_BUILDING = [  # frame 0
    (110, 0), (1352, 0), (1352, 200), (1405, 172), (2560, 172), (2562, 155), (3127, 155),
    (3127, 165), (3462, 165), (3462, 150), (3840, 150), (3840, 555), (3462, 555), (3462, 540),
    (3127, 540), (3127, 573), (1300, 573), (1300, 600), (1240, 600), (1240, 595), (345, 595),
    (345, 500), (255, 500), (255, 385), (110, 385),
]  # fmt: skip
HUA2_TOWER = [
    (216 + 131 * np.cos(a), 525 + 131 * np.sin(a))
    for a in np.linspace(0, 2 * np.pi, 48, endpoint=False)
]
SHOT01 = {  # name -> (frame drawn on, outline)
    "low stands top left of the left paddock":
        (0, [(0, 497), (745, 503), (745, 515), (715, 560), (0, 548)]),
    "stand piece below the low stands":
        (0, [(165, 568), (392, 575), (392, 625), (345, 640), (120, 632), (120, 612)]),
    "small walled enclosure in the left paddock":
        (0, [(455, 705), (522, 705), (518, 768), (437, 770), (436, 735)]),
    "green-roofed building in the bottom paddock":
        (552, [(965, 1772), (1655, 1764), (1662, 1890), (985, 1902), (962, 1900)]),
}  # fmt: skip
GB = "Gainbridge sign structure"
PER_FRAME = {  # frame -> [(name, outline)] drawn on that frame
    372: [(GB, [(1824, 2108), (1870, 2088), (1922, 2160), (1830, 2160)])],
    432: [(GB, [(1832, 2016), (1876, 2004), (1940, 2080), (2000, 2160), (1846, 2160),
                (1836, 2080)])],
    552: [(GB, [(1930, 1855), (1985, 1847), (2030, 1915), (2122, 2022), (2122, 2160),
                (1995, 2160), (1955, 2050), (1945, 1950)]),
          ("booth beside the Gainbridge structure",
           [(2122, 2022), (2328, 2020), (2328, 2160), (2122, 2160)])],
}  # fmt: skip


def hua2_outlines(frame: int) -> list[tuple[str, np.ndarray]]:
    spec = importlib.util.spec_from_file_location("m", ROOT / "tools" / "make_hua2_drafts.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    dys, dx = m.SHIFT[frame]
    return [("garage / pit building, rooftop seating and the tower building (left)",
             np.array(m.shifted(HUA2_BUILDING, dys, dx))),
            ("round tower (left)", np.array(m.shifted(HUA2_TOWER, dys, dx)))]  # fmt: skip


def shot01_outlines(frame: int) -> list[tuple[str, np.ndarray]]:
    H = np.load(PROJECT / "outputs/reinit_eval/reference/shot01_front_end_v2.npz")["H_C2"]

    def carry(pts, a, b):
        p = np.c_[np.array(pts, float), np.ones(len(pts))] @ H[a].T @ np.linalg.inv(H[b]).T
        return p[:, :2] / p[:, 2:]

    out = [(name, carry(pts, f0, frame)) for name, (f0, pts) in SHOT01.items()]
    out += [(name, np.array(pts, float)) for name, pts in PER_FRAME.get(frame, [])]
    return out


def new_shapes(mask: np.ndarray, outlines) -> list[dict]:
    """Building outline AND parking now -> fixed_scene polygons (exact pixel sets)."""
    shapes = []
    for note, poly in outlines:
        m = np.zeros(mask.shape, np.uint8)
        cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
        m &= (mask == PARK).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            if cv2.contourArea(c) < 200:
                continue
            shapes.append(
                {
                    "label": "fixed_scene",
                    "points": c.reshape(-1, 2).astype(float).tolist(),
                    "source": SOURCE,
                    "note": f"{note}: building, was parking_paddock (user rule 2026-10-18)",
                }
            )
    return shapes


def tint(img: np.ndarray, changed: np.ndarray, add: list[dict], outl) -> np.ndarray:
    vis = img.copy()
    col = np.array(R.CLASSES[FIXED].colour)
    vis[changed] = (0.45 * vis[changed] + 0.55 * col).astype(np.uint8)
    for s in add:
        pts = np.round(np.array(s["points"])).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], True, (0, 255, 255), 4)
    for _, poly in outl:
        cv2.polylines(vis, [np.round(poly).astype(np.int32).reshape(-1, 1, 2)], True, (255,) * 3, 2)
    return cv2.resize(vis, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "review_20261018_buildings"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan, summary = [], []
    for key in ("hua2", "shot01"):  # 1) compute and check everything; save nothing yet
        vd = VideoDir(ROOT, key)
        for f in vd.frames():
            rec = vd.record(f)
            before = R.rasterise(rec)
            outl = hua2_outlines(f) if key == "hua2" else shot01_outlines(f)
            add = new_shapes(before, outl)
            changed = before != R.rasterise(dict(rec, shapes=rec["shapes"] + add))
            after_ok = (before == PARK) & changed  # every change is parking -> fixed_scene
            bad = int((changed & ~after_ok).sum())
            row = {
                "video": key, "frame": f, "status_before": rec["status"],
                "new_polygons": len(add), "pixels_parking_to_fixed": int(changed.sum()),
                "share_of_frame_pct": round(100 * changed.mean(), 2),
                "other_pixels_changed": bad,
                "parts": sorted({s["note"].split(":")[0] for s in add}),
            }  # fmt: skip
            summary.append(row)
            print(json.dumps(row, ensure_ascii=False))
            if bad:
                raise SystemExit(f"{key} {f}: {bad} non-parking pixels would change; nothing saved")
            img = cv2.imread(str(vd.frame_path(f)))
            cv2.imwrite(str(out / f"{key}_{f:06d}_change.jpg"), tint(img, changed, add, outl))
            plan.append((vd, rec, add, int(changed.sum())))
    text = json.dumps(summary, ensure_ascii=False, indent=1)
    (out / "summary.json").write_text(text, encoding="utf-8")
    if not args.apply:
        return 0
    for vd, rec, add, n in plan:  # 2) reopen and save as drafts for the user's review
        if not add:
            continue
        R.reopen(rec, WHO, WHY)
        rec["shapes"] = rec["shapes"] + add
        rec["status"] = R.DRAFT
        rec["history"].append({
            "time": R.now(), "who": WHO,
            "what": f"{len(add)} fixed_scene polygons added on top (buildings formerly "
                    "parking_paddock); needs the user's review",
        })  # fmt: skip
        vd.save(rec, WHO, f"reopened; buildings parking_paddock -> fixed_scene ({n} px); {R.DRAFT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
