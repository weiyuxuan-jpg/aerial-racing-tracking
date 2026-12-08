"""Apply the user's region decisions of 2026-10-18 to hua2 and shot01 (helper).

    python 人工标注/region_segmentation/tools/apply_user_decisions_20261018.py          # dry run
    python 人工标注/region_segmentation/tools/apply_user_decisions_20261018.py --apply  # write

Decisions (user, in chat, 2026-10-18; to be applied without asking again):
- hua2, all 6 frames: band E (the two lanes with the cars) stays track; band B (the asphalt in
  front of the garage doors, y 573-780 on frame 0, incl. the upper part of the left plaza) becomes
  pit; the plaza on the left of band C becomes pit (it already is). In practice: in band B every
  parking_paddock or uncertain pixel becomes pit (the uncertain ones are a <= 11 px seam between
  the 2026-10-17 paddock polygon, which did not follow the camera, and the shifted pit strip), and
  the few parking_paddock pixels the same unshifted polygon painted over the top of band C become
  pit (band C is pit). Buildings (fixed_scene) inside band B stay fixed_scene.
- shot01: inside the top-right car-park polygon (race-area zone top_right_car_park), only pixels
  that clearly belong to trees go from parking_paddock to fixed_scene. Tree crowns were outlined
  by an AI assistant on contrast-enhanced, zoomed views of each frame (no model). Crown interior
  (outline shrunk by 4 px) -> fixed_scene; a 4 px band on either side of the outline -> uncertain
  where the pixel looks like vegetation (edge not clear); car park, roads, lawns, the planted
  island and asphalt stay parking_paddock.
Each affected frame was approved (buildings) earlier the same day; it is reopened with the reason,
changed, and approved again for Yuxuan Wei with a note that says what was applied and that the
user decided it in chat. Only the pixels above change; the script checks this before saving.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from aerialrace import regions as R
from aerialrace.region_store import VideoDir

ROOT = Path(__file__).resolve().parents[1]
WHO = "Claude (applying the user's decision)"
SOURCE = "ai_revision:user_decision_20261018"
REVIEWER, REVIEW_DATE = "Yuxuan Wei", "2026-10-18"
PARK, PIT = R.BY_NAME["parking_paddock"].id, R.BY_NAME["pit"].id
FIXED, UNC = R.BY_NAME["fixed_scene"].id, R.UNCERTAIN
EDGE = 4  # px: crown edge band marked uncertain on either side of the outline

TREES = {  # shot01 frame -> tree-crown outlines (pixels of that frame)
    0: [
        [(3530, 0), (3605, 0), (3605, 30), (3590, 50), (3560, 55), (3530, 50)],
        [(3640, 0), (3720, 0), (3718, 25), (3690, 40), (3655, 38), (3640, 25)],
        [(3535, 100), (3600, 100), (3610, 150), (3650, 155), (3700, 150), (3710, 170),
         (3700, 200), (3670, 225), (3620, 238), (3570, 235), (3545, 220), (3535, 180)],
        [(3678, 105), (3720, 100), (3722, 150), (3690, 158)],
        [(3705, 70), (3760, 58), (3840, 55), (3840, 120), (3800, 130), (3790, 160), (3755, 165),
         (3730, 150), (3708, 120)],
        [(3612, 275), (3660, 268), (3690, 285), (3690, 320), (3640, 330), (3612, 310)],
    ],
    192: [
        [(3395, 0), (3575, 0), (3570, 40), (3555, 75), (3540, 100), (3480, 105), (3430, 100),
         (3400, 85)],
        [(3482, 148), (3522, 140), (3540, 160), (3535, 195), (3500, 200), (3482, 180)],
        [(3690, 232), (3760, 225), (3840, 228), (3840, 270), (3690, 270)],
    ],
    312: [
        [(3418, 38), (3450, 32), (3465, 50), (3460, 75), (3430, 78), (3415, 60)],
        [(3605, 105), (3650, 98), (3700, 105), (3705, 130), (3650, 135), (3610, 130)],
    ],
    372: [
        [(3395, 0), (3445, 0), (3445, 22), (3420, 30), (3398, 20)],
        [(3590, 62), (3640, 55), (3700, 62), (3705, 100), (3640, 105), (3595, 95)],
    ],
    432: [
        [(3515, 15), (3560, 8), (3640, 15), (3645, 45), (3600, 70), (3530, 70), (3515, 45)],
    ],
}  # fmt: skip


def fill(shape, polys) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(np.asarray(p, float)).astype(np.int32).reshape(-1, 1, 2)], 1)
    return m > 0


def hua2_target(f: int, mask: np.ndarray) -> np.ndarray:
    spec = importlib.util.spec_from_file_location("m", ROOT / "tools" / "make_hua2_drafts.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    dys, dx = m.SHIFT[f]
    band_b = fill(mask.shape, [m.shifted([(0, 573), (3840, 573), (3840, 780), (0, 780)], dys, dx)])
    band_c = fill(
        mask.shape, [m.shifted([(0, 780), (3840, 780), (3840, 1047), (0, 1047)], dys, dx)]
    )
    t = mask.copy()
    t[band_b & ((mask == PARK) | (mask == UNC))] = PIT
    t[band_c & ~band_b & (mask == PARK)] = PIT
    return t


def shot01_target(f: int, mask: np.ndarray, img: np.ndarray, rec: dict) -> np.ndarray:
    zone = rec["shapes"][2]
    assert "top_right_car_park" in zone["note"], zone["note"]
    inzone = fill(mask.shape, [zone["points"]]) & (mask == PARK)
    t = mask.copy()
    if f not in TREES:
        return t
    crowns = fill(mask.shape, TREES[f]).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EDGE + 1, 2 * EDGE + 1))
    core = cv2.erode(crowns, k) > 0
    band = (cv2.dilate(crowns, k) > 0) & ~core
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    veg = (hsv[..., 1] >= 35) & (hsv[..., 2] < 200)  # asphalt / concrete are grey and bright
    t[inzone & core] = FIXED
    t[inzone & band & veg] = UNC
    return t


def shapes_to(before: np.ndarray, target: np.ndarray, note: str) -> list[dict]:
    """Polygons that, painted on top in order, turn ``before`` into ``target`` exactly."""
    shapes, cur = [], before.copy()
    for _ in range(6):
        diff = cur != target
        if not diff.any():
            return shapes
        for c in np.unique(target[diff]):
            m = (diff & (target == c)).astype(np.uint8)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in cs:
                pts = cnt.reshape(-1, 2)
                if len(pts) < 3:  # rasterise() skips shapes with < 3 points: repeat the last one
                    pts = np.vstack([pts] + [pts[-1:]] * (3 - len(pts)))
                cv2.fillPoly(cur, [pts.reshape(-1, 1, 2)], int(c))
                shapes.append(
                    {"label": R.CLASSES[int(c)].name if c != R.UNLABELLED else "unlabelled",
                     "points": pts.astype(float).tolist(), "source": SOURCE, "note": note}
                )  # fmt: skip
    raise SystemExit("could not reproduce the target mask with polygons; nothing saved")


def diff_image(img, before, after, key, f) -> np.ndarray:
    ch = before != after
    ys, xs = np.where(ch)
    m = 60
    x0, x1 = max(0, xs.min() - m), min(img.shape[1], xs.max() + m)
    y0, y1 = max(0, ys.min() - m), min(img.shape[0], ys.max() + m)
    a = R.overlay(img, before)[y0:y1, x0:x1]
    b = R.overlay(img, after)[y0:y1, x0:x1]
    d = img[y0:y1, x0:x1].copy() // 2
    for c in np.unique(after[ch]):
        sel = ch[y0:y1, x0:x1] & (after[y0:y1, x0:x1] == c)
        d[sel] = R.CLASSES[int(c)].colour
    s = min(1.0, 1900 / (3 * (x1 - x0)))
    panels = []
    for name, p in (("before", a), ("after", b), ("changed pixels (new class colour)", d)):
        p = cv2.resize(p, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        head = np.full((30, p.shape[1], 3), 255, np.uint8)
        cv2.putText(
            head, f"{key} {f}: {name}", (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1
        )
        panels.append(np.vstack([head, p, np.full((4, p.shape[1], 3), 255, np.uint8)]))
    row = np.hstack([np.hstack([p, np.full((p.shape[0], 6, 3), 255, np.uint8)]) for p in panels])
    return np.vstack([row, R.legend(row.shape[1])])


NOTES = {
    "hua2": "hua2 band B (asphalt in front of the garage doors, incl. the upper part of the left "
    "plaza) = pit, band C = pit, band E stays track: user decision 2026-10-18",
    "shot01": "shot01 top-right car park: tree crowns -> fixed_scene, unclear crown edges -> "
    "uncertain; car park, roads and lawns unchanged: user decision 2026-10-18",
}
APPROVAL = {
    "hua2": "classes decided by the user in chat 2026-10-18 (E track, B pit, left plaza of C pit); "
    "applied by Claude at the user's request and recorded as reviewed on the user's instruction",
    "shot01": "user decided in chat 2026-10-18 that only clear tree pixels in the top-right car "
    "park become fixed_scene (unclear edges uncertain) and pre-approved this change; crowns "
    "outlined and applied by Claude; recorded as reviewed on the user's instruction",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "review_20261018_user_decisions"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan, rows = [], []
    for key in ("hua2", "shot01"):
        vd = VideoDir(ROOT, key)
        for f in vd.frames():
            rec = vd.record(f)
            img = cv2.imread(str(vd.frame_path(f)))
            before = R.rasterise(rec)
            if (before != R.load_mask(vd.mask_path(f))).any():
                raise SystemExit(f"{key} {f}: record and mask PNG differ; nothing saved")
            if key == "hua2":
                target = hua2_target(f, before)
            else:
                target = shot01_target(f, before, img, rec)
            add = shapes_to(before, target, NOTES[key])
            after = R.rasterise(dict(rec, shapes=rec["shapes"] + add))
            if (after != target).any():
                raise SystemExit(f"{key} {f}: polygons do not give the target; nothing saved")
            ch = before != after
            counts = {}
            for a, b in zip(before[ch].tolist(), after[ch].tolist(), strict=True):
                k = f"{R.CLASSES[a].name if a != 255 else 'unlabelled'}->{R.CLASSES[b].name}"
                counts[k] = counts.get(k, 0) + 1
            row = {"video": key, "frame": f, "status_before": rec["status"],
                   "reviewer_before": rec["reviewer"], "new_polygons": len(add),
                   "changed_pixels": int(ch.sum()), "changes": counts}  # fmt: skip
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
            if ch.any():
                cv2.imwrite(str(out / f"{key}_{f:06d}_before_after.jpg"),
                            diff_image(img, before, after, key, f))  # fmt: skip
                plan.append((vd, rec, add, row))
    (out / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), "utf-8")
    if not args.apply:
        return 0
    record = []
    for vd, rec, add, row in plan:
        js = hashlib.sha256(vd.json_path(rec["frame"]).read_bytes()).hexdigest()
        h_before = rec["mask_sha256"]
        R.reopen(rec, WHO, f"to apply the user's decision of 2026-10-18 ({NOTES[vd.key]})")
        rec["shapes"] = rec["shapes"] + add
        what = f"{len(add)} polygons added on top: {row['changes']}"
        rec["history"].append({"time": R.now(), "who": WHO, "what": what})
        vd.save(rec, WHO, f"reopened; applied user decision: {row['changes']}")
        R.approve(rec, REVIEWER, REVIEW_DATE, APPROVAL[vd.key])
        mask = vd.save(rec, REVIEWER, f"approved (reviewed) on {REVIEW_DATE}: {APPROVAL[vd.key]}")
        record.append({"video_key": vd.key, "frame": rec["frame"],
                       "mask_sha256_before": h_before, "json_sha256_before": js,
                       "mask_sha256_after": R.mask_sha256(mask),
                       "changes": json.dumps(row["changes"]), "status_after": rec["status"],
                       "reviewer": REVIEWER, "reviewed_on": REVIEW_DATE,
                       "note": APPROVAL[vd.key]})  # fmt: skip
    path = ROOT / "review_record_20261018_user_decisions_hua2_shot01.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(record[0]))
        w.writeheader()
        w.writerows(record)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
