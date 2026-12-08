"""Split detections of ONE video into inside / outside its race area, and draw both for review.

    python scripts/filter_race_area.py --dets DIR/detections.csv --out-dir OUT
        [--race-area configs/race_areas/<shot>.yaml]
        [--truth 人工标注/赛车标注/<shot>/annotations/car_boxes_draft.csv]
        [--frames-dir 人工标注/赛车标注/<shot>/frames] [--score 0.3] [--classes car]
        [--mosaic-frames 0 276 552] [--mode split|tag]

--mode tag (keep everything, only label it): no box is removed. It writes

  detections_tagged.csv  every input box, unchanged, plus ``zone`` ("in_area" or the excluded
                         zone it falls in), ``in_area``, the centre (cx, cy) and, for reference
                         coordinates, the centre in reference px
  truth_tagged.csv       every truth row plus ``zone`` and ``corners_outside`` ("no_box" for
                         placeholder rows of frames without a car)
  area_summary.json      counts by zone, class and frame (nothing deleted); the truth check
  frames/, area_candidate_mosaic.jpg   as below, outside boxes drawn as "OUT <zone> (kept)"

A truth box outside the area does not stop a tag run; it is listed, because it may be exactly a
car that left the track. Score the tagged boxes with scripts/eval_zones.py (full frame first).

--mode split (default, as before):

Without --race-area nothing is filtered: every box is kept and the summary says so. With an
area (aerialrace.race_area), a box is outside when its centre is; the input file is never
changed, and the two parts go to separate files:

  detections_in_area.csv       the boxes kept (same columns as the input)
  detections_outside_area.csv  the boxes removed, with the zone, the centre in frame px and (for
                               reference coordinates) in reference px
  area_summary.json            counts by zone, class and frame; the truth check
  truth_area_check.csv         per truth box: centre and corners in the area or not
  frames/<frame>.jpg           excluded zones shaded red; truth white; boxes >= --score of
                               --classes: kept green, removed orange (labelled with the zone)
  area_candidate_mosaic.jpg    (coords: reference) the zones on a mosaic of --mosaic-frames in
                               reference px, with a 100 px grid and numbered vertices

If any truth box's centre falls outside the area, the run stops with exit code 3 before writing
filtered detections (fix the area first): a race car that left the track must stay in the area.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from aerialrace import runinfo
from aerialrace.race_area import RaceAreaError, draw, load_race_area


def centres(df: pd.DataFrame) -> np.ndarray:
    return np.c_[df.x + df.w / 2, df.y + df.h / 2]


def to_ref(H, pts) -> np.ndarray:
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ np.asarray(H).T
    return p[:, :2] / p[:, 2:3]


def label_box(img, b, scale, colour, text, thick=2):
    x, y, w, h = (int(round(v * scale)) for v in b)
    cv2.rectangle(img, (x, y), (x + w, y + h), colour, thick)
    if text:
        cv2.putText(img, text, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(img, text, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)


def mosaic(area, frames_dir: Path, frames, truth, removed, kept_pts, out: Path) -> dict:
    """Warp the given frames into reference px, draw the zones with numbered vertices."""
    H = area.homographies
    corners = []
    imgs = {}
    for f in frames:
        img = cv2.imread(str(frames_dir / f"{f:06d}.jpg"))
        if img is None:
            continue
        imgs[f] = img
        h, w = img.shape[:2]
        corners.append(to_ref(H[f], [[0, 0], [w, 0], [w, h], [0, h]]))
    if not imgs:
        return {}
    c = np.vstack(corners)
    x0, y0 = int(np.floor(c[:, 0].min())) - 40, int(np.floor(c[:, 1].min())) - 40
    x1, y1 = int(np.ceil(c[:, 0].max())) + 40, int(np.ceil(c[:, 1].max())) + 40
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
    canvas = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    for f in sorted(imgs, reverse=True):  # the first frame ends on top
        wimg = cv2.warpPerspective(imgs[f], T @ H[f], (canvas.shape[1], canvas.shape[0]))
        m = wimg.any(2)
        canvas[m] = wimg[m]
    shade = canvas.copy()
    for z in area.exclude:
        cv2.fillPoly(shade, [np.round(z.polygon - [x0, y0]).astype(np.int32)], (0, 0, 140))
    canvas = cv2.addWeighted(shade, 0.35, canvas, 0.65, 0)
    for gx in range((x0 // 100 + 1) * 100, x1, 100):
        cv2.line(canvas, (gx - x0, 0), (gx - x0, canvas.shape[0]), (200, 200, 200), 1)
        if gx % 500 == 0:
            cv2.putText(canvas, str(gx), (gx - x0 + 4, 40), 0, 1.2, (255, 255, 0), 3)
    for gy in range((y0 // 100 + 1) * 100, y1, 100):
        cv2.line(canvas, (0, gy - y0), (canvas.shape[1], gy - y0), (200, 200, 200), 1)
        if gy % 500 == 0:
            cv2.putText(canvas, str(gy), (6, gy - y0 - 6), 0, 1.2, (255, 255, 0), 3)
    marks = ((removed, (0, 140, 255), 9), (kept_pts, (0, 0, 255), 7), (truth, (0, 255, 0), 6))
    for pts, colour, r in marks:
        for x, y in pts:
            cv2.circle(canvas, (int(x - x0), int(y - y0)), r, colour, -1)
    for z in area.exclude:
        poly = np.round(z.polygon - [x0, y0]).astype(np.int32)
        cv2.polylines(canvas, [poly], True, (0, 0, 255), 4)
        for k, (px, py) in enumerate(z.polygon):
            q = (int(px - x0), int(py - y0))
            cv2.circle(canvas, q, 10, (255, 255, 255), -1)
            text = f"{z.name[:12]}#{k} ({int(px)},{int(py)})"
            cv2.putText(canvas, text, (q[0] + 12, q[1] - 8), 0, 0.9, (0, 0, 0), 5)
            cv2.putText(canvas, text, (q[0] + 12, q[1] - 8), 0, 0.9, (255, 255, 255), 2)
    head = np.zeros((70, canvas.shape[1], 3), np.uint8)
    cv2.putText(
        head,
        f"{Path(area.path).name} [{area.status}] reference px, frames {sorted(imgs)} "
        "| red = excluded "
        "zone | green dot = truth centre | orange = removed box | red dot = kept box",
        (10, 45), 0, 1.1, (255, 255, 255), 2,
    )  # fmt: skip
    cv2.imwrite(str(out), cv2.resize(np.vstack([head, canvas]), None, fx=0.5, fy=0.5))
    return {"origin": [x0, y0], "size": [x1 - x0, y1 - y0], "frames": sorted(imgs)}


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dets", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--race-area", default=None, help="per-video race-area YAML (optional)")
    ap.add_argument("--truth", default=None)
    ap.add_argument("--frames-dir", default=None)
    ap.add_argument("--score", type=float, default=0.3, help="boxes drawn / counted at this score")
    ap.add_argument("--classes", default="car", help="classes drawn / counted at --score")
    ap.add_argument("--mosaic-frames", type=int, nargs="*", default=None)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--mode", choices=("split", "tag"), default="split")
    args = ap.parse_args()
    tag = args.mode == "tag"

    out = Path(args.out_dir)
    runinfo.configure(roots=[out.absolute()], args=args, inputs=[args.dets])
    dets = pd.read_csv(args.dets, encoding="utf-8-sig")
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    try:
        area = load_race_area(args.race_area)
    except RaceAreaError as e:
        print(f"RACE AREA UNUSABLE: {e}\nNothing was filtered.")
        return 2
    out.mkdir(parents=True, exist_ok=True)
    if area is None and tag:
        dets.assign(zone="no_race_area", in_area=pd.NA).to_csv(
            out / "detections_tagged.csv", index=False
        )
        note = "no race area configured: every box kept, zone = no_race_area"
        summary = {"race_area": None, "mode": "tag", "deleted": 0, "boxes": len(dets), "note": note}
        (out / "area_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(summary["note"])
        return 0
    if area is None:
        dets.to_csv(out / "detections_in_area.csv", index=False)
        pd.DataFrame(columns=[*dets.columns, "zone"]).to_csv(
            out / "detections_outside_area.csv", index=False
        )
        summary = {"race_area": None, "note": "no race area configured: every box kept",
                   "boxes": len(dets), "kept": len(dets), "removed": 0}  # fmt: skip
        (out / "area_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(summary["note"])
        return 0

    zone = []
    for f, g in dets.groupby("frame", sort=False):
        zone += list(zip(g.index, area.zone_of(int(f), centres(g)), strict=True))
    dets["zone"] = pd.Series(dict(zone))
    cx, cy = centres(dets).T
    dets["cx"], dets["cy"] = cx.round(1), cy.round(1)
    if area.homographies is not None:
        ref = np.vstack(
            [to_ref(area.homographies[int(f)], [[a, b]])
             for f, a, b in zip(dets.frame, cx, cy, strict=True)]
        ) if len(dets) else np.zeros((0, 2))  # fmt: skip
        dets["ref_x"], dets["ref_y"] = ref[:, 0].round(1), ref[:, 1].round(1)

    truth_rows, truth_ref = [], []
    if args.truth:
        truth_all = pd.read_csv(args.truth, encoding="utf-8-sig")
        truth = truth_all.dropna(subset=["x", "y", "w", "h"])
        for i, t in truth.iterrows():
            f = int(t.frame)
            corners = [[t.x, t.y], [t.x + t.w, t.y], [t.x + t.w, t.y + t.h], [t.x, t.y + t.h]]
            zc = area.zone_of(f, [[t.x + t.w / 2, t.y + t.h / 2]])[0]
            zk = area.zone_of(f, corners)
            truth_rows.append(
                {"frame": f, "truth_row": i, "x": t.x, "y": t.y, "w": t.w, "h": t.h,
                 "centre_zone": zc, "corners_outside": sum(z is not None for z in zk)}
            )  # fmt: skip
            if area.homographies is not None:
                truth_ref.append(to_ref(area.homographies[f], [[t.x + t.w / 2, t.y + t.h / 2]])[0])
        tdf = pd.DataFrame(truth_rows)
        tdf.to_csv(out / "truth_area_check.csv", index=False)
        bad = tdf[tdf.centre_zone.notna()] if len(tdf) else tdf
        if tag:
            zmap = tdf.set_index("truth_row") if len(tdf) else pd.DataFrame()
            tt = truth_all.copy()
            tt["zone"] = [
                "no_box"
                if i not in zmap.index
                else (
                    "in_area" if pd.isna(zmap.at[i, "centre_zone"]) else zmap.at[i, "centre_zone"]
                )
                for i in tt.index
            ]
            tt["corners_outside"] = [
                int(zmap.at[i, "corners_outside"]) if i in zmap.index else 0 for i in tt.index
            ]
            tt.to_csv(out / "truth_tagged.csv", index=False)
            if len(bad):
                print(f"NOTE: {len(bad)} truth box(es) lie in an excluded zone (kept, listed in "
                      "truth_tagged.csv): check whether a race car left the track there or the "
                      "zone is drawn too wide.")  # fmt: skip
        elif len(bad):
            print(f"TRUTH OUTSIDE AREA: {len(bad)} truth box(es) have their centre in an excluded "
                  f"zone; fix the area first:\n{bad.to_string()}")  # fmt: skip
            return 3

    removed = dets[dets.zone.notna()]
    kept = dets[dets.zone.isna()]
    if tag:
        tagged = dets.copy()
        tagged["in_area"] = tagged.zone.isna()
        tagged["zone"] = tagged.zone.fillna("in_area")
        tagged.to_csv(out / "detections_tagged.csv", index=False)
    else:
        kept[[c for c in kept.columns if c not in ("zone", "cx", "cy", "ref_x", "ref_y")]].to_csv(
            out / "detections_in_area.csv", index=False
        )
        removed.to_csv(out / "detections_outside_area.csv", index=False)
    op = dets[(dets.score >= args.score) & dets.label.isin(classes)]
    summary = {
        "race_area": area.path,
        "mode": args.mode,
        "deleted": 0 if tag else len(removed),
        "status": area.status,
        "coords": area.coords,
        "rule": area.rule,
        "zones": [{"name": z.name, "status": z.status, "reason": z.reason,
                   "polygon": z.polygon.tolist()} for z in area.exclude],  # fmt: skip
        "boxes": len(dets),
        "kept": len(kept),
        "removed": len(removed),
        "removed_by_zone": removed.zone.value_counts().to_dict(),
        "removed_by_label": removed.label.value_counts().head(15).to_dict(),
        f"at_score_{args.score}_{'+'.join(classes)}": {
            "boxes": len(op),
            "kept": int(op.zone.isna().sum()),
            "removed": int(op.zone.notna().sum()),
            "removed_by_zone": op[op.zone.notna()].zone.value_counts().to_dict(),
            "removed_by_frame": op[op.zone.notna()].frame.value_counts().sort_index().to_dict(),
        },
        "truth_check": None if not truth_rows else {
            "truth_boxes": len(truth_rows),
            "centre_outside": int(sum(r["centre_zone"] is not None for r in truth_rows)),
            "with_a_corner_outside": int(sum(r["corners_outside"] > 0 for r in truth_rows)),
        },
    }  # fmt: skip

    if args.frames_dir:
        (out / "frames").mkdir(exist_ok=True)
        tr = pd.DataFrame(truth_rows)
        for f in sorted(dets.frame.unique() if not len(tr) else tr.frame.unique()):
            img = cv2.imread(str(Path(args.frames_dir) / f"{int(f):06d}.jpg"))
            if img is None:
                continue
            s = min(1.0, args.width / img.shape[1])
            vis = draw(
                cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), area, int(f), s
            )
            for _, t in tr[tr.frame == f].iterrows() if len(tr) else []:
                label_box(vis, (t.x, t.y, t.w, t.h), s, (255, 255, 255), None, 1)
            for _, d in op[op.frame == f].iterrows():
                if pd.isna(d.zone):
                    label_box(vis, (d.x, d.y, d.w, d.h), s, (0, 220, 0), f"{d.score:.2f}", 1)
                else:
                    label_box(
                        vis,
                        (d.x, d.y, d.w, d.h),
                        s,
                        (0, 140, 255),
                        f"OUT {d.zone[:10]} {d.score:.2f}" + (" (kept)" if tag else ""),
                        2,
                    )
            n_out = int(((op.frame == f) & op.zone.notna()).sum())
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 26), (0, 0, 0), -1)
            cv2.putText(
                vis,
                f"frame {int(f)}  area {Path(area.path).name} [{area.status}]  red = excluded  "
                f"truth white  {','.join(classes)} >= {args.score}: in area green / "
                + ("outside orange, all kept " if tag else "removed orange ")
                + f"({n_out})",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
            )  # fmt: skip
            cv2.imwrite(
                str(out / "frames" / f"{int(f):06d}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 88]
            )
        if area.coords == "reference" and args.mosaic_frames:
            rem = removed[(removed.score >= args.score) & removed.label.isin(classes)]
            kfp = kept[(kept.score >= args.score) & kept.label.isin(classes)]
            summary["mosaic"] = mosaic(
                area, Path(args.frames_dir), args.mosaic_frames, truth_ref,
                rem[["ref_x", "ref_y"]].to_numpy(), kfp[["ref_x", "ref_y"]].to_numpy(),
                out / "area_candidate_mosaic.jpg",
            )  # fmt: skip
    (out / "area_summary.json").write_text(
        json.dumps(summary, indent=1, default=str, ensure_ascii=False), encoding="utf-8"
    )
    key = f"at_score_{args.score}_{'+'.join(classes)}"
    shown = ("boxes", "kept", "removed", "removed_by_zone", key, "truth_check")
    print(json.dumps({k: summary[k] for k in shown},
                     indent=1, default=str))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
