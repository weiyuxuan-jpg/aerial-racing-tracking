"""Draft CANDIDATE race-area exclusion zones from stationary false detections (helper; a person
must confirm every zone before any result based on it counts).

    python 人工标注/race_area_review_20261017/tools/candidate_zones.py --preds EVAL_preds.csv
        --truth TRUTH.csv --homographies H.npz --video VIDEO --out-yaml CONFIG.yaml
        [--score 0.3] [--min-frames 3] [--eps 150] [--margin 60] [--min-points 4]

Steps (all in reference px, through the per-frame homographies H[t]: frame t -> reference):
1. false boxes at --score (``tp`` False in an eval_detections ``*_preds.csv``) -> box centres;
2. "stationary": a centre that recurs within max(25 px, 0.6 x box size) on >= --min-frames
   sampled frames (parked cars and fixed objects; race cars move between samples);
3. stationary centres closer than --eps are chained into clusters of >= --min-points;
4. each cluster's zone = convex hull of its boxes' corners, grown by --margin px;
5. a zone that would contain any truth box centre (also grown by --margin), or that cannot be
   carried into every sampled frame (its polygon crosses the horizon), is NOT written; it is
   listed as "draw by hand" instead, so no reviewed race car is ever placed in a candidate zone.

The zones only cover places where the detector fired on things that never moved: parked cars the
detector missed are not covered, and nothing about the run-off or the track is decided here.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml


def to_ref(H, pts):
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ np.asarray(H).T
    return p[:, :2] / p[:, 2:3]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--homographies", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out-yaml", required=True)
    ap.add_argument("--score", type=float, default=0.3)
    ap.add_argument("--min-frames", type=int, default=3)
    ap.add_argument("--eps", type=float, default=150.0)
    ap.add_argument("--margin", type=float, default=60.0)
    ap.add_argument("--min-points", type=int, default=4)
    args = ap.parse_args()

    H = np.load(args.homographies)["H_C2"]
    p = pd.read_csv(args.preds)
    p = p[(p.score >= args.score) & ~p.tp.astype(bool)].copy()
    p = p[[np.isfinite(H[int(f)]).all() for f in p.frame]]
    corners = []
    for _, r in p.iterrows():
        c = [[r.x, r.y], [r.x + r.w, r.y], [r.x + r.w, r.y + r.h], [r.x, r.y + r.h]]
        corners.append(to_ref(H[int(r.frame)], c))
    corners = np.array(corners).reshape(-1, 4, 2)
    cen = corners.mean(1)
    size = np.sqrt(np.abs(np.prod(corners.max(1) - corners.min(1), axis=1)))
    frames = p.frame.to_numpy()
    static = np.zeros(len(p), bool)
    for i in range(len(p)):
        d = np.hypot(*(cen - cen[i]).T)
        static[i] = len(set(frames[d <= max(25.0, 0.6 * size[i])])) >= args.min_frames
    idx = np.where(static)[0]
    label = -np.ones(len(p), int)
    k = 0
    for i in idx:  # chain clusters (single linkage within eps)
        if label[i] >= 0:
            continue
        stack, label[i] = [i], k
        while stack:
            j = stack.pop()
            near = idx[(np.hypot(*(cen[idx] - cen[j]).T) <= args.eps) & (label[idx] < 0)]
            label[near] = k
            stack += list(near)
        k += 1
    t = pd.read_csv(args.truth, encoding="utf-8-sig").dropna(subset=["x", "y", "w", "h"])
    t = t[[np.isfinite(H[int(f)]).all() for f in t.frame]]
    tc = np.vstack(
        [to_ref(H[int(r.frame)], [[r.x + r.w / 2, r.y + r.h / 2]]) for _, r in t.iterrows()]
    )
    zones, manual = [], []
    for c in range(k):
        members = np.where(label == c)[0]
        if len(members) < args.min_points:
            continue
        hull = cv2.convexHull(corners[members].reshape(-1, 2).astype(np.float32)).reshape(-1, 2)
        ctr = hull.mean(0)
        grown = ctr + (hull - ctr) * (
            1 + args.margin / max(1.0, np.linalg.norm(hull - ctr, axis=1).mean())
        )
        contour = grown.reshape(-1, 1, 2).astype(np.float32)
        inside = [
            cv2.pointPolygonTest(contour, (float(x), float(y)), True) >= -args.margin for x, y in tc
        ]
        entry = {"name": f"auto_static_{c:02d}", "points": int(len(members)),
                 "frames": int(len(set(frames[members]))),
                 "centre_ref": [round(float(v)) for v in ctr]}  # fmt: skip
        if any(inside):
            manual.append(
                entry | {"why": f"{int(sum(inside))} truth box centre(s) inside or within margin"}
            )
            continue
        sampled = [f for f in range(len(H)) if np.isfinite(H[f]).all()]
        poly_h = np.c_[grown, np.ones(len(grown))]
        behind = [f for f in sampled if ((poly_h @ np.linalg.inv(H[f]).T)[:, 2] <= 0).any()]
        if behind:  # cannot be placed on every sampled frame: refuse rather than guess
            manual.append(entry | {"why": f"polygon crosses the horizon on frames {behind[:5]}"})
            continue
        zones.append({
            "name": entry["name"],
            "reason": f"auto draft: {entry['points']} stationary false detections on "
            f"{entry['frames']} sampled frames (parked or fixed vehicles); hull + margin; "
            "CHECK on the drawings",
            "status": "candidate",
            "polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in grown],
        })  # fmt: skip
    cfg = {
        "video": args.video,
        "status": "candidate",
        "coords": "reference",
        "homographies": {"file": args.homographies, "key": "H_C2"},
        "rule": "centre",
        "include": None,
        "exclude": zones,
    }
    header = (
        f"# CANDIDATE race area for {args.video}: drafted automatically on 2026-10-17 by\n"
        "# 人工标注/race_area_review_20261017/tools/candidate_zones.py from stationary false\n"
        "# detections of the official YOLOX-L (see the zone reasons). NOT confirmed by a person:\n"
        "# every number based on it is provisional. Homographies cover the SAMPLED frames only\n"
        "# (sampled_homographies.py).\n"
    )
    Path(args.out_yaml).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_yaml).write_text(
        header + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), "utf-8"
    )
    report = {"false_boxes": int(len(p)), "stationary": int(static.sum()), "clusters": k,
              "zones_written": [z["name"] for z in zones], "draw_by_hand": manual,
              "params": vars(args)}  # fmt: skip
    Path(args.out_yaml).with_suffix(".draft.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), "utf-8"
    )
    print(
        json.dumps({k: v for k, v in report.items() if k != "params"}, indent=1, ensure_ascii=False)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
