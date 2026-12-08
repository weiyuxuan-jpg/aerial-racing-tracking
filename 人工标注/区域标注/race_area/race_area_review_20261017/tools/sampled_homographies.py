"""Frame -> reference homographies for the SAMPLED annotation JPGs of one video (helper for
drawing race-area zones once in a reference frame; not part of the detection code).

    python 人工标注/race_area_review_20261017/tools/sampled_homographies.py FRAMES_DIR
        --frames-total N --ref FRAME --out H.npz [--width 1600]

Neighbouring sampled frames are matched with SIFT (ratio test 0.75) at --width px and a RANSAC
homography (4 px at that width); links are chained to --ref in both directions. The npz holds
``H_C2`` with shape (N, 3, 3): H[t] maps frame t -> the reference frame, NaN for frames that are
not sampled, so a race area in ``coords: reference`` can only be placed on sampled frames. A
plane-induced homography is only approximate for an oblique view with tall stands (parallax);
good enough for coarse zones, which a person still has to confirm. Quality per link goes to
<out>.json (matches, inliers, inlier ratio).
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir")
    ap.add_argument("--frames-total", type=int, required=True)
    ap.add_argument("--ref", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=1600)
    args = ap.parse_args()
    files = {int(p.stem): p for p in Path(args.frames_dir).glob("*.jpg") if p.stem.isdigit()}
    frames = sorted(files)
    if args.ref not in files:
        raise SystemExit(f"reference frame {args.ref} is not sampled")
    sift = cv2.SIFT_create(4000)
    feats, scale = {}, None
    for f in frames:
        img = cv2.imread(str(files[f]), cv2.IMREAD_GRAYSCALE)
        scale = args.width / img.shape[1]
        small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        feats[f] = sift.detectAndCompute(small, None)
    S = np.diag([scale, scale, 1.0])
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    links, quality = {}, []
    for a, b in zip(frames[:-1], frames[1:], strict=True):  # H maps b -> a (full-res px)
        (ka, da), (kb, db) = feats[a], feats[b]
        good = [m for m, n in matcher.knnMatch(db, da, k=2) if m.distance < 0.75 * n.distance]
        src = np.float32([kb[m.queryIdx].pt for m in good])
        dst = np.float32([ka[m.trainIdx].pt for m in good])
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0) if len(good) >= 8 else (None, None)
        inl = int(mask.sum()) if mask is not None else 0
        ratio = round(inl / max(1, len(good)), 3)
        quality.append({"from": b, "to": a, "matches": len(good), "inliers": inl,
                        "inlier_ratio": ratio, "ok": H is not None})  # fmt: skip
        if H is None:
            raise SystemExit(f"no homography between frames {b} and {a}")
        links[(b, a)] = np.linalg.inv(S) @ H @ S
    Hs = np.full((args.frames_total, 3, 3), np.nan)
    Hs[args.ref] = np.eye(3)
    i = frames.index(args.ref)
    for k in range(i + 1, len(frames)):  # later frames: t -> t-1 -> ... -> ref
        Hs[frames[k]] = Hs[frames[k - 1]] @ links[(frames[k], frames[k - 1])]
    for k in range(i - 1, -1, -1):  # earlier frames: t -> t+1 -> ... -> ref
        Hs[frames[k]] = Hs[frames[k + 1]] @ np.linalg.inv(links[(frames[k + 1], frames[k])])
    np.savez(args.out, H_C2=Hs)
    Path(args.out).with_suffix(".json").write_text(
        json.dumps({"ref": args.ref, "frames": frames, "links": quality}, indent=1), "utf-8"
    )
    worst_in = min(q["inliers"] for q in quality)
    worst_ratio = min(q["inlier_ratio"] for q in quality)
    print(f"{len(frames)} sampled frames chained to {args.ref}; worst link inliers {worst_in}, "
          f"ratio {worst_ratio}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
