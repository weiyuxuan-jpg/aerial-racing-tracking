"""Draft landmark positions for a person to check (docs/annotation_protocol.md, section 14).

    # 0. the folder and its keyframes:  annotate_landmarks.py --shot S --video V --annotator A
    # 1. candidate landmarks on the reference keyframe R (--redo: replace earlier AI candidates)
    python scripts/draft_landmarks.py --shot shot01 --propose [--n 12] [--redo]
    # 2. a person keeps, deletes and adds landmarks on R:  annotate_landmarks.py --shot shot01
    # 3. carry them to the other keyframes (R needs >= 8; after R changes: --redo drops the old
    #    drafts first; --clear only drops them)
    python scripts/draft_landmarks.py --shot shot01 --propagate [--redo]
    # 4. blind check, then review:  annotate_landmarks.py --blind-check / --previews / --approve

Drafted points get the annotator "AI-draft"; a person's click replaces it. Candidates on R are
restricted to the track and a band beside it in a reviewed region mask of that frame when one
exists (--region-root, --region-video), need local contrast (no grass texture) and stay away
from the car boxes of that frame (--car-boxes). Expect fewer than the 8-10 the protocol asks
for: the person adds the rest on R, then propagates.
Each landmark is matched on its own from the frame where it was placed; ORB features between
keyframes only centre the search window. The pipeline's registration (C1-C3) is never used.
Keyframes a person reviewed are never touched. Writes <shot folder>/draft_report.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from aerialrace import landmark_draft as D
from aerialrace import landmarks as L
from aerialrace import regions as R
from aerialrace.config import resolve
from aerialrace.region_store import VideoDir

ROOT = "data/annotations"
REGION_ROOT = "人工标注/区域标注"
CAR_BOXES = "人工标注/赛车标注/{shot}/annotations/car_boxes_draft.csv"


class Frames:
    def __init__(self, shot_dir: Path):
        self.dir, self.cache = shot_dir / "landmark_frames", {}

    def __call__(self, f: int) -> np.ndarray:
        if f not in self.cache:
            img = cv2.imread(str(self.dir / f"{f:06d}.jpg"))
            if img is None:
                raise L.LandmarkError(f"keyframe image missing: {self.dir / f'{f:06d}.jpg'}")
            self.cache[f] = img
            while len(self.cache) > 3:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[f]


class Bands:
    """Where landmarks may be proposed: the track and a band beside it (``track_band``) of the
    reviewed region mask nearest in time, carried into the keyframe by ORB features when it
    belongs to another frame. None where the shot has no reviewed region masks."""

    def __init__(self, root: str, video: str, ground: bool = False):
        self.ground = ground  # all flat ground (track, grass, pit, parking), not the track band
        self.vd = VideoDir(resolve(root), video)
        self.masks = []
        if self.vd.dir.is_dir():
            for m in self.vd.frames():
                if self.vd.mask_path(m).exists() and R.usable_for_training(
                    self.vd.record(m), R.load_mask(self.vd.mask_path(m))
                ):
                    self.masks.append(m)

    def __call__(self, frame: int, img: np.ndarray) -> tuple[np.ndarray | None, str]:
        if not self.masks:
            return None, f"no reviewed region mask under {self.vd.dir}: ground not checked"
        m = min(self.masks, key=lambda g: abs(g - frame))
        labels = R.load_mask(self.vd.mask_path(m))
        if self.ground:
            band = np.isin(labels, (*D.GROUND, R.BY_NAME["parking_paddock"].id))
            kind = "flat ground (track, grass, pit, parking)"
        else:
            band = D.track_band(labels, 2 * D.patch_radius(labels.shape[1]))
            kind = "track band"
        if m == frame:
            return band, f"{kind} of the reviewed region mask of frame {m}"
        src = cv2.imread(str(self.vd.frame_path(m)))
        H = None if src is None else D.feature_homography(src, img)
        if H is None:
            return None, f"region mask of frame {m} could not be carried here: ground not checked"
        h, w = img.shape[:2]
        moved = cv2.warpPerspective(band.astype(np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
        return moved > 0, f"{kind} of the region mask of frame {m}, carried by ORB features"


def car_boxes(path: Path, frame: int) -> list[tuple[float, float, float, float]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("frame") and int(r["frame"]) == frame]
    return [tuple(float(r[k]) for k in ("x", "y", "w", "h")) for r in rows]


def propose(ls: L.LandmarkSet, frames: Frames, args) -> dict:
    ref = ls.reference
    if ls.status(ref) == L.REVIEWED:
        raise L.LandmarkError("the reference keyframe is reviewed: reopen it to add candidates")
    if args.redo:
        gone = ls.remove_draft_landmarks()
        print(f"--redo: removed {len(gone)} landmarks only AI drafts had placed: {gone}")
    have = ls.landmarks_on(ref)
    need = max(0, args.n - len(have))
    bands = Bands(args.region_root, args.region_video or ls.meta["shot"], args.all_ground)
    ground, why = bands(ref, frames(ref))
    boxes = car_boxes(resolve(args.car_boxes.format(shot=ls.meta["shot"])), ref)
    cands = D.propose(
        frames(ref),
        ground,
        boxes,
        taken=list(have.values()),
        per_cell=args.per_cell,
        paint=args.paint,
    )
    cands = sorted(cands, key=lambda c: -c[2])[:need]
    for x, y, _ in cands:
        i = ls.next_id()
        ls.registry[i] = {"description": "AI candidate on R: check it is on the ground",
                          "x_R": x, "y_R": y, "annotator": L.DRAFT}  # fmt: skip
    if cands:
        ls.mark_edited(ref, L.DRAFT)
    report = {"step": "propose", "reference": ref, "existing": len(have), "added": len(cands),
              "ground": why, "car_boxes": len(boxes)}  # fmt: skip
    ls.save(L.DRAFT, f"draft: {len(cands)} candidate landmarks on R ({why})")
    print(f"R = frame {ref}: {len(have)} landmarks there, {len(cands)} candidates added ({why}; "
          f"{len(boxes)} car boxes avoided)")  # fmt: skip
    return report


def clear(ls: L.LandmarkSet) -> dict:
    """Drop the drafts on every keyframe but R (a person's points and reviewed keyframes stay)."""
    n = ls.drop_drafts()
    ls.save(L.DRAFT, f"draft: cleared {n} drafted points outside R")
    print(f"cleared {n} drafted points outside R")
    return {"step": "clear", "removed": n}


def keyframe_chain(ls: L.LandmarkSet, keys: list[int], args) -> dict:
    """H_{next<-keyframe} for consecutive keyframes, chained through every ``--chain-step``-th
    video frame between them (decoded from frame 0, two frames in memory at a time)."""
    from aerialrace.video import read_frames

    want = set()
    for a, b in zip(keys, keys[1:], strict=False):
        want |= set(range(a, b, args.chain_step)) | {b}
    out, near, H, img_last = {}, {}, np.eye(3), None
    k = 0
    for idx, _, img in read_frames(resolve(ls.meta["video"]), sorted(want)):
        while k + 1 < len(keys) and idx > keys[k + 1]:
            k += 1
        if idx == keys[k]:
            H, img_last = np.eye(3), img
            continue
        step = None
        if img_last is not None and H is not None:
            step = D.feature_homography(img_last, img, ground_from=args.ground_from)
            if step is not None and np.allclose(H, np.eye(3)):
                near[keys[k]] = (D.gray(img), step)  # the frame just after the keyframe
            H = None if step is None else step @ H
        if k + 1 < len(keys) and idx == keys[k + 1]:
            if H is not None:
                out[(keys[k], idx)] = H / H[2, 2]
            if k + 2 == len(keys) and step is not None:  # the last keyframe: the frame before
                near[idx] = (D.gray(img_last), np.linalg.inv(step))
            k += 1
            H = np.eye(3)
        img_last = img
    print(
        f"chained priors for {len(out)} of {len(keys) - 1} keyframe pairs (every "
        f"{args.chain_step} frames, features below {args.ground_from:.0%} of the height)"
    )
    return out, near


def static_only(img, cands, near, max_px: float):
    """Drop candidates that do not stay put on the ground over a few frames (cars, people):
    each must be found again in the nearby frame within ``max_px`` of where the ground's
    motion puts it. Returns (kept, dropped)."""
    other, H = near
    kept, dropped = [], 0
    for c in cands:
        m = D.match_point(img, c[:2], H, other)
        p = H @ np.array([c[0], c[1], 1.0])
        if m.ok and np.hypot(m.x - p[0] / p[2], m.y - p[1] / p[2]) <= max_px:
            kept.append(c)
        else:
            dropped += 1
    return kept, dropped


def propagate(ls: L.LandmarkSet, frames: Frames, args) -> dict:
    keys, ref = ls.keyframes, ls.reference
    n_ref = len(ls.landmarks_on(ref))
    if n_ref < L.MIN_LANDMARKS:
        raise L.LandmarkError(
            f"R (frame {ref}) has {n_ref} landmarks: add some on R until it has at least "
            f"{L.MIN_LANDMARKS}, spread over the frame (protocol sections 4 and 14), then propagate"
        )
    if args.redo:
        print(f"--redo: dropped {ls.drop_drafts()} earlier drafts")
    chain, near = keyframe_chain(ls, keys, args) if args.chain_step else ({}, {})
    # points a review deleted stay deleted: not matched there again, no new candidate on them
    refused, refused_at = set(), {}
    for r in L.load_draft_review(ls.dir):
        if r["decision"] == L.DELETED:
            refused.add((int(r["frame"]), int(r["id"])))
            refused_at.setdefault(int(r["frame"]), []).append(
                (float(r["draft_x"]), float(r["draft_y"]))
            )
    prior = {ref: np.eye(3)}  # H_{f<-R}: only centres the search windows
    origin = {}  # landmark id -> keyframe it is matched from (R, or where it was first placed)
    for i, r in ls.registry.items():
        if r["x_R"] is not None:
            origin[i] = ref
    per_frame, prev = [], ref
    boxes_path = resolve(args.car_boxes.format(shot=ls.meta["shot"]))
    bands = Bands(args.region_root, args.region_video or ls.meta["shot"], args.all_ground)
    for f in keys:
        if f == ref:
            continue
        row = {"frame": f, "matched": 0, "rejected": {}, "new": 0}
        if ls.status(f) == L.REVIEWED:
            row["skipped"] = "reviewed"
            per_frame.append(row)
            prev = f
            continue
        H_fp = chain.get((prev, f)) if chain else None
        if H_fp is None:
            H_fp = D.feature_homography(frames(prev), frames(f), ground_from=args.ground_from)
        if H_fp is None:
            H_fp, _ = L.fit_link(ls.landmarks_on(prev), ls.landmarks_on(f))
        if H_fp is None or prev not in prior:
            row["skipped"] = "no prior between keyframes"
            per_frame.append(row)
            prev = f
            continue
        prior[f] = H_fp @ prior[prev]
        for i in sorted(ls.registry):  # ids first placed on an earlier keyframe
            if i not in origin:
                first = [g for g in keys if g < f and i in ls.landmarks_on(g)]
                if first:
                    origin[i] = first[0]
        here = ls.landmarks_on(f)
        found, pred = {}, {}
        for i, s in sorted(origin.items()):
            if i in here or (f, i) in refused or s not in prior or i not in ls.landmarks_on(s):
                continue
            # from where it was placed (no drift); with --from-latest, failing that, from the
            # latest keyframe that has it (a camera that moves on loses sight of R quickly)
            sources = [s]
            if args.from_latest:
                last = [g for g in keys if g < f and g in prior and i in ls.landmarks_on(g)]
                if last and last[-1] != s:
                    sources.append(last[-1])
            for k, g in enumerate(sources):
                H_fg = prior[f] @ np.linalg.inv(prior[g])
                m = D.match_point(
                    frames(g), ls.landmarks_on(g)[i], H_fg, frames(f), search=args.search
                )
                if k == 0:
                    p = H_fg @ np.array([*ls.landmarks_on(g)[i], 1.0])
                    pred[i] = (p[0] / p[2], p[1] / p[2])
                if m.ok:
                    found[i] = (m.x, m.y)
                    if k:
                        p = H_fg @ np.array([*ls.landmarks_on(g)[i], 1.0])
                        pred[i] = (p[0] / p[2], p[1] / p[2])
                        row["from_latest"] = row.get("from_latest", 0) + 1
                    break
            else:
                key = m.why.split(" (")[0]
                row["rejected"][key] = row["rejected"].get(key, 0) + 1
        # one homography maps the predicted positions onto the matches; the rest are wrong blocks
        _, res = L.fit_link(pred, found) if len(found) >= L.MIN_SHARED + 1 else (None, {})
        for i, d in res.items():
            if d > args.max_residual_px:
                found.pop(i)
                row["rejected"]["off the homography"] = (
                    row["rejected"].get("off the homography", 0) + 1
                )
        for i, (x, y) in found.items():
            ls.points.setdefault(f, {})[i] = [x, y, L.DRAFT]
        row["matched"] = len(found)
        # the view has left R: new candidates on this keyframe, in the track band where known
        here = ls.landmarks_on(f)
        if len(here) < args.min_per_frame:
            band, why = bands(f, frames(f))
            boxes = car_boxes(boxes_path, f)
            cands = D.propose(
                frames(f),
                band,
                boxes,
                taken=[*here.values(), *refused_at.get(f, [])],
                per_cell=args.per_cell,
                paint=args.paint,
            )
            cands = sorted(cands, key=lambda c: -c[2])
            if f in near:
                cands, row["moving"] = static_only(frames(f), cands, near[f], args.static_px)
            for x, y, _ in cands[: args.min_per_frame - len(here)]:
                i = ls.next_id()
                ls.registry[i] = {"description": f"AI candidate on keyframe {f} ({why})",
                                  "x_R": None, "y_R": None, "annotator": L.DRAFT}  # fmt: skip
                ls.points.setdefault(f, {})[i] = [x, y, L.DRAFT]
                origin[i] = f
                row["new"] += 1
        if found or row["new"]:
            st = ls.frame_state(f)
            if st["status"] == L.NOT_STARTED or st.get("annotator") == L.DRAFT:
                ls.mark_edited(f, L.DRAFT)
        here = ls.landmarks_on(f)
        H_fit, _ = L.fit_link(ls.landmarks_on(ref), here)  # a better prior for the next keyframe
        if H_fit is not None:
            prior[f] = H_fit
        row["total"] = len(here)
        per_frame.append(row)
        prev = f
        print(f"keyframe {f:5d}: {row['matched']:2d} matched ({row.get('from_latest', 0)} from the "
              f"latest keyframe), {row['new']:2d} new candidates ({row.get('moving', 0)} moving "
              f"ones dropped), {row['total']:2d} landmarks; "
              f"rejected {row['rejected'] or '-'}")  # fmt: skip
    ls.save(L.DRAFT, f"draft: propagated to {sum(r['matched'] for r in per_frame)} points")
    return {"step": "propagate", "redo": args.redo, "frames": per_frame,
            "provenance": ls.provenance()}  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shot", required=True)
    ap.add_argument("--root", default=ROOT)
    step = ap.add_mutually_exclusive_group(required=True)
    step.add_argument("--propose", action="store_true", help="candidate landmarks on R")
    step.add_argument("--propagate", action="store_true", help="carry them to the keyframes")
    step.add_argument("--clear", action="store_true", help="drop the drafts outside R")
    ap.add_argument(
        "--redo",
        action="store_true",
        help="--propose: remove landmarks only AI drafts placed; --propagate: drop the drafts on "
        "the other keyframes (a person's points and reviewed keyframes are kept)",
    )
    ap.add_argument("--n", type=int, default=12, help="--propose: landmarks wanted on R")
    ap.add_argument(
        "--min-per-frame",
        type=int,
        default=L.MIN_LANDMARKS,
        help="--propagate: add candidates on a keyframe left with fewer landmarks",
    )
    ap.add_argument("--max-residual-px", type=float, default=5.0)
    ap.add_argument(
        "--search",
        type=int,
        default=24,
        help="--propagate: +- px searched around the predicted position (oblique, uneven "
        "ground: one homography predicts parts of the frame tens of px off)",
    )
    ap.add_argument("--per-cell", type=int, default=1, help="candidates per cell of the 4 x 3 grid")
    ap.add_argument(
        "--chain-step",
        type=int,
        default=0,
        help="--propagate: chain the prior between keyframes through every N-th video frame",
    )
    ap.add_argument(
        "--static-px",
        type=float,
        default=3.0,
        help="--propagate with --chain-step: a new candidate must stay within this of the "
        "ground's motion over --chain-step frames (drops points on cars)",
    )
    ap.add_argument(
        "--ground-from",
        type=float,
        default=0.0,
        help="--propagate: ignore ORB features above this fraction of the frame height",
    )
    ap.add_argument(
        "--from-latest",
        action="store_true",
        help="--propagate: match a landmark the keyframe it was placed on cannot find from the "
        "latest keyframe that has it (moving cameras; small drift per link)",
    )
    ap.add_argument(
        "--paint",
        action="store_true",
        help="candidates only on painted marks on pavement (hua3 rule, protocol section 14)",
    )
    ap.add_argument("--region-root", default=REGION_ROOT)
    ap.add_argument(
        "--all-ground",
        action="store_true",
        help="candidates anywhere on flat ground of the region mask (track, grass, pit, "
        "parking), not only the track band (shots whose track has nothing static on it)",
    )
    ap.add_argument("--region-video", default=None, help="default: the shot name")
    ap.add_argument("--car-boxes", default=CAR_BOXES, help="{shot} is replaced by the shot name")
    args = ap.parse_args()

    shot_dir = resolve(args.root) / args.shot
    try:
        ls = L.LandmarkSet.load(shot_dir)
        frames = Frames(shot_dir)
        if args.propose:
            report = propose(ls, frames, args)
        elif args.clear:
            report = clear(ls)
        else:
            report = propagate(ls, frames, args)
    except L.LandmarkError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    path = shot_dir / "draft_report.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    path.write_text(json.dumps([*old, {"time": L.now(), **report}], indent=1, ensure_ascii=False),
                    encoding="utf-8")  # fmt: skip
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
