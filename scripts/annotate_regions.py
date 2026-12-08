"""Draw, review and approve scene-region masks (local OpenCV window; nothing is uploaded).

    # draw / edit one frame (window): polygons in the chosen class, painted in order
    python scripts/annotate_regions.py --video hua3 --frame 504 --annotator "Name"
        [--root 人工标注/区域标注] [--crop X0,Y0,X1,Y1] [--max-width 1600]

    # a person approves frames after checking the preview: the ONLY way to "reviewed"
    python scripts/annotate_regions.py --video hua3 --approve --reviewer "Name" --frames 504,552
    python scripts/annotate_regions.py --video hua3 --reopen --who "Name" --why "edge wrong"
        --frames 504
    python scripts/annotate_regions.py --status            # status of every frame of every video

Keys in the window:
    1 track  2 runoff_grass  3 pit  4 parking_paddock  5 fixed_scene  6 uncertain
    0 unlabelled (eraser: overlays, player controls, letterbox bars, logos)
    left click  add a point            right click  remove the last point
    ENTER/SPACE close the polygon      d  delete the last polygon
    b  fill everything not yet drawn with the current class (a full-frame polygon at the bottom
       of the stack; later polygons stay on top)
    x  delete all automatic draft polygons      t  toggle the overlay
    s  save (status becomes "human_in_progress", NOT reviewed)      q / ESC  quit (twice if unsaved)

Pixels covered by no polygon stay UNLABELLED (ignored by training and metrics, never a negative).
Use class 6 for places a person cannot decide. Saving a reviewed frame is refused: reopen first.
"""

from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np

from aerialrace import regions as R
from aerialrace.region_store import VideoDir, video_keys

ROOT = "人工标注/区域标注"
KEYS = {ord(str(c.id + 1)): c.name for c in R.CLASSES} | {ord("0"): "unlabelled"}


class Session:
    """Editing state of one record (no GUI): testable without a window."""

    def __init__(self, record: dict, annotator: str):
        if record["status"] == R.REVIEWED:
            raise R.RegionError("frame is reviewed: reopen it (--reopen) before editing")
        self.rec = record
        self.who = annotator
        self.label = "track"
        self.points: list[list[float]] = []
        self.dirty = False

    def add_point(self, x: float, y: float) -> None:
        w, h = self.rec["width"], self.rec["height"]
        self.points.append(
            [round(float(np.clip(x, 0, w - 1)), 1), round(float(np.clip(y, 0, h - 1)), 1)]
        )

    def undo_point(self) -> None:
        if self.points:
            self.points.pop()

    def close(self) -> bool:
        if len(self.points) < 3:
            return False
        self.rec["shapes"].append({"label": self.label, "points": self.points,
                                   "source": f"human:{self.who}", "note": ""})  # fmt: skip
        self.points = []
        self.dirty = True
        return True

    def delete_last(self) -> None:
        if self.rec["shapes"]:
            self.rec["shapes"].pop()
            self.dirty = True

    def delete_drafts(self) -> int:
        n = len(self.rec["shapes"])
        self.rec["shapes"] = [
            s for s in self.rec["shapes"] if not s.get("source", "").startswith("race_area:")
        ]
        self.dirty |= n != len(self.rec["shapes"])
        return n - len(self.rec["shapes"])

    def fill_background(self) -> None:
        w, h = self.rec["width"], self.rec["height"]
        full = [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]
        self.rec["shapes"].insert(0, {"label": self.label, "points": full,
                                      "source": f"human:{self.who}",
                                      "note": "background fill"})  # fmt: skip
        self.dirty = True

    def finish(self) -> dict:
        self.rec["status"] = R.IN_PROGRESS
        self.rec["annotator"] = self.who
        self.rec["history"].append({"time": R.now(), "who": self.who,
                                    "what": f"edited: {len(self.rec['shapes'])} "
                                            "polygons"})  # fmt: skip
        self.dirty = False
        return self.rec


def gui(vd: VideoDir, frame: int, annotator: str, crop, max_width: int) -> int:
    rec = vd.record(frame)
    ses = Session(rec, annotator)
    img = cv2.imread(str(vd.frame_path(frame)))
    x0, y0, x1, y1 = crop or (0, 0, img.shape[1], img.shape[0])
    s = min(1.0, max_width / (x1 - x0), 900 / (y1 - y0))
    win = f"regions {vd.key} {frame}"
    state = {"overlay": True, "quit_armed": False}

    def to_img(x, y):
        return x / s + x0, y / s + y0

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            ses.add_point(*to_img(x, y))
        elif ev == cv2.EVENT_RBUTTONDOWN:
            ses.undo_point()

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        mask = R.rasterise(ses.rec)
        vis = R.overlay(img, mask) if state["overlay"] else img.copy()
        if ses.points:
            pts = np.round(np.asarray(ses.points)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(
                vis, [pts], False, R.BY_NAME[ses.label].colour, max(2, img.shape[1] // 1000)
            )
            for p in pts.reshape(-1, 2):
                cv2.circle(
                    vis, tuple(int(v) for v in p), max(3, img.shape[1] // 800), (255, 255, 255), -1
                )
        view = cv2.resize(vis[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        bar = np.zeros((30, view.shape[1], 3), np.uint8)
        text = (f"class [{ses.label}]  polygons {len(ses.rec['shapes'])}  "
                f"{'UNSAVED' if ses.dirty else 'saved'}  "
                "1-6 class, ENTER close, d undo poly, s save, q quit")  # fmt: skip
        cv2.putText(bar, text, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow(win, np.vstack([bar, view]))
        k = cv2.waitKey(30) & 0xFF
        if k == 255:
            continue
        if k not in (ord("q"), 27):
            state["quit_armed"] = False
        if k in KEYS:
            ses.label = KEYS[k]
        elif k in (13, 32):
            ses.close()
        elif k == ord("d"):
            ses.delete_last()
        elif k == ord("b"):
            ses.fill_background()
        elif k == ord("x"):
            ses.delete_drafts()
        elif k == ord("t"):
            state["overlay"] = not state["overlay"]
        elif k == ord("s"):
            ses.close()
            vd.save(
                ses.finish(), annotator, f"saved by annotator ({len(ses.rec['shapes'])} polygons)"
            )
            print(f"saved {vd.json_path(frame)} (status {R.IN_PROGRESS}; not reviewed)")
        elif k in (ord("q"), 27):
            if ses.dirty and not state["quit_armed"]:
                state["quit_armed"] = True
                print("unsaved changes: press q again to quit without saving, s to save")
                continue
            break
    cv2.destroyAllWindows()
    return 0


def parse_frames(vd: VideoDir, spec: str) -> list[int]:
    return vd.frames() if spec in ("", "all") else [int(x) for x in spec.split(",") if x]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--video", default=None, help="video key (folder name under --root)")
    ap.add_argument("--frame", type=int, default=None)
    ap.add_argument("--annotator", default="")
    ap.add_argument("--crop", default=None, help="X0,Y0,X1,Y1: draw on a zoomed part")
    ap.add_argument("--max-width", type=int, default=1600)
    ap.add_argument("--approve", action="store_true")
    ap.add_argument("--reviewer", default="")
    ap.add_argument("--review-date", default="", help="date the reviewer checked it (YYYY-MM-DD)")
    ap.add_argument("--note", default="", help="added to the review history entry")
    ap.add_argument("--reopen", action="store_true")
    ap.add_argument("--who", default="")
    ap.add_argument("--why", default="")
    ap.add_argument("--frames", default="", help="for --approve / --reopen: F,F,... or all")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    if args.status:
        for key in video_keys(args.root):
            rows = VideoDir(args.root, key).refresh_manifest()
            for r in rows:
                print(f"{key:11s} {r['frame']:6d}  {r['status_zh']:14s} "
                      f"labelled {r['labelled_fraction']:.0%}  "
                      f"uncertain {r['uncertain_fraction']:.0%}  "
                      f"reviewer {r['reviewer'] or '-'}")  # fmt: skip
        return 0
    if not args.video:
        ap.error("--video is required")
    vd = VideoDir(args.root, args.video)
    if args.approve:
        for f in parse_frames(vd, args.frames):
            rec = vd.record(f)
            if rec["status"] == R.DRAFT:
                print(f"WARNING frame {f}: approving an automatic draft that no person has edited")
            rec = R.approve(rec, args.reviewer, args.review_date, args.note)
            vd.save(rec, args.reviewer, f"approved (reviewed) on {rec['reviewed_at']}")
            print(f"frame {f}: reviewed by {args.reviewer}")
        return 0
    if args.reopen:
        if not args.who:
            ap.error("--reopen needs --who")
        for f in parse_frames(vd, args.frames):
            vd.save(R.reopen(vd.record(f), args.who, args.why), args.who, f"reopened: {args.why}")
            print(f"frame {f}: reopened ({R.IN_PROGRESS})")
        return 0
    if args.frame is None or not args.annotator:
        ap.error("drawing needs --frame and --annotator")
    crop = tuple(int(v) for v in args.crop.split(",")) if args.crop else None
    return gui(vd, args.frame, args.annotator, crop, args.max_width)


if __name__ == "__main__":
    sys.exit(main())
