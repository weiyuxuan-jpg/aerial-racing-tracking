"""Target-car boxes every 10 frames (protocol section 7): CSRT pre-track drafts, a person judges.

Files: data/annotations/<shot>/target_boxes.csv and target_boxes_meta.json
(``aerialrace.target_boxes``). Frame images for the window: outputs/target_boxes/<shot>/frames/
(footage, not in git).

    # drafts only (no window): a box every 10 frames from the tracker of scripts/run_real_shot.py
    # (outputs/real/<shot>/front_end.npz, csrt_boxes; run it first if missing), plus one on each
    # landmark keyframe, so that the failure taxonomy (E-2) has a box where the tyre points are
    python scripts/annotate_target_boxes.py --shot shot01 --draft
    python scripts/annotate_target_boxes.py --shot shot01 --redraft   # after a new front end
    python scripts/annotate_target_boxes.py --shot shot01 --refresh-front-end --redraft
    # judge them, frame by frame (starts at the first AI draft)
    python scripts/annotate_target_boxes.py --shot shot01 --annotator "Name" [--frame 120]
    python scripts/annotate_target_boxes.py --shot shot01 --status
    python scripts/annotate_target_boxes.py --shot shot01 --sheet      # review images
    # a named reviewer approves the judged boxes after checking the sheets: the ONLY way to
    # "reviewed" (AI drafts are never approved); --reopen undoes it for editing
    python scripts/annotate_target_boxes.py --shot shot01 --approve --reviewer "Name" --frames all
    python scripts/annotate_target_boxes.py --shot shot01 --reopen --who "Name" --why "..." \
        --frames 120,130

Drafting adds rows for frames that have none (``--redraft`` also refreshes untouched drafts);
a row a person has judged is never changed by drafting. A draft's annotator is
"AI-draft (CSRT pre-track)"; a person's decision replaces it with their name.

The window shows the frame cropped around the car (left) and the whole frame (right; the white
rectangle is the crop). Cyan = AI draft, green = judged by a person, yellow = your new box,
grey dashed = the original draft.

Keys and mouse:
    drag (crop)          draw a new box around the visible car body (wing included, no shadow)
    click (whole frame)  centre the crop there (the draft is on the wrong car, or there is none)
    ENTER / y   save the shown box, car fully visible      p   save it as partly hidden / cut
    n   the car is not visible (no box)                    r   drop the new box, recentre
    d / SPACE   next frame without saving     a   previous frame     g   next AI draft
    z   crop size (context 4 / 8 / 16 car sizes)    t   note (typed in the terminal)
    h   help     q / ESC   quit (every decision is saved at once)
A reviewed row is locked: --reopen it first.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from aerialrace import target_boxes as T
from aerialrace.config import PROJECT_ROOT, load_config, resolve
from aerialrace.landmarks import META as LANDMARK_META
from aerialrace.landmarks import LandmarkSet
from aerialrace.pipeline.real import load_front_end
from aerialrace.runinfo import sha256_file
from aerialrace.video import read_frames

ROOT = "data/annotations"
AI_WHO = "AI (scripts/annotate_target_boxes.py)"
CONTEXTS = (4, 8, 16)  # crop width in car sizes
SIDE, BAR, FOOT = 420, 50, 60
GREEN, CYAN, YELLOW, GREY = (60, 200, 60), (230, 200, 40), (0, 230, 255), (170, 170, 170)
RED, WHITE, ORANGE = (60, 60, 230), (255, 255, 255), (0, 140, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ---------------------------------------------------------------------- drafts


def front_end_path(cfg: dict, shot: str) -> Path:
    return resolve(cfg["paths"]["outputs"]) / "real" / shot / "front_end.npz"


def current_front_end_version() -> int | None:
    """FRONT_END_VERSION of scripts/run_real_shot.py (read, not imported)."""
    text = (PROJECT_ROOT / "scripts" / "run_real_shot.py").read_text(encoding="utf-8")
    m = re.search(r"^FRONT_END_VERSION = (\d+)", text, re.M)
    return None if m is None else int(m.group(1))


def cache_version(fe: dict) -> int | None:
    try:
        return int(json.loads(str(fe["key"]))["version"])
    except (KeyError, ValueError, TypeError):
        return None


def ensure_front_end(cfg: dict, shot: str, args) -> Path:
    """The cached front end of scripts/run_real_shot.py; run it when there is none (and with
    ``--refresh-front-end``, where run_real_shot.py --reuse redoes it only if it is stale)."""
    path = front_end_path(cfg, shot)
    if path.exists() and not args.refresh_front_end:
        return path
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "run_real_shot.py"), "--shot", shot]
    cmd += ["--reuse", "--no-video", "--no-clips"]
    cmd += ["--config", args.config] if args.config else []
    cmd += ["--test-shot"] if args.test_shot else []
    why = "refreshing" if path.exists() else f"no {path}: running"
    print(f"{why} the front end ({' '.join(cmd[1:])})")
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)
    if not path.exists():
        raise SystemExit(f"run_real_shot.py did not write {path}")
    return path


def landmark_keyframes(shot_dir: Path) -> list[int]:
    if not (shot_dir / LANDMARK_META).exists():
        return []
    return list(LandmarkSet.load(shot_dir).keyframes)


def draft(tb: T.TargetBoxes, cfg: dict, shot: str, args) -> dict:
    path = ensure_front_end(cfg, shot, args)
    fe = load_front_end(path)
    first, last = int(fe["init_frame"]), len(fe["t"]) - 1
    keyframes = landmark_keyframes(tb.dir)
    frames = T.box_frames(first, last, args.step, keyframes)
    source = {
        "front_end": path.relative_to(PROJECT_ROOT).as_posix(),
        "sha256": sha256_file(path),
        "boxes": "csrt_boxes",
        "video": cfg["real_shots"][shot]["video"],
        "fps": float(fe["fps"]),
        "step": args.step,
        "frames": [first, last],
        "landmark_keyframes": [f for f in keyframes if first <= f <= last],
        "front_end_version": cache_version(fe),
    }
    current = current_front_end_version()
    if source["front_end_version"] != current:
        print(f"WARNING {path} is a front end of version {source['front_end_version']}, "
              f"run_real_shot.py is at {current}: the drafts come from an older tracker. "
              "--refresh-front-end --redraft drafts from a current run "
              "(judged rows stay)")  # fmt: skip
    n = tb.draft(fe["t"], fe["csrt_boxes"], fe["boxes"], frames, source, redraft=args.redraft)
    tb.meta.update(video=source["video"], fps=source["fps"], step=args.step)
    tb.log(AI_WHO, f"{'redrafted' if args.redraft else 'drafted'} from {source['front_end']}: "
                   + ", ".join(f"{k} {v}" for k, v in n.items()))  # fmt: skip
    tb.save()
    return n


# ---------------------------------------------------------------------- frames


class Images:
    """Full-resolution frames of the box rows, extracted once (4K frames are large)."""

    def __init__(self, folder: Path, keep: int = 4):
        self.dir, self.keep, self.cache = folder, keep, {}

    def path(self, frame: int) -> Path:
        return self.dir / f"{frame:06d}.jpg"

    def extract(self, video: Path, frames) -> None:
        missing = [f for f in frames if not self.path(f).exists()]
        if not missing:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        print(f"extracting {len(missing)} frames to {self.dir} ...")
        for i, _, img in read_frames(video, missing):
            cv2.imwrite(str(self.path(i)), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

    def __call__(self, frame: int) -> np.ndarray:
        if frame not in self.cache:
            img = cv2.imread(str(self.path(frame)))
            if img is None:
                raise T.BoxError(f"frame image missing: {self.path(frame)}")
            self.cache[frame] = img
            while len(self.cache) > self.keep:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[frame]


def frames_folder(cfg: dict, shot: str) -> Path:
    return resolve(cfg["paths"]["outputs"]) / "target_boxes" / shot / "frames"


# ---------------------------------------------------------------------- drawing helpers


def _text(img, text: str, org, colour=WHITE, scale=0.5) -> None:
    (w, h), base = cv2.getTextSize(text, FONT, scale, 1)
    x0, y0 = max(0, org[0] - 2), max(0, org[1] - h - 3)
    x1, y1 = min(img.shape[1], org[0] + w + 2), min(img.shape[0], org[1] + base + 1)
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(np.uint8)
    cv2.putText(img, text, org, FONT, scale, colour, 1, cv2.LINE_AA)


def _rect(img, box, to_xy, colour, thick=2, dashed=False) -> None:
    (x0, y0), (x1, y1) = to_xy(box[0], box[1]), to_xy(box[0] + box[2], box[1] + box[3])
    if not dashed:
        cv2.rectangle(img, (x0, y0), (x1, y1), colour, thick, cv2.LINE_AA)
        return
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)),
                 ((x0, y1), (x0, y0))):  # fmt: skip
        n = max(1, int(np.hypot(b[0] - a[0], b[1] - a[1]) // 8))
        for k in range(0, n, 2):
            p = (int(a[0] + (b[0] - a[0]) * k / n), int(a[1] + (b[1] - a[1]) * k / n))
            q = (int(a[0] + (b[0] - a[0]) * (k + 1) / n), int(a[1] + (b[1] - a[1]) * (k + 1) / n))
            cv2.line(img, p, q, colour, 1, cv2.LINE_AA)


def _crop(img, cx: float, cy: float, hw: int, hh: int):
    """Crop centred on (cx, cy), padded at the border; returns (crop, x0, y0) in full-res px."""
    cx = float(np.clip(cx, 0, img.shape[1] - 1))
    cy = float(np.clip(cy, 0, img.shape[0] - 1))
    x0, y0 = int(round(cx)) - hw, int(round(cy)) - hh
    pad = cv2.copyMakeBorder(img, hh, hh, hw, hw, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    return pad[y0 + hh : y0 + 3 * hh, x0 + hw : x0 + 3 * hw], x0, y0


def guide_box(tb: T.TargetBoxes, frame: int):
    """Where to look on ``frame``: its box, its draft, else the nearest frame's box."""
    row = tb.rows.get(frame)
    if row is not None and row.box is not None:
        return row.box
    if tb.draft_box(frame) is not None:
        return tb.draft_box(frame)
    near = sorted((abs(f - frame), f) for f, r in tb.rows.items() if r.box is not None)
    return tb.rows[near[0][1]].box if near else None


def row_tag(tb: T.TargetBoxes, frame: int) -> str:
    row = tb.rows[frame]
    if row.is_draft:
        return "AI draft" + (" (CSRT lost)" if row.notes == T.NOTE_SHADOW else "")
    act = tb.meta["edits"].get(str(frame), {}).get("action", "edited")
    vis = "" if row.visibility in (T.FULL, T.NOT_VISIBLE) else f", {row.visibility}"
    rev = f", reviewed by {row.checked_by}" if tb.is_reviewed(frame) else ""
    return f"{row.annotator}: {act}{vis}{rev}"


# ---------------------------------------------------------------------- the window


class Session:
    """A person's pass over the box rows (the logic of the window, testable without one)."""

    def __init__(self, tb: T.TargetBoxes, who: str, start: int | None = None):
        if not who.strip() or who.strip().startswith("AI"):
            raise T.BoxError("annotating needs a person's name (--annotator)")
        self.tb, self.who = tb, who.strip()
        self.frames = sorted(tb.rows)
        if not self.frames:
            raise T.BoxError("no rows: run --draft first")
        drafts = [f for f in self.frames if tb.rows[f].is_draft]
        first = start if start is not None else (drafts[0] if drafts else self.frames[0])
        self.i = int(np.searchsorted(self.frames, first))
        self.i = min(self.i, len(self.frames) - 1)
        self.pending = None  # a new box (full-res) not saved yet
        self.centre = None  # crop centre chosen on the whole frame
        self.context = 0
        self.message = ""

    @property
    def frame(self) -> int:
        return self.frames[self.i]

    def goto(self, i: int) -> None:
        self.i = int(np.clip(i, 0, len(self.frames) - 1))
        self.pending, self.centre = None, None

    def next_draft(self) -> None:
        rows = self.tb.rows
        later = [k for k in range(self.i + 1, len(self.frames)) if rows[self.frames[k]].is_draft]
        if later:
            self.goto(later[0])
        else:
            self.message = "no AI draft after this frame"

    def decide(self, visibility: str) -> None:
        f = self.frame
        try:
            self.tb.decide(f, self.who, self.pending, visibility)
        except T.BoxError as e:
            self.message = str(e)
            return
        self.tb.save()
        self.message = f"frame {f}: {row_tag(self.tb, f)}"
        if self.i < len(self.frames) - 1:
            self.goto(self.i + 1)
        else:
            self.pending = None
            self.message += " (last frame)"


def render(ses: Session, images: Images, cw: int, ch: int, drag=None, help_on=False):
    tb, f = ses.tb, ses.frame
    img = images(f)
    row = tb.rows[f]
    guide = guide_box(tb, f)
    size = 40.0 if guide is None else max(guide[2], guide[3], 20.0)
    if ses.centre is not None:
        cx, cy = ses.centre
    elif guide is not None or ses.pending is not None:
        b = guide or ses.pending  # the view stays put while a new box is drawn
        cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
    else:
        cx, cy = img.shape[1] / 2, img.shape[0] / 2
    hw = max(40, int(size * CONTEXTS[ses.context] / 2))
    hh = max(30, int(hw * ch / cw))
    crop, x0, y0 = _crop(img, cx, cy, hw, hh)
    s = cw / crop.shape[1]
    view = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    ses.view = (x0, y0, s)

    def vxy(x, y):
        return int(round((x - x0) * s)), int(round((y - y0) * s))

    draft = tb.draft_box(f)
    if draft is not None and (row.box is None or not row.is_draft):
        _rect(view, draft, vxy, GREY, dashed=True)
    if row.box is not None:
        _rect(view, row.box, vxy, CYAN if row.is_draft else GREEN, 2)
    if ses.pending is not None:
        _rect(view, ses.pending, vxy, YELLOW, 2)
    if drag is not None:
        (ax, ay), (bx, by) = drag
        cv2.rectangle(view, vxy(ax, ay), vxy(bx, by), YELLOW, 1, cv2.LINE_AA)

    sh, sw = img.shape[:2]
    ts = SIDE / sw
    thumb = cv2.resize(img, (SIDE, int(sh * ts)), interpolation=cv2.INTER_AREA)
    ses.thumb, ses.thumb_h = ts, thumb.shape[0]
    cv2.rectangle(thumb, (int(x0 * ts), int(y0 * ts)), (int((x0 + 2 * hw) * ts),
                  int((y0 + 2 * hh) * ts)), WHITE, 1)  # fmt: skip
    if row.box is not None:
        b = row.box
        cv2.rectangle(thumb, (int(b[0] * ts), int(b[1] * ts)),
                      (int((b[0] + b[2]) * ts) + 1, int((b[1] + b[3]) * ts) + 1),
                      CYAN if row.is_draft else GREEN, 2)  # fmt: skip

    height = BAR + max(ch, thumb.shape[0] + 240) + FOOT
    canvas = np.full((height, cw + SIDE, 3), 30, np.uint8)
    canvas[BAR : BAR + ch, :cw] = view
    canvas[BAR : BAR + thumb.shape[0], cw:] = thumb
    n_draft = sum(r.is_draft for r in tb.rows.values())
    _text(canvas, f"frame {f}  t={row.t_s:.2f} s   {ses.i + 1}/{len(ses.frames)}   "
                  f"{n_draft} AI drafts left   context {CONTEXTS[ses.context]} car sizes",
          (8, 20), WHITE, 0.55)  # fmt: skip
    locked = tb.is_reviewed(f)
    _text(canvas, row_tag(tb, f) + ("   [locked: --reopen to edit]" if locked else ""),
          (8, 42), ORANGE if row.is_draft else GREEN, 0.55)  # fmt: skip
    y = BAR + thumb.shape[0] + 24
    lines = [
        f"box: {'none' if row.box is None else ' '.join(f'{v:.0f}' for v in row.box)}",
        f"visibility: {row.visibility or '(not judged)'}",
        f"note: {row.notes or '-'}" if row.notes.isascii() else "note: (see the CSV)",
    ]
    if ses.pending is not None:
        lines.append("new box: " + " ".join(f"{v:.0f}" for v in ses.pending))
    if help_on:
        lines += ["", "drag crop: new box", "click frame: recentre", "ENTER/y: save, full",
                  "p: save, partial", "n: not visible", "r: drop new box", "d/SPACE a: next prev",
                  "g: next draft", "z: context", "t: note", "q: quit"]  # fmt: skip
    for k, line in enumerate(lines):
        if line:
            _text(canvas, line, (cw + 8, y + 20 * k), WHITE, 0.45)
    _text(canvas, ses.message or "ENTER/y full   p partial   n not visible   drag = new box   "
                  "d next   a prev   g next draft   h help   q quit",
          (8, height - 22), YELLOW if ses.message else GREY, 0.5)  # fmt: skip
    return canvas


def gui(ses: Session, images: Images, cw: int, ch: int) -> int:
    win = f"target boxes: {ses.tb.meta.get('shot', '')}"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    state = {"drag": None, "help": False}

    def full(x, y):
        x0, y0, s = ses.view
        return x0 + x / s, y0 + (y - BAR) / s

    def on_mouse(ev, x, y, *_):
        in_crop = x < cw and BAR <= y < BAR + ch
        if ev == cv2.EVENT_LBUTTONDOWN and in_crop:
            p = full(x, y)
            state["drag"] = (p, p)
        elif ev == cv2.EVENT_MOUSEMOVE and state["drag"] is not None:
            x, y = min(max(x, 0), cw - 1), min(max(y, BAR), BAR + ch - 1)
            state["drag"] = (state["drag"][0], full(x, y))
        elif ev == cv2.EVENT_LBUTTONUP and state["drag"] is not None:
            (ax, ay), (bx, by) = state["drag"]
            state["drag"] = None
            if abs(bx - ax) >= 3 and abs(by - ay) >= 3:
                ses.pending = (min(ax, bx), min(ay, by), abs(bx - ax), abs(by - ay))
                ses.message = ""
        elif ev == cv2.EVENT_LBUTTONDOWN and x >= cw and BAR <= y < BAR + ses.thumb_h:
            ses.centre = ((x - cw) / ses.thumb, (y - BAR) / ses.thumb)

    cv2.setMouseCallback(win, on_mouse)
    while True:
        cv2.imshow(win, render(ses, images, cw, ch, state["drag"], state["help"]))
        k = cv2.waitKey(30) & 0xFF
        if k == 255:
            continue
        ses.message = ""
        if k in (ord("q"), 27):
            break
        if k in (13, 10, ord("y")):
            ses.decide(T.FULL)
        elif k == ord("p"):
            ses.decide(T.PARTIAL)
        elif k == ord("n"):
            ses.decide(T.NOT_VISIBLE)
        elif k == ord("r"):
            ses.pending, ses.centre = None, None
        elif k in (ord("d"), ord(" ")):
            ses.goto(ses.i + 1)
        elif k == ord("a"):
            ses.goto(ses.i - 1)
        elif k == ord("g"):
            ses.next_draft()
        elif k == ord("z"):
            ses.context = (ses.context + 1) % len(CONTEXTS)
        elif k == ord("h"):
            state["help"] = not state["help"]
        elif k == ord("t"):
            try:
                ses.tb.set_note(ses.frame, ses.who, input(f"note for frame {ses.frame}: "))
                ses.tb.save()
            except T.BoxError as e:
                ses.message = str(e)
    cv2.destroyAllWindows()
    st = ses.tb.status()
    print(f"saved: {st['human']} judged, {st['drafts']} AI drafts left, {st['reviewed']} reviewed")
    return 0


# ---------------------------------------------------------------------- review images, status


def write_sheets(tb: T.TargetBoxes, images: Images, out: Path, cols=8, per_sheet=48, tile=240):
    """Crops around every row's box (4 car sizes), labelled: the reviewer's check images."""
    tiles = []
    for f in sorted(tb.rows):
        row, img = tb.rows[f], images(f)
        guide = guide_box(tb, f)
        size = 40.0 if guide is None else max(guide[2], guide[3], 20.0)
        hw = max(40, int(size * 2))
        cx, cy = (img.shape[1] / 2, img.shape[0] / 2) if guide is None else (
            guide[0] + guide[2] / 2, guide[1] + guide[3] / 2)  # fmt: skip
        crop, x0, y0 = _crop(img, cx, cy, hw, hw)
        s = tile / crop.shape[1]
        t = cv2.resize(crop, (tile, tile), interpolation=cv2.INTER_CUBIC)

        def vxy(x, y, x0=x0, y0=y0, s=s):
            return int(round((x - x0) * s)), int(round((y - y0) * s))

        if row.box is not None:
            _rect(t, row.box, vxy, CYAN if row.is_draft else GREEN, 2)
        colour = ORANGE if row.is_draft else (GREEN if tb.is_reviewed(f) else WHITE)
        _text(t, f"{f}  t={row.t_s:.1f}s", (4, 16), colour, 0.45)
        tag = "AI draft" if row.is_draft else tb.meta["edits"].get(str(f), {}).get("action", "")
        tag += "" if row.visibility in ("", T.FULL) or row.is_draft else f" {row.visibility}"
        tag += "  R" if tb.is_reviewed(f) else ""
        _text(t, tag, (4, tile - 8), colour, 0.42)
        tiles.append(t)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("sheet_*.jpg"):
        old.unlink()
    paths = []
    for k in range(0, len(tiles), per_sheet):
        chunk = tiles[k : k + per_sheet]
        while len(chunk) % cols:
            chunk.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(chunk[i : i + cols]) for i in range(0, len(chunk), cols)])
        p = out / f"sheet_{k // per_sheet + 1:02d}.jpg"
        cv2.imwrite(str(p), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths.append(p)
    return paths


def _ranges(frames: list[int], step: int) -> str:
    if not frames:
        return "-"
    out, a, b = [], frames[0], frames[0]
    for f in frames[1:]:
        if f - b <= step:
            b = f
            continue
        out.append(f"{a}" if a == b else f"{a}-{b}")
        a = b = f
    out.append(f"{a}" if a == b else f"{a}-{b}")
    return ", ".join(out)


def print_status(tb: T.TargetBoxes, cfg: dict, shot: str) -> None:
    st = tb.status()
    src = tb.meta.get("draft_source", {})
    step = int(tb.meta.get("step", T.STEP))
    off_grid = [f for f in src.get("landmark_keyframes", []) if f % step]
    print(f"{shot}: {st['rows']} box frames (every {step} frames, plus {len(off_grid)} landmark "
          f"keyframes off that grid), drafts from {src.get('front_end', '-')} "
          f"({src.get('boxes', '-')})")  # fmt: skip
    print(f"  AI drafts not judged yet: {st['drafts']} ({st['drafts_no_box']} without a CSRT box, "
          f"{st['drafts_shadow']} CSRT shadow boxes after the track was lost)")  # fmt: skip
    acts = ", ".join(f"{k} {v}" for k, v in sorted(st["actions"].items()))
    print(f"  judged by a person: {st['human']}"
          + (f" ({acts}; partial {st['partial']})" if st["human"] else ""))  # fmt: skip
    print(f"  reviewed: {st['reviewed']}/{st['rows']}")
    if st["stale_reviews"]:
        print(f"  WARNING approvals voided by later changes: {_ranges(st['stale_reviews'], 10)}")
    if st["checked_by_without_approval"]:
        print("  WARNING checked_by filled without --approve (not reviewed): "
              f"{_ranges(st['checked_by_without_approval'], 10)}")  # fmt: skip
    fe = front_end_path(cfg, shot)
    if src.get("sha256") and fe.exists() and sha256_file(fe) != src["sha256"]:
        print("  NOTE the front end changed since drafting: --redraft refreshes the untouched "
              "drafts (judged rows stay)")  # fmt: skip
    current = current_front_end_version()
    if src and src.get("front_end_version") != current:
        print(f"  NOTE drafted from a front end of version {src.get('front_end_version')}, "
              f"run_real_shot.py is at {current}: --refresh-front-end --redraft")  # fmt: skip
    print(f"  still AI drafts: {_ranges(st['draft_frames'], step)}")


def parse_frames(tb: T.TargetBoxes, spec: str) -> list[int]:
    return sorted(tb.rows) if spec in ("", "all") else [int(x) for x in spec.split(",") if x]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shot", required=True, help="real_shots entry = annotation folder name")
    ap.add_argument("--config", default=None)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--annotator", default="")
    ap.add_argument("--draft", action="store_true", help="write drafts only (no window)")
    ap.add_argument("--redraft", action="store_true", help="also refresh untouched drafts")
    ap.add_argument(
        "--refresh-front-end",
        action="store_true",
        help="run run_real_shot.py --reuse first (redoes a stale front end)",
    )
    ap.add_argument("--step", type=int, default=T.STEP, help="frames between boxes")
    ap.add_argument("--test-shot", action="store_true", help="the front end may run a test shot")
    ap.add_argument("--frame", type=int, default=None, help="start the window at this frame")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--sheet", action="store_true", help="write the review images")
    ap.add_argument("--approve", action="store_true")
    ap.add_argument("--reviewer", default="")
    ap.add_argument("--review-date", default="", help="date the reviewer checked (YYYY-MM-DD)")
    ap.add_argument("--note", default="")
    ap.add_argument("--reopen", action="store_true")
    ap.add_argument("--who", default="")
    ap.add_argument("--why", default="")
    ap.add_argument("--frames", default="", help="--approve / --reopen: F,F,... or all")
    ap.add_argument("--crop-width", type=int, default=960)
    ap.add_argument("--crop-height", type=int, default=720)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.shot not in cfg["real_shots"]:
        ap.error(f"{args.shot} is not a real_shots entry of the config")
    shot_dir = resolve(args.root) / args.shot
    tb = T.TargetBoxes.load(shot_dir)
    try:
        if args.status:
            if not tb.rows:
                print(f"{args.shot}: no {T.FILE} yet (--draft)")
                return 0
            print_status(tb, cfg, args.shot)
            return 0
        if args.approve:
            done, drafts = tb.approve(
                parse_frames(tb, args.frames), args.reviewer, args.review_date, args.note
            )
            tb.save()
            print(f"{len(done)} boxes reviewed by {args.reviewer.strip()}")
            if drafts:
                print(f"{len(drafts)} AI drafts not approved (judge them in the window first): "
                      f"{_ranges(drafts, int(tb.meta.get('step', T.STEP)))}")  # fmt: skip
            return 0
        if args.reopen:
            out = tb.reopen(parse_frames(tb, args.frames), args.who, args.why)
            tb.save()
            print(f"{len(out)} boxes reopened")
            return 0
        if args.draft or args.redraft or args.refresh_front_end or not tb.rows:
            n = draft(tb, cfg, args.shot, args)
            print(f"{args.shot}: " + ", ".join(f"{k} {v}" for k, v in n.items())
                  + f" -> {shot_dir / T.FILE}")  # fmt: skip
            if args.draft or args.redraft:
                print_status(tb, cfg, args.shot)
                return 0
        images = Images(frames_folder(cfg, args.shot))
        images.extract(resolve(cfg["real_shots"][args.shot]["video"]), sorted(tb.rows))
        if args.sheet:
            for p in write_sheets(tb, images, frames_folder(cfg, args.shot).parent):
                print(p)
            return 0
        if not args.annotator:
            ap.error("annotating needs --annotator")
        ses = Session(tb, args.annotator, args.frame)
        return gui(ses, images, args.crop_width, args.crop_height)
    except T.BoxError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
