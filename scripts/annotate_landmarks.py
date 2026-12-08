"""Click ground landmarks and tyre-contact points on a shot's keyframes (local OpenCV window).

Rules: docs/annotation_protocol.md. Files: data/annotations/<shot>/ (aerialrace.landmarks).

    # first run: create the folder and extract the keyframes (every --interval s) from the video
    python scripts/annotate_landmarks.py --shot shot01 --video data/raw/shot01_aerial.mp4 \
        --annotator "Name" [--interval 2.0] [--start F] [--end F] [--pair-offset-s 0.5]
    # later runs: continue where you left off (--frame F jumps to a keyframe)
    python scripts/annotate_landmarks.py --shot shot01 --annotator "Name"
    python scripts/annotate_landmarks.py --shot shot01 --status        # progress and warnings
    python scripts/annotate_landmarks.py --shot shot01 --previews      # review images
    # a person approves keyframes after checking the previews: the ONLY way to "reviewed"
    python scripts/annotate_landmarks.py --shot shot01 --approve --reviewer "Name" --frames all
    python scripts/annotate_landmarks.py --shot shot01 --reopen --who "Name" --why "..." --frames 48
    # AI drafts (scripts/draft_landmarks.py): re-click a random ~10 % of them without seeing the
    # drafts, BEFORE reviewing those keyframes; the distances measure the drafts' error
    python scripts/annotate_landmarks.py --shot shot01 --blind-check --checker "Name"
    # then judge every AI draft against the same landmark on R, side by side: correct / move /
    # delete (refused while a drafted keyframe has no blind-check result; --skip-blind-check)
    python scripts/annotate_landmarks.py --shot shot01 --review-drafts --reviewer "Name"

The window shows the keyframe (left) and, on the right, a zoom of the selected point and a guide:
the same landmark on the reference R (or on the keyframe that shares most landmarks).
Landmarks: green = also in R, cyan = not in R; hollow = AI draft nobody has touched yet, filled =
placed by a person; a red ring = more than 5 px off the homography
fitted to the other landmarks (check it). Magenta circles predict where a landmark should be
(from the landmarks already placed): a hint only, always click on the image feature itself.

Keys and mouse:
    left click (frame)   place the selected landmark / tyre roughly (the zoom centres there)
    left click (zoom)    place it precisely          right click   delete the nearest point
    i j k l              nudge the selected point by 0.5 px (up, left, down, right)
    n  new landmark (click it right away; no description asked)
    r  add / edit the description (optional; typed in the terminal)
    [ ]  previous / next landmark id     SPACE  next landmark missing on this keyframe
    m  landmark / tyre mode     1 2 3 4  tyre fl fr rl rr     e  tyre estimated (hidden) on/off
    x  delete the selected point     u  undo     p  predictions on/off     z  zoom 4 / 8 / 12
    c  zoom follows the mouse again     a d  previous / next keyframe     g  go to keyframe #
    s  save (also on every keyframe change and on quit)     h  help     q / ESC  save and quit
Saving sets the keyframe to "human_in_progress", never "reviewed".
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import cv2
import numpy as np

from aerialrace import landmarks as L
from aerialrace.config import resolve
from aerialrace.video import probe, read_frames

ROOT = "data/annotations"
FRAMES, PREVIEWS = "landmark_frames", "landmark_previews"
PANEL, GUIDE_H, BAR, FOOT = 440, 300, 52, 44
GREEN, CYAN, YELLOW, RED = (60, 200, 60), (230, 200, 40), (0, 230, 255), (40, 40, 240)
MAGENTA, GREY, ORANGE, WHITE = (220, 60, 220), (200, 200, 200), (0, 140, 255), (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX
CJK_FONTS = (  # for non-ASCII text (OpenCV's fonts draw it as "?")
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "C:/Windows/Fonts/msyh.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
)
_FONTS: dict[int, object] = {}


# ---------------------------------------------------------------------- setup


def create(shot_dir: Path, shot: str, video: str, args) -> L.LandmarkSet:
    """Keyframes every --interval s (plus pair frames), extracted to landmark_frames/."""
    info = probe(resolve(video))
    base = L.keyframe_indices(info.frame_count, info.fps, args.interval, args.start, args.end)
    pairs = {}
    if args.pair_offset_s:
        step = round(args.pair_offset_s * info.fps)
        pairs = {f + step: f for f in base if f + step < info.frame_count}
    wanted = sorted(set(base) | set(pairs))
    out = shot_dir / FRAMES
    out.mkdir(parents=True, exist_ok=True)
    t_s = {}
    print(f"extracting {len(wanted)} keyframes from {video} (decoding from frame 0) ...")
    for idx, t, img in read_frames(resolve(video), wanted):
        cv2.imwrite(str(out / f"{idx:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        t_s[idx] = t
    if not t_s:
        raise L.LandmarkError(f"no frames could be read from {video}")
    keyframes = [f for f in wanted if f in t_s]
    ls = L.LandmarkSet.create(
        shot_dir, shot, video, (info.width, info.height), info.fps, info.frame_count, keyframes,
        t_s, args.interval, args.seed, args.pair_offset_s,
        {p: f for p, f in pairs.items() if p in t_s},
    )  # fmt: skip
    ls.save(args.annotator, f"created from {video}: {len(keyframes)} keyframes")
    print(f"created {shot_dir}: reference frame {ls.reference}, keyframes {keyframes}")
    return ls


# ---------------------------------------------------------------------- editing (no GUI)


class Session:
    """Editing state of one shot; every action is a method, so it is testable without a window."""

    def __init__(self, ls: L.LandmarkSet, annotator: str, frame: int | None = None):
        if not annotator.strip():
            raise L.LandmarkError("an annotator name is required")
        if frame is not None and frame not in ls.keyframes:
            raise L.LandmarkError(f"frame {frame} is not a keyframe: {ls.keyframes}")
        self.ls, self.who = ls, annotator.strip()
        self.i = ls.keyframes.index(frame) if frame is not None else 0
        self.mode = "landmark"
        self.current = min(ls.registry) if ls.registry else None
        self.tyre = L.TYRES[0]
        self.undo_stack: list[tuple] = []
        self.edited: set[int] = set()
        self.dirty = False
        self.zoom_center: tuple[float, float] | None = None
        self.show_pred = True
        self.message = ""

    @property
    def frame(self) -> int:
        return self.ls.keyframes[self.i]

    @property
    def editable(self) -> bool:
        return self.ls.status(self.frame) != L.REVIEWED

    def _check(self) -> bool:
        if not self.editable:
            self.message = "keyframe is reviewed: reopen it (--reopen) to edit"
        return self.editable

    def _push(self) -> None:
        state = (self.i, self.ls.registry, self.ls.points, self.ls.tyres, self.current)
        self.undo_stack.append(copy.deepcopy(state))
        del self.undo_stack[:-200]

    def _touched(self) -> None:
        self.ls.mark_edited(self.frame, self.who)
        self.edited.add(self.frame)
        self.dirty = True

    def _clip(self, x: float, y: float) -> tuple[float, float]:
        w, h = self.ls.meta["width"], self.ls.meta["height"]
        return round(float(np.clip(x, 0, w - 1)), 1), round(float(np.clip(y, 0, h - 1)), 1)

    # -- points

    def selected(self) -> tuple[float, float] | None:
        """Position of the selected landmark / tyre on this keyframe (None if not placed)."""
        if self.mode == "tyre":
            v = self.ls.tyres.get(self.frame, {}).get(self.tyre)
            return None if v is None else (v[0], v[1])
        return self.ls.landmarks_on(self.frame).get(self.current)

    def place(self, x: float, y: float, centre_zoom: bool = True) -> None:
        if not self._check():
            return
        x, y = self._clip(x, y)
        self._push()
        if self.mode == "tyre":
            old = self.ls.tyres.get(self.frame, {}).get(self.tyre)
            est = old[2] if old else 0
            self.ls.tyres.setdefault(self.frame, {})[self.tyre] = [x, y, est, self.who]
        else:
            if self.current is None:
                self.current = self._register("")
            if self.frame == self.ls.reference:
                self.ls.registry[self.current].update(x_R=x, y_R=y, annotator=self.who)
            else:
                self.ls.points.setdefault(self.frame, {})[self.current] = [x, y, self.who]
        if centre_zoom:
            self.zoom_center = (x, y)
        self._touched()

    def nudge(self, dx: float, dy: float) -> None:
        p = self.selected()
        if p is not None:
            self.place(p[0] + dx, p[1] + dy, centre_zoom=False)

    def delete_selected(self) -> None:
        if not self._check() or self.selected() is None:
            return
        self._push()
        if self.mode == "tyre":
            self.ls.tyres[self.frame].pop(self.tyre)
        elif self.frame == self.ls.reference:
            self.ls.registry[self.current].update(x_R=None, y_R=None)
        else:
            self.ls.points[self.frame].pop(self.current)
        self._touched()

    def delete_nearest(self, x: float, y: float, radius: float) -> None:
        """Delete the landmark or tyre point within ``radius`` px (full resolution) of (x, y)."""
        cands = [(np.hypot(px - x, py - y), "landmark", i)
                 for i, (px, py) in self.ls.landmarks_on(self.frame).items()]  # fmt: skip
        cands += [(np.hypot(v[0] - x, v[1] - y), "tyre", k)
                  for k, v in self.ls.tyres.get(self.frame, {}).items()]  # fmt: skip
        cands = [c for c in cands if c[0] <= radius]
        if not cands:
            return
        _, kind, key = min(cands)
        self.mode = kind
        if kind == "tyre":
            self.tyre = key
        else:
            self.current = key
        self.delete_selected()

    # -- landmark ids

    def _register(self, description: str) -> int:
        i = self.ls.next_id()
        self.ls.registry[i] = {"description": description.strip(), "x_R": None, "y_R": None,
                               "annotator": self.who}  # fmt: skip
        return i

    def new_landmark(self, description: str = "") -> int:
        self._push()
        self.current = self._register(description)
        self.mode = "landmark"
        self.dirty = True
        return self.current

    def describe(self, description: str) -> None:
        if self.current is not None:
            self._push()
            self.ls.registry[self.current]["description"] = description.strip()
            self.dirty = True

    def select(self, step: int) -> None:
        ids = sorted(self.ls.registry)
        if not ids:
            return
        if self.current not in ids:
            self.current = ids[0]
        else:
            self.current = ids[(ids.index(self.current) + step) % len(ids)]
        self.mode = "landmark"
        self.zoom_center = self.selected()

    def next_missing(self) -> int | None:
        """The next id (after the selected one) that the guide keyframe has and this one lacks."""
        here = set(self.ls.landmarks_on(self.frame))
        g = self.guide()
        pool = set(self.ls.landmarks_on(g[0])) if g else set(self.ls.registry)
        missing = sorted(pool - here)
        if not missing:
            self.message = "every landmark of the guide keyframe is placed here"
            return None
        later = [i for i in missing if self.current is None or i > self.current]
        self.current = (later or missing)[0]
        self.mode = "landmark"
        pred = self.predictions()[0].get(self.current)
        self.zoom_center = pred
        return self.current

    # -- tyres

    def set_tyre(self, name: str) -> None:
        self.mode, self.tyre = "tyre", name
        self.zoom_center = self.selected()

    def toggle_estimated(self) -> None:
        v = self.ls.tyres.get(self.frame, {}).get(self.tyre)
        if v is not None and self._check():
            self._push()
            v[2] = 1 - int(v[2])
            self._touched()

    # -- navigation, undo

    def goto(self, i: int) -> None:
        self.i = int(np.clip(i, 0, len(self.ls.keyframes) - 1))
        self.zoom_center = self.selected()

    def undo(self) -> None:
        if not self.undo_stack:
            return
        self.i, self.ls.registry, self.ls.points, self.ls.tyres, self.current = (
            self.undo_stack.pop()
        )
        self.dirty = True

    # -- guide and predictions

    def guide(self) -> tuple[int, bool] | None:
        """(keyframe, linked): the keyframe linked by a homography (>= MIN_SHARED shared ids;
        R first), else the nearest annotated keyframe (linked False: positions shown as-is)."""
        link, n = self.ls.best_link(self.frame)
        if link is not None and n >= L.MIN_SHARED:
            return link, True
        done = [g for g in self.ls.keyframes if g != self.frame and self.ls.landmarks_on(g)]
        if not done:
            return None
        return min(done, key=lambda g: (abs(g - self.frame), g > self.frame)), False

    def predictions(self) -> tuple[dict, dict]:
        """(predicted id -> (x, y) for ids missing here, residual px of the placed ids)."""
        g = self.guide()
        if g is None:
            return {}, {}
        src, here = self.ls.landmarks_on(g[0]), self.ls.landmarks_on(self.frame)
        if not g[1]:
            return {i: p for i, p in src.items() if i not in here}, {}
        H, res = L.fit_link(src, here)
        if H is None:
            return {}, {}
        miss = [i for i in src if i not in here]
        if not miss:
            return {}, res
        pts = np.array([src[i] for i in miss], np.float64).reshape(-1, 1, 2)
        moved = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
        return {i: (float(p[0]), float(p[1])) for i, p in zip(miss, moved, strict=True)}, res

    # -- save

    def save(self) -> list[int]:
        saved = sorted(self.edited)
        self.ls.save(self.who, f"saved by {self.who}: keyframes {saved}" if saved else "")
        self.edited.clear()
        self.dirty = False
        return saved


# ---------------------------------------------------------------------- drawing


class Images:
    """Keyframe images, a few at a time (4K frames are large)."""

    def __init__(self, shot_dir: Path, keep: int = 4):
        self.dir, self.keep, self.cache = shot_dir / FRAMES, keep, {}

    def __call__(self, frame: int) -> np.ndarray:
        if frame not in self.cache:
            img = cv2.imread(str(self.dir / f"{frame:06d}.jpg"))
            if img is None:
                raise L.LandmarkError(f"keyframe image missing: {self.dir / f'{frame:06d}.jpg'}")
            self.cache[frame] = img
            while len(self.cache) > self.keep:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[frame]


class Layout:
    """Window geometry: the keyframe view on the left, zoom and guide panels on the right."""

    def __init__(self, size: tuple[int, int], max_w: int, max_h: int):
        w, h = size
        self.s = min(1.0, max_w / w, max_h / h)
        self.vw, self.vh = round(w * self.s), round(h * self.s)
        self.height = BAR + max(self.vh, PANEL + GUIDE_H) + FOOT
        self.width = self.vw + PANEL
        self.factor = 8
        self.zoom_origin = (0, 0)  # full-res pixel at the zoom panel's top-left corner

    def hit(self, x: int, y: int):
        """('view' | 'zoom', full-res x, full-res y) for a window pixel, or None."""
        if BAR <= y < BAR + self.vh and x < self.vw:
            return "view", x / self.s, (y - BAR) / self.s
        if self.vw <= x < self.vw + PANEL and BAR <= y < BAR + PANEL:
            ox, oy = self.zoom_origin
            return (
                "zoom",
                ox + (x - self.vw) / self.factor - 0.5,
                oy + (y - BAR) / self.factor - 0.5,
            )
        return None


def _font(px: int):
    if px not in _FONTS:
        _FONTS[px] = None
        try:
            from PIL import ImageFont

            for path in CJK_FONTS:
                if Path(path).exists():
                    _FONTS[px] = ImageFont.truetype(path, px)
                    break
        except ImportError:
            pass
    return _FONTS[px]


def _shade(img, x0: int, y0: int, x1: int, y1: int) -> None:
    """Darken a box (text background), clipped to the image."""
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(np.uint8)


def _label(img, text, org, colour, scale=0.45, thick=1) -> None:
    """Text on a darkened box (an outline drawn as thicker text is wider than the text itself
    with OpenCV 5's fonts); non-ASCII text (descriptions) through Pillow and a CJK font."""
    font = None if text.isascii() else _font(int(round(34 * scale)))
    if font is None:
        (w, h), base = cv2.getTextSize(text, FONT, scale, thick)
        _shade(img, org[0] - 2, org[1] - h - 3, org[0] + w + 2, org[1] + base + 1)
        cv2.putText(img, text, org, FONT, scale, colour, thick, cv2.LINE_AA)
        return
    from PIL import Image, ImageDraw

    rgb = Image.fromarray(img[:, :, ::-1])
    ImageDraw.Draw(rgb).text((org[0], org[1] - font.size), text, font=font,
                             fill=tuple(int(c) for c in colour[::-1]), stroke_width=2,
                             stroke_fill=(0, 0, 0))  # fmt: skip
    img[:] = np.asarray(rgb)[:, :, ::-1]


def _crop(img, cx: float, cy: float, hw: int, hh: int):
    """Crop centred on (cx, cy), padded at the image border; returns (crop, x0, y0)."""
    cx = float(np.clip(cx, 0, img.shape[1] - 1))
    cy = float(np.clip(cy, 0, img.shape[0] - 1))
    x0, y0 = int(round(cx)) - hw, int(round(cy)) - hh
    pad = cv2.copyMakeBorder(img, hh, hh, hw, hw, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    return pad[y0 + hh : y0 + 3 * hh + 1, x0 + hw : x0 + 3 * hw + 1], x0, y0


def draw_points(img, ses: Session, frame: int, to_xy, r: int, hints=None) -> None:
    """Landmarks and tyres of ``frame`` on ``img`` (``to_xy`` maps full-res px), with
    ``hints`` = (predictions, residuals, linked) from ``Session.predictions`` if given."""
    ls = ses.ls
    in_r = set(ls.landmarks_on(ls.reference))
    pred, res, linked = hints or ({}, {}, False)
    highlight = frame == ses.frame
    if ses.show_pred:
        for i, (x, y) in pred.items():
            p = to_xy(x, y)
            colour = MAGENTA if linked else GREY
            cv2.circle(img, p, r + 3, colour, 2, cv2.LINE_AA)
            _label(img, str(i), (p[0] + r + 3, p[1] - r), colour)
    for i, (x, y) in ls.landmarks_on(frame).items():
        p = to_xy(x, y)
        draft = ls.annotator_of(frame, i) == L.DRAFT
        cv2.circle(img, p, r, GREEN if i in in_r else CYAN, 2 if draft else -1, cv2.LINE_AA)
        if res.get(i, 0) > 5.0:
            cv2.circle(img, p, r + 6, RED, 2, cv2.LINE_AA)
        if highlight and ses.mode == "landmark" and i == ses.current:
            cv2.circle(img, p, r + 3, YELLOW, 2, cv2.LINE_AA)
        _label(img, str(i), (p[0] + r + 3, p[1] - r), WHITE)
    for k, v in ls.tyres.get(frame, {}).items():
        p = to_xy(v[0], v[1])
        cv2.rectangle(img, (p[0] - r, p[1] - r), (p[0] + r, p[1] + r), ORANGE, 1 if v[2] else -1)
        if highlight and ses.mode == "tyre" and k == ses.tyre:
            cv2.rectangle(
                img, (p[0] - r - 3, p[1] - r - 3), (p[0] + r + 3, p[1] + r + 3), YELLOW, 2
            )
        _label(img, k + ("?" if v[2] else ""), (p[0] + r + 3, p[1] + r + 3), ORANGE)


def render(ses: Session, images: Images, lay: Layout, mouse=None, show_help=False) -> np.ndarray:
    ls, f = ses.ls, ses.frame
    img = images(f)
    canvas = np.full((lay.height, lay.width, 3), 24, np.uint8)
    g = ses.guide()
    hints = (*ses.predictions(), bool(g and g[1]))
    view = cv2.resize(img, (lay.vw, lay.vh), interpolation=cv2.INTER_AREA)
    draw_points(view, ses, f, lambda x, y: (int(round(x * lay.s)), int(round(y * lay.s))), 5, hints)
    canvas[BAR : BAR + lay.vh, : lay.vw] = view

    # zoom on the selected point (or the mouse)
    centre = ses.zoom_center or (mouse if mouse else (img.shape[1] / 2, img.shape[0] / 2))
    hw = PANEL // (2 * lay.factor)
    crop, x0, y0 = _crop(img, centre[0], centre[1], hw, hw)
    lay.zoom_origin = (x0, y0)
    zoom = cv2.resize(crop, None, fx=lay.factor, fy=lay.factor, interpolation=cv2.INTER_NEAREST)
    zoom = zoom[:PANEL, :PANEL].copy()

    def zxy(x, y):
        return int(round((x - x0 + 0.5) * lay.factor)), int(round((y - y0 + 0.5) * lay.factor))

    draw_points(zoom, ses, f, zxy, 4, hints)
    cx, cy = zxy(x0 + hw, y0 + hw)  # the crop's centre pixel
    cv2.line(zoom, (cx, cy - 14), (cx, cy + 14), WHITE, 1)
    cv2.line(zoom, (cx - 14, cy), (cx + 14, cy), WHITE, 1)
    _label(zoom, f"zoom x{lay.factor}: click here to place precisely", (8, 18), WHITE)
    canvas[BAR : BAR + PANEL, lay.vw : lay.vw + PANEL] = zoom

    # guide: the selected landmark on the guide keyframe
    guide = np.full((GUIDE_H, PANEL, 3), 40, np.uint8)
    if ses.mode == "landmark" and g is not None:
        gp = ls.landmarks_on(g[0]).get(ses.current)
        if gp is not None:
            gcrop, gx0, gy0 = _crop(images(g[0]), gp[0], gp[1], PANEL // 6, GUIDE_H // 6)
            guide = cv2.resize(gcrop, None, fx=3, fy=3, interpolation=cv2.INTER_LINEAR)
            guide = guide[:GUIDE_H, :PANEL].copy()

            def gxy(x, y):
                return int(round((x - gx0 + 0.5) * 3)), int(round((y - gy0 + 0.5) * 3))

            draw_points(guide, ses, g[0], gxy, 4)
            where = "R" if g[0] == ls.reference else f"keyframe {g[0]}"
            _label(guide, f"guide: landmark {ses.current} on {where}", (8, 18), WHITE)
        else:
            _label(guide, f"landmark {ses.current} is not on keyframe {g[0]}", (8, 18), GREY)
    canvas[BAR + PANEL : BAR + PANEL + GUIDE_H, lay.vw : lay.vw + PANEL] = guide

    # status bars
    st = ls.status(f)
    here = ls.landmarks_on(f)
    shared_r = (
        len(set(here) & set(ls.landmarks_on(ls.reference))) if f != ls.reference else len(here)
    )
    ref = "  REFERENCE R" if f == ls.reference else ""
    head1 = (
        f"{ls.meta['shot']}  keyframe {ses.i + 1}/{len(ls.keyframes)}  frame {f}  "
        f"t={ls.t(f):.2f}s  [{st}]{ref}"
    )
    if ses.mode == "landmark":
        desc = ls.registry.get(ses.current, {}).get("description", "") if ses.current else ""
        sel = f"LANDMARK {ses.current if ses.current else '-'}: {desc or '(no description)'}"
    else:
        sel = f"TYRE {ses.tyre}"
    gtxt = "-" if g is None else f"{g[0]} ({'homography' if g[1] else 'positions as-is'})"
    drafts = sum(ls.annotator_of(f, i) == L.DRAFT for i in here)
    head2 = (f"{sel}   landmarks {len(here)} (in R {shared_r}, AI draft {drafts})   tyres "
             f"{len(ls.tyres.get(f, {}))}/4   guide {gtxt}   "
             f"{'UNSAVED' if ses.dirty else 'saved'}")  # fmt: skip
    _label(canvas, head1, (8, 20), WHITE, 0.55)
    _label(canvas, head2, (8, 43), YELLOW if ses.dirty else WHITE, 0.55)
    issues = [i.message for i in ls.validate([f])]
    foot = ses.message or ("; ".join(issues[:2]) if issues else "h: keys")
    _label(
        canvas, foot[:180], (8, lay.height - 16), ORANGE if (ses.message or issues) else GREY, 0.5
    )
    if show_help:
        lines = [ln for ln in __doc__.split("Keys and mouse:")[1].splitlines() if ln.strip()]
        box = canvas[BAR : BAR + 22 * len(lines) + 12, : min(lay.vw, 1000)]
        box[:] = (box * 0.25).astype(np.uint8)
        for j, ln in enumerate(lines):
            _label(canvas, ln.strip(), (12, BAR + 24 + 22 * j), WHITE, 0.5)
    return canvas


def write_preview(ses: Session, images: Images, frame: int, width: int = 1920) -> Path:
    """Review image: the keyframe with landmarks (id, split) and tyres, status in the header."""
    ls = ses.ls
    img = images(frame)
    s = width / img.shape[1]
    vis = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    link, _ = ls.best_link(frame)
    res = {}
    if frame != ls.reference and link is not None:
        res = L.fit_link(ls.landmarks_on(link), ls.landmarks_on(frame))[1]  # red ring if > 5 px
    draw_points(
        vis, ses, frame, lambda x, y: (int(round(x * s)), int(round(y * s))), 6, ({}, res, False)
    )
    split = ls.split_on(frame)
    for i, (x, y) in ls.landmarks_on(frame).items():
        _label(vis, split.get(i, ""), (int(x * s) + 9, int(y * s) + 16), GREY, 0.4)
    head = np.zeros((44, vis.shape[1], 3), np.uint8)
    st = ls.frame_state(frame)
    who = f"annotator {st.get('annotator') or '-'}  reviewer {st.get('reviewer') or '-'}"
    text = f"{ls.meta['shot']} frame {frame} t={ls.t(frame):.2f}s  status {st['status']}  {who}"
    if st["status"] != L.REVIEWED:
        text += "  NOT REVIEWED: not ground truth"
    _label(head, text, (8, 28), WHITE, 0.6)
    out = ls.dir / PREVIEWS / f"{frame:06d}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack([head, vis]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out


# ---------------------------------------------------------------------- window


def gui(ses: Session, images: Images, max_w: int, max_h: int) -> int:
    lay = Layout((ses.ls.meta["width"], ses.ls.meta["height"]), max_w, max_h)
    win = f"landmarks {ses.ls.meta['shot']}"
    state = {"mouse": None, "help": False}

    def on_mouse(ev, x, y, *_):
        hit = lay.hit(x, y)
        if hit is None:
            return
        where, fx, fy = hit
        if ev == cv2.EVENT_MOUSEMOVE and where == "view":
            state["mouse"] = (fx, fy)
        elif ev == cv2.EVENT_LBUTTONDOWN:
            ses.message = ""
            ses.place(fx, fy, centre_zoom=where == "view")
        elif ev == cv2.EVENT_RBUTTONDOWN:
            radius = 12 / lay.s if where == "view" else 12 / lay.factor
            ses.delete_nearest(fx, fy, radius)

    def save_now():
        for f in ses.save():
            write_preview(ses, images, f)

    def ask(prompt: str) -> str:
        print(prompt, end="", flush=True)
        try:
            return input()
        except EOFError:
            return ""

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    nudge = {ord("i"): (0, -0.5), ord("k"): (0, 0.5), ord("j"): (-0.5, 0), ord("l"): (0.5, 0)}
    while True:
        cv2.imshow(win, render(ses, images, lay, state["mouse"], state["help"]))
        k = cv2.waitKey(20) & 0xFF
        if k == 255:
            continue
        ses.message = ""
        if k in (ord("q"), 27):
            save_now()
            break
        if k == ord("h"):
            state["help"] = not state["help"]
        elif k == ord("s"):
            save_now()
            ses.message = "saved (human_in_progress; not reviewed)"
        elif k in (ord("a"), ord("d")):
            if ses.dirty:
                save_now()
            ses.goto(ses.i + (1 if k == ord("d") else -1))
        elif k == ord("g"):
            n = ask(f"keyframe number 1-{len(ses.ls.keyframes)}: ").strip()
            if n.isdigit():
                if ses.dirty:
                    save_now()
                ses.goto(int(n) - 1)
        elif k == ord("n"):
            i = ses.new_landmark()  # no terminal prompt, so the window keeps the focus
            ses.message = f"landmark {i} selected: click it (r adds a description, optional)"
        elif k == ord("r") and ses.current is not None:
            ses.describe(ask(f"description of landmark {ses.current}: "))
        elif k == ord("["):
            ses.select(-1)
        elif k == ord("]"):
            ses.select(1)
        elif k == ord(" "):
            ses.next_missing()
        elif k == ord("m"):
            ses.mode = "tyre" if ses.mode == "landmark" else "landmark"
            ses.zoom_center = ses.selected()
        elif k in (ord("1"), ord("2"), ord("3"), ord("4")):
            ses.set_tyre(L.TYRES[k - ord("1")])
        elif k == ord("e"):
            ses.toggle_estimated()
        elif k == ord("x"):
            ses.delete_selected()
        elif k == ord("u"):
            ses.undo()
        elif k == ord("p"):
            ses.show_pred = not ses.show_pred
        elif k == ord("z"):
            lay.factor = {4: 8, 8: 12, 12: 4}[lay.factor]
        elif k == ord("c"):
            ses.zoom_center = None
        elif k in nudge:
            ses.nudge(*nudge[k])
    cv2.destroyAllWindows()
    return 0


# ---------------------------------------------------------------------- blind check


class BlindCheck:
    """A person re-clicks sampled AI-drafted landmarks without seeing any draft (no GUI here)."""

    def __init__(self, ls: L.LandmarkSet, checker: str, fraction: float = 0.1, seed: int = 0):
        if not checker.strip():
            raise L.LandmarkError("a checker name is required")
        self.ls, self.who = ls, checker.strip()
        done = {(int(r["frame"]), int(r["id"])) for r in L.load_blind(ls.dir)}
        self.items = [it for it in L.blind_sample(ls, fraction, seed) if it not in done]
        self.k = 0
        self.click: tuple[float, float] | None = None
        self.zoom_center: tuple[float, float] | None = None

    @property
    def item(self) -> tuple[int, int] | None:
        return self.items[self.k] if self.k < len(self.items) else None

    def source(self) -> tuple[int, tuple[float, float]] | None:
        """Where the person can see what landmark to look for: R, else its first keyframe."""
        f, i = self.item
        for g in [self.ls.reference, *self.ls.keyframes]:
            if g != f and i in self.ls.landmarks_on(g):
                return g, self.ls.landmarks_on(g)[i]
        return None

    def place(self, x: float, y: float, centre_zoom: bool = True) -> None:
        w, h = self.ls.meta["width"], self.ls.meta["height"]
        self.click = (round(float(np.clip(x, 0, w - 1)), 1), round(float(np.clip(y, 0, h - 1)), 1))
        if centre_zoom:
            self.zoom_center = self.click

    def record(self, found: bool) -> dict | None:
        """Write the result of the current item and move on (None: confirm without a click)."""
        if self.item is None or (found and self.click is None):
            return None
        f, i = self.item
        dx, dy = self.ls.landmarks_on(f)[i]
        st = self.ls.frame_state(f).get("annotator", "")
        row = {"frame": f, "id": i, "draft_x": dx, "draft_y": dy, "found": int(found),
               "checker": self.who, "time": L.now(),
               "seen_before": int(st not in ("", L.DRAFT))}  # fmt: skip
        if found:
            x, y = self.click
            row.update(x=x, y=y, distance_px=round(float(np.hypot(x - dx, y - dy)), 2))
        L.append_blind(self.ls.dir, row)
        self.k += 1
        self.click = self.zoom_center = None
        return row


def render_blind(bc: BlindCheck, images: Images, lay: Layout, mouse=None) -> np.ndarray:
    """The keyframe with no landmark drawn, the zoom, and the landmark on its source frame."""
    f, i = bc.item
    img = images(f)
    canvas = np.full((lay.height, lay.width, 3), 24, np.uint8)
    view = cv2.resize(img, (lay.vw, lay.vh), interpolation=cv2.INTER_AREA)
    if bc.click:
        p = (int(round(bc.click[0] * lay.s)), int(round(bc.click[1] * lay.s)))
        cv2.drawMarker(view, p, YELLOW, cv2.MARKER_CROSS, 16, 2)
    canvas[BAR : BAR + lay.vh, : lay.vw] = view
    centre = bc.zoom_center or (mouse if mouse else (img.shape[1] / 2, img.shape[0] / 2))
    hw = PANEL // (2 * lay.factor)
    crop, x0, y0 = _crop(img, centre[0], centre[1], hw, hw)
    lay.zoom_origin = (x0, y0)
    zoom = cv2.resize(crop, None, fx=lay.factor, fy=lay.factor, interpolation=cv2.INTER_NEAREST)
    zoom = zoom[:PANEL, :PANEL].copy()
    if bc.click:
        zx = int(round((bc.click[0] - x0 + 0.5) * lay.factor))
        zy = int(round((bc.click[1] - y0 + 0.5) * lay.factor))
        cv2.drawMarker(zoom, (zx, zy), YELLOW, cv2.MARKER_CROSS, 24, 1)
    _label(zoom, f"zoom x{lay.factor}: click here to place precisely", (8, 18), WHITE)
    canvas[BAR : BAR + PANEL, lay.vw : lay.vw + PANEL] = zoom
    guide = np.full((GUIDE_H, PANEL, 3), 40, np.uint8)
    src = bc.source()
    if src is not None:
        g, (gx, gy) = src
        gcrop, gx0, gy0 = _crop(images(g), gx, gy, PANEL // 6, GUIDE_H // 6)
        guide = cv2.resize(gcrop, None, fx=3, fy=3, interpolation=cv2.INTER_LINEAR)
        guide = guide[:GUIDE_H, :PANEL].copy()
        c = (int(round((gx - gx0 + 0.5) * 3)), int(round((gy - gy0 + 0.5) * 3)))
        cv2.circle(guide, c, 7, GREEN, 2, cv2.LINE_AA)
        where = "R" if g == bc.ls.reference else f"keyframe {g}"
        _label(guide, f"find this point (landmark {i} on {where})", (8, 18), WHITE)
    canvas[BAR + PANEL : BAR + PANEL + GUIDE_H, lay.vw : lay.vw + PANEL] = guide
    desc = bc.ls.registry.get(i, {}).get("description", "")
    _label(canvas, f"BLIND CHECK {bc.k + 1}/{len(bc.items)}  keyframe {f}: find landmark {i}"
           f"  {desc}", (8, 20), WHITE, 0.55)  # fmt: skip
    _label(canvas, "click roughly on the frame, then precisely in the zoom;  ENTER confirm,  "
           "n cannot find it,  z zoom,  c zoom follows the mouse,  q stop (progress is kept)",
           (8, 43), YELLOW, 0.5)  # fmt: skip
    return canvas


def blind_gui(bc: BlindCheck, images: Images, max_w: int, max_h: int) -> int:
    if bc.item is None:
        print("nothing to check: every sampled draft has a blind-check result")
    lay = Layout((bc.ls.meta["width"], bc.ls.meta["height"]), max_w, max_h)
    win = f"blind check {bc.ls.meta['shot']}"
    state = {"mouse": None}

    def on_mouse(ev, x, y, *_):
        hit = lay.hit(x, y)
        if hit is None:
            return
        where, fx, fy = hit
        if ev == cv2.EVENT_MOUSEMOVE and where == "view":
            state["mouse"] = (fx, fy)
        elif ev == cv2.EVENT_LBUTTONDOWN:
            bc.place(fx, fy, centre_zoom=where == "view")

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    while bc.item is not None:
        cv2.imshow(win, render_blind(bc, images, lay, state["mouse"]))
        k = cv2.waitKey(20) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == 13:
            bc.record(True)
        elif k == ord("n"):
            bc.record(False)
        elif k == ord("z"):
            lay.factor = {4: 8, 8: 12, 12: 4}[lay.factor]
        elif k == ord("c"):
            bc.zoom_center = None
    cv2.destroyAllWindows()
    print(f"blind check: {L.blind_summary(L.load_blind(bc.ls.dir))}")
    return 0


# ---------------------------------------------------------------------- draft review


class DraftReview:
    """A person judges every AI-drafted point against the same landmark on R (no GUI here):
    correct (kept as drafted), moved (the person clicks the right spot) or deleted. Decisions go
    to draft_review.csv; a restart continues with the points not judged yet."""

    def __init__(self, ls: L.LandmarkSet, reviewer: str):
        if not reviewer.strip():
            raise L.LandmarkError("a reviewer name is required")
        self.ls, self.who = ls, reviewer.strip()
        done = {(int(r["frame"]), int(r["id"])) for r in L.load_draft_review(ls.dir)}
        self.items = [
            (f, i)
            for f in ls.keyframes
            if f != ls.reference and ls.status(f) != L.REVIEWED
            for i in sorted(ls.landmarks_on(f))
            if ls.annotator_of(f, i) == L.DRAFT and (f, i) not in done
        ]
        self.k = 0
        self.click: tuple[float, float] | None = None
        self.done: list[tuple[dict, list | None]] = []  # (row, the point before) for undo
        self.factor = 6
        self.origin = (0, 0)  # full-res pixel at the right panel's top-left corner

    @property
    def item(self) -> tuple[int, int] | None:
        return self.items[self.k] if self.k < len(self.items) else None

    def source(self) -> tuple[int, tuple[float, float]] | None:
        """The landmark where a person placed it: R, else the first keyframe a person set it."""
        f, i = self.item
        on_r = self.ls.landmarks_on(self.ls.reference).get(i)
        if on_r is not None:
            return self.ls.reference, on_r
        for g in self.ls.keyframes:
            if g != f and i in self.ls.landmarks_on(g) and self.ls.annotator_of(g, i) != L.DRAFT:
                return g, self.ls.landmarks_on(g)[i]
        return None

    def place(self, x: float, y: float) -> None:
        w, h = self.ls.meta["width"], self.ls.meta["height"]
        self.click = (round(float(np.clip(x, 0, w - 1)), 1), round(float(np.clip(y, 0, h - 1)), 1))

    def decide(self, decision: str) -> dict | None:
        """Record the current point as L.CORRECT / L.MOVED (needs a click) / L.DELETED."""
        if self.item is None or (decision == L.MOVED and self.click is None):
            return None
        f, i = self.item
        before = list(self.ls.points[f][i])
        row = {"frame": f, "id": i, "decision": decision, "draft_x": before[0],
               "draft_y": before[1], "reviewer": self.who, "time": L.now()}  # fmt: skip
        if decision != L.CORRECT:
            self.ls.mark_edited(f, self.who)
            if decision == L.MOVED:
                x, y = self.click
                self.ls.points[f][i] = [x, y, self.who]
                row.update(
                    x=x, y=y, shift_px=round(float(np.hypot(x - before[0], y - before[1])), 2)
                )
            else:
                self.ls.points[f].pop(i)
            self.ls.save(
                self.who, f"draft review by {self.who}: keyframe {f} landmark {i} {decision}"
            )
        L.write_draft_review(self.ls.dir, [*L.load_draft_review(self.ls.dir), row])
        self.done.append((row, before))
        self.k += 1
        self.click = None
        return row

    def skip(self) -> None:
        if self.item is not None:
            self.k += 1
            self.click = None

    def undo(self) -> None:
        """Take back the last decision of this session (the point is restored as drafted)."""
        if not self.done:
            return
        row, before = self.done.pop()
        f, i = int(row["frame"]), int(row["id"])
        if row["decision"] != L.CORRECT:
            self.ls.points.setdefault(f, {})[i] = before
            self.ls.save(self.who, f"draft review by {self.who}: keyframe {f} landmark {i} undone")
        rows = L.load_draft_review(self.ls.dir)
        keep = [r for r in rows if not (int(r["frame"]) == f and int(r["id"]) == i
                                        and r["time"] == row["time"])]  # fmt: skip
        L.write_draft_review(self.ls.dir, keep)
        self.k = self.items.index((f, i))
        self.click = None


def _tick(img, p, colour, r=18, gap=5) -> None:
    """Four ticks and a thin ring around ``p``, leaving the pixel itself visible."""
    x, y = p
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        cv2.line(
            img, (x + dx * gap, y + dy * gap), (x + dx * r, y + dy * r), colour, 2, cv2.LINE_AA
        )
    cv2.circle(img, p, r + 4, colour, 1, cv2.LINE_AA)


def render_review(rv: DraftReview, images: Images, panel: int = 480) -> np.ndarray:
    """Left: the landmark where a person placed it (R). Right: the AI draft on the keyframe,
    same zoom. Below: both whole frames with the point marked."""
    ls, (f, i) = rv.ls, rv.item
    gap, hw = 8, panel // (2 * rv.factor)
    w, h = ls.meta["width"], ls.meta["height"]
    th = round(panel * h / w)
    canvas = np.full((BAR + panel + th + FOOT, 2 * panel + gap, 3), 24, np.uint8)

    def zoom(img, cx, cy):
        crop, x0, y0 = _crop(img, cx, cy, hw, hw)
        z = cv2.resize(crop, None, fx=rv.factor, fy=rv.factor, interpolation=cv2.INTER_NEAREST)
        return z[:panel, :panel].copy(), x0, y0

    def zxy(x, y, x0, y0):
        return int(round((x - x0 + 0.5) * rv.factor)), int(round((y - y0 + 0.5) * rv.factor))

    src = rv.source()
    dx, dy = ls.landmarks_on(f)[i]
    right, x0, y0 = zoom(images(f), dx, dy)
    rv.origin = (x0, y0)
    _tick(right, zxy(dx, dy, x0, y0), CYAN)
    if rv.click:
        cv2.drawMarker(right, zxy(*rv.click, x0, y0), YELLOW, cv2.MARKER_CROSS, 30, 2)
    _label(right, f"keyframe {f} (t={ls.t(f):.1f}s): AI draft  [zoom x{rv.factor}]", (8, 18), CYAN)
    left = np.full((panel, panel, 3), 40, np.uint8)
    if src is not None:
        g, (gx, gy) = src
        left, gx0, gy0 = zoom(images(g), gx, gy)
        _tick(left, zxy(gx, gy, gx0, gy0), GREEN)
        where = "R" if g == ls.reference else f"keyframe {g}"
        _label(left, f"{where}: landmark {i} as a person placed it", (8, 18), GREEN)
    canvas[BAR : BAR + panel, :panel] = left
    canvas[BAR : BAR + panel, panel + gap :] = right
    for col, (g, (px, py), c) in enumerate(
        [(src[0], src[1], GREEN)] * (src is not None) + [(f, (dx, dy), CYAN)]
    ):
        col = col if src is not None else 1
        t = cv2.resize(images(g), (panel, th), interpolation=cv2.INTER_AREA)
        cv2.circle(t, (int(px * panel / w), int(py * panel / w)), 9, c, 2, cv2.LINE_AA)
        x = col * (panel + gap)
        canvas[BAR + panel : BAR + panel + th, x : x + panel] = t
    desc = ls.registry.get(i, {}).get("description", "")
    s = L.draft_review_summary([r for r, _ in rv.done])
    _label(canvas, f"DRAFT REVIEW {rv.k + 1}/{len(rv.items)}   keyframe {f}   landmark {i}   "
           f"{desc}", (8, 20), WHITE, 0.55)  # fmt: skip
    _label(canvas, f"this session: correct {s['correct']}  moved {s['moved']}  deleted "
           f"{s['deleted']}", (8, 43), GREY, 0.5)  # fmt: skip
    keys = (
        "y / ENTER  same point (correct)    x  wrong point (delete)    click right panel, "
        "then ENTER  move it there    s skip    b undo    z zoom    q quit (progress kept)"
    )
    _label(canvas, keys, (8, canvas.shape[0] - 16), YELLOW, 0.45)
    return canvas


def review_gui(rv: DraftReview, images: Images, panel: int) -> int:
    if rv.item is None:
        print("nothing to review: every AI draft has a decision")
        return 0
    win = f"draft review {rv.ls.meta['shot']}"

    def on_mouse(ev, x, y, *_):
        ox = panel + 8
        if ev == cv2.EVENT_LBUTTONDOWN and ox <= x < ox + panel and BAR <= y < BAR + panel:
            rv.place(rv.origin[0] + (x - ox) / rv.factor - 0.5,
                     rv.origin[1] + (y - BAR) / rv.factor - 0.5)  # fmt: skip

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    while rv.item is not None:
        cv2.imshow(win, render_review(rv, images, panel))
        k = cv2.waitKey(20) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == 13:
            rv.decide(L.MOVED if rv.click else L.CORRECT)
        elif k == ord("y"):
            rv.click = None
            rv.decide(L.CORRECT)
        elif k == ord("x"):
            rv.decide(L.DELETED)
        elif k == ord("s"):
            rv.skip()
        elif k == ord("b"):
            rv.undo()
        elif k == ord("z"):
            rv.factor = {4: 6, 6: 8, 8: 12, 12: 4}[rv.factor]
    cv2.destroyAllWindows()
    print(f"draft review: {L.draft_review_summary(L.load_draft_review(rv.ls.dir))}")
    return 0


# ---------------------------------------------------------------------- cli


def parse_frames(ls: L.LandmarkSet, spec: str) -> list[int]:
    return ls.keyframes if spec in ("", "all") else [int(x) for x in spec.split(",") if x]


def print_status(ls: L.LandmarkSet) -> None:
    usable = set(ls.usable_frames())
    for f in ls.keyframes:
        st = ls.frame_state(f)
        n, nt = len(ls.landmarks_on(f)), len(ls.tyres.get(f, {}))
        tag = "R " if f == ls.reference else "  "
        print(f"{tag}{f:6d}  t={ls.t(f):7.2f}s  {L.STATUS_ZH[st['status']]:10s} "
              f"landmarks {n:2d}  tyres {nt}/4  reviewer {st.get('reviewer') or '-'}"
              f"{'  usable' if f in usable else ''}")  # fmt: skip
    for i in ls.validate():
        print(f"{i.level.upper():7s} frame {i.frame}: {i.message}")
    prov = ls.provenance()
    print(f"landmark points: {prov['person']} placed by a person, {prov['ai_draft']} AI drafts "
          "not touched since")  # fmt: skip
    rows = L.load_blind(ls.dir)
    if rows:
        print(f"blind check of the AI drafts: {L.blind_summary(rows)}")
    rows = L.load_draft_review(ls.dir)
    if rows:
        print(f"draft review (side by side): {L.draft_review_summary(rows)}")
    print(f"{len(ls.registry)} landmark ids; {len(usable)}/{len(ls.keyframes)} keyframes usable")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shot", required=True, help="folder name under --root")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--video", default=None, help="first run only: the shot's video")
    ap.add_argument("--annotator", default="")
    ap.add_argument("--interval", type=float, default=2.0, help="keyframe spacing, s")
    ap.add_argument("--start", type=int, default=0, help="first frame of the shot segment")
    ap.add_argument("--end", type=int, default=None, help="last frame of the shot segment")
    ap.add_argument("--pair-offset-s", type=float, default=None,
                    help="also a keyframe this long after each one (speed reference)")  # fmt: skip
    ap.add_argument("--seed", type=int, default=0, help="seed of the est / eval split")
    ap.add_argument("--frame", type=int, default=None, help="start at this keyframe")
    ap.add_argument("--max-width", type=int, default=1280, help="width of the keyframe view")
    ap.add_argument("--max-height", type=int, default=860)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--previews", action="store_true", help="write every keyframe's review image")
    ap.add_argument("--approve", action="store_true")
    ap.add_argument("--reviewer", default="")
    ap.add_argument("--review-date", default="", help="date the reviewer checked it (YYYY-MM-DD)")
    ap.add_argument("--note", default="")
    ap.add_argument("--reopen", action="store_true")
    ap.add_argument("--who", default="")
    ap.add_argument("--why", default="")
    ap.add_argument("--frames", default="", help="for --approve / --reopen: F,F,... or all")
    ap.add_argument("--blind-check", action="store_true", help="re-click sampled AI drafts")
    ap.add_argument("--checker", default="", help="--blind-check: who clicks")
    ap.add_argument("--fraction", type=float, default=0.1, help="--blind-check: share sampled")
    ap.add_argument("--blind-seed", type=int, default=0)
    ap.add_argument(
        "--review-drafts", action="store_true", help="judge each AI draft against R, side by side"
    )
    ap.add_argument(
        "--skip-blind-check", action="store_true", help="--review-drafts with no blind check"
    )
    ap.add_argument("--panel", type=int, default=480, help="--review-drafts: zoom panel size")
    args = ap.parse_args()

    shot_dir = resolve(args.root) / args.shot
    try:
        if not (shot_dir / L.META).exists():
            if not args.video or not args.annotator:
                ap.error("first run: give --video and --annotator to create the folder")
            ls = create(shot_dir, args.shot, args.video, args)
        else:
            ls = L.LandmarkSet.load(shot_dir)
            if args.video and str(args.video) != ls.meta["video"]:
                print(f"note: --video ignored, the folder uses {ls.meta['video']}")
        if args.status:
            print_status(ls)
            return 0
        if args.approve:
            frames = parse_frames(ls, args.frames)
            if args.frames in ("", "all"):
                frames = [f for f in frames if ls.landmarks_on(f)]
            for f in frames:
                for i in ls.validate([f]):
                    print(f"{i.level.upper()} frame {f}: {i.message}")
                ls.approve(f, args.reviewer, args.review_date, args.note)
                print(f"keyframe {f}: reviewed by {args.reviewer}")
            ls.save()
            return 0
        if args.reopen:
            if not args.who:
                ap.error("--reopen needs --who")
            for f in parse_frames(ls, args.frames):
                ls.reopen(f, args.who, args.why)
                print(f"keyframe {f}: reopened ({L.IN_PROGRESS})")
            ls.save()
            return 0
        images = Images(shot_dir)
        if args.review_drafts:
            missing = L.blind_missing(ls)
            if missing and not args.skip_blind_check:
                ap.error(f"no blind-check result yet on keyframes {missing}: run --blind-check "
                         "first (--fraction 0.01 checks one draft per keyframe), or give "
                         "--skip-blind-check to judge the drafts without one")  # fmt: skip
            rv = DraftReview(ls, args.reviewer)
            logged = any("without a blind check" in h["what"] for h in ls.meta["history"])
            if missing and not logged:  # record the decision once, not on every restart
                ls.save(rv.who, f"draft review started without a blind check on {missing} "
                                f"(--skip-blind-check, {rv.who})")  # fmt: skip
            return review_gui(rv, images, args.panel)
        if args.blind_check:
            bc = BlindCheck(ls, args.checker, args.fraction, args.blind_seed)
            return blind_gui(bc, images, args.max_width, args.max_height)
        if args.previews:
            ses = Session(ls, args.annotator or "preview")
            for f in ls.keyframes:
                print(write_preview(ses, images, f))
            return 0
        if not args.annotator:
            ap.error("annotating needs --annotator")
        return gui(Session(ls, args.annotator, args.frame), images, args.max_width, args.max_height)
    except L.LandmarkError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
