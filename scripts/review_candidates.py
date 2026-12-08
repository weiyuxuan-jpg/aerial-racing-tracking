"""Label stop-candidate packages by hand (task D-3; proposal 5.6) and sum the labels up.

    python scripts/review_candidates.py outputs/real/<shot>/candidates --reviewer "Name"
    python scripts/review_candidates.py outputs/stage_d/candidates/<shot> --reviewer "Name"
    python scripts/review_candidates.py --summary DIR [DIR ...]   # precision after review

Each candidate's clip (scripts/run_real_shot.py or scripts/stage_d_stops.py, task D-2) plays in a
loop, with its times, score and quality marks above it. Keys:
    1  true stop      2  false alarm      3  cannot determine
    c  type an apparent cause in the terminal (optional; e.g. "tracker on a parked car")
    space  pause / play      b  back to the previous candidate      q / ESC  quit
Only what the clip shows; never guess the cause of a stop (proposal 5.6: the system makes no
claim about causes, and neither does the label).

Labels go to <dir>/review_labels.csv (candidate_id, label, apparent_cause, reviewer, date,
start_s, end_s, configuration), one row per candidate, saved at once. A label is only ever written
by a person through this tool. The start and end times are kept with the label: if a rebuilt
package moves a candidate, its old label is reported as stale and the candidate counts as
unlabelled again. Precision after review = true stops / (true stops + false alarms); "cannot
determine" is left out and reported apart.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import cv2
import numpy as np

LABELS = ("true_stop", "false_alarm", "cannot_determine")
COLUMNS = [
    "candidate_id",
    "label",
    "apparent_cause",
    "reviewer",
    "date",
    "start_s",
    "end_s",
    "configuration",
]
FILE = "review_labels.csv"


class Package:
    """The candidates of one package folder and their labels (saved at every change)."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.cands = [
            json.loads((d / "candidate.json").read_text())
            for d in sorted(self.root.iterdir())
            if d.is_dir() and (d / "candidate.json").exists()
        ]
        self.labels = {r["candidate_id"]: r for r in read_labels(self.root)}

    def current(self, i: int) -> dict | None:
        """Candidate i's label if it still matches the candidate (same times), else None."""
        c = self.cands[i]
        r = self.labels.get(c["candidate_id"])
        return r if r is not None and _same(r, c) else None

    def label(self, i: int, label: str, cause: str, reviewer: str) -> None:
        if label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}, not {label!r}")
        if not reviewer.strip():
            raise ValueError("a label needs the reviewer's name (--reviewer)")
        c = self.cands[i]
        self.labels[c["candidate_id"]] = {
            "candidate_id": c["candidate_id"],
            "label": label,
            "apparent_cause": cause.strip(),
            "reviewer": reviewer.strip(),
            "date": dt.date.today().isoformat(),
            "start_s": c["start_s"],
            "end_s": c["end_s"],
            "configuration": c.get("configuration", ""),
        }
        self.save()

    def save(self) -> None:
        order = {c["candidate_id"]: k for k, c in enumerate(self.cands)}
        rows = sorted(self.labels.values(), key=lambda r: order.get(r["candidate_id"], 10**9))
        with (self.root / FILE).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, COLUMNS)
            w.writeheader()
            w.writerows({k: r.get(k, "") for k in COLUMNS} for r in rows)


def read_labels(root: Path) -> list[dict]:
    path = Path(root) / FILE
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _same(label: dict, cand: dict) -> bool:
    try:
        return all(abs(float(label[k]) - float(cand[k])) < 1e-3 for k in ("start_s", "end_s"))
    except (KeyError, TypeError, ValueError):
        return False


def summary(roots: list[Path]) -> dict:
    """Counts over the packages; precision after review leaves "cannot determine" out."""
    out = dict.fromkeys(LABELS, 0) | {"candidates": 0, "unlabelled": 0, "stale": []}
    for root in roots:
        pkg = Package(root)
        out["candidates"] += len(pkg.cands)
        for i, c in enumerate(pkg.cands):
            r = pkg.current(i)
            if r is None:
                out["unlabelled"] += 1
                if c["candidate_id"] in pkg.labels:
                    out["stale"].append(c["candidate_id"])
            else:
                out[r["label"]] += 1
    judged = out["true_stop"] + out["false_alarm"]
    out["precision_after_review"] = out["true_stop"] / judged if judged else None
    return out


def _header(c: dict, k: int, n: int, label: dict | None, paused: bool) -> list[str]:
    marks = [
        f"registration invalid {c.get('registration_invalid_fraction')}",
        f"monitor {c.get('monitor_events') or '-'}",
        f"in zone {c.get('in_zone_fraction')}",
    ]
    now = (
        f"label: {label['label']}"
        + (f" ({label['apparent_cause']})" if label and label["apparent_cause"] else "")
        if label
        else "label: -"
    )
    return [
        f"{c['candidate_id']} ({k + 1}/{n})  {c['start_s']}-{c['end_s']} s (peak {c.get('peak_s')})"
        f"  score {c.get('score')}  {now}" + ("  [paused]" if paused else ""),
        "; ".join(marks) + f"; background: {c.get('background_check') or '-'}",
        "1 true stop  2 false alarm  3 cannot determine  c cause  space pause  b back  q quit",
    ]


def gui(pkg: Package, reviewer: str) -> int:
    if not pkg.cands:
        print(f"{pkg.root}: no candidates")
        return 0
    todo = [i for i in range(len(pkg.cands)) if pkg.current(i) is None] or list(
        range(len(pkg.cands))
    )
    pos, win, cause = 0, f"review {pkg.root.name}", ""
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    while 0 <= pos < len(todo):
        i = todo[pos]
        c = pkg.cands[i]
        clip = pkg.root / c["candidate_id"] / "clip.mp4"
        cap = cv2.VideoCapture(str(clip)) if clip.exists() else None
        still = cv2.imread(str(pkg.root / c["candidate_id"] / "thumb.jpg"))
        frame, paused, step = still, False, None
        while True:
            if cap is not None and not paused:
                ok, f = cap.read()
                if not ok:  # loop the clip
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, f = cap.read()
                frame = f if ok else frame
            img = frame if frame is not None else np.full((400, 900, 3), 40, np.uint8)
            s = min(1.0, 1500 / img.shape[1], 800 / img.shape[0])
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            lines = _header(c, pos, len(todo), pkg.current(i), paused)
            head = np.zeros((26 * len(lines) + 8, img.shape[1], 3), np.uint8)
            for j, t in enumerate(lines):
                cv2.putText(
                    head,
                    t,
                    (8, 22 + 26 * j),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 230, 255) if j == 2 else (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            cv2.imshow(win, np.vstack([head, img]))
            k = cv2.waitKey(40) & 0xFF
            if k in (ord("q"), 27):
                step = "quit"
            elif k in (ord("1"), ord("2"), ord("3")):
                pkg.label(i, LABELS[k - ord("1")], cause, reviewer)
                cause, step = "", "next"
            elif k == ord("c"):
                cause = input(f"{c['candidate_id']}: apparent cause (empty = none): ")
            elif k == ord(" "):
                paused = not paused
            elif k == ord("b") and pos > 0:
                step = "back"
            if step:
                break
        if cap is not None:
            cap.release()
        if step == "quit":
            break
        pos += -1 if step == "back" else 1
    cv2.destroyAllWindows()
    left = sum(pkg.current(i) is None for i in range(len(pkg.cands)))
    print(f"{pkg.root}: {left} of {len(pkg.cands)} candidates without a label ({pkg.root / FILE})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="+", type=Path, help="candidate package folder(s)")
    ap.add_argument("--reviewer", default="")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        s = summary(args.dirs)
        p = s["precision_after_review"]
        print(
            f"{s['candidates']} candidates: {s['true_stop']} true stops, {s['false_alarm']} false "
            f"alarms, {s['cannot_determine']} cannot determine, {s['unlabelled']} unlabelled"
        )
        print(
            "precision after review: "
            + ("-" if p is None else f"{p:.3f}")
            + " (true / (true + false); cannot determine left out)"
        )
        if s["stale"]:
            print("stale labels (the candidate moved; label it again): " + ", ".join(s["stale"]))
        return 0
    if not args.reviewer.strip():
        ap.error("give --reviewer (or --summary)")
    if len(args.dirs) != 1:
        ap.error("label one package folder at a time")
    return gui(Package(args.dirs[0]), args.reviewer)


if __name__ == "__main__":
    sys.exit(main())
