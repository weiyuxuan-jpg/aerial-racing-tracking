"""Confirm or reject stop candidates and add missed stops (task 0-3; protocol section 8).

    python scripts/confirm_stops.py --shot hua2 --annotator "Name"       # one candidate at a time
    # a stop the candidates missed:
    python scripts/confirm_stops.py --shot hua2 --annotator "Name" --add 12.5 15.0 --context unknown
        [--pit] [--note "..."]
    python scripts/confirm_stops.py --summary          # confirmed stops per shot, stratum and role

Keys in the window:
    y  a real stop (then 1-5: context)      n  not a stop      u  cannot tell
    p  in the pit lane / pit entry or exit / grid (toggle, before y)
    b  back to the previous candidate (its decision is cleared)      q / ESC  quit
    context: 1 incident  2 mechanical  3 neutralisation  4 congestion  5 unknown
A stop is a car on the track that stays at low speed or still for at least 1 s after moving
(protocol section 8). Only what the footage shows; never guess the cause (unknown is fine).
Decisions are saved at once: stop_candidates.csv keeps every decision; stops.csv gets the
confirmed stops (stop_id s_<cand>) and the added ones (stop_id m<n>).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
from pathlib import Path

import cv2
import numpy as np

from aerialrace.config import resolve
from aerialrace.shots import load_shots

OUT = "data/annotations"
CONTEXTS = ("incident", "mechanical", "neutralisation", "congestion", "unknown")
STOP_COLUMNS = ["stop_id", "start_s", "end_s", "context", "in_pit_or_grid", "annotator",
                "checked_by", "notes"]  # fmt: skip
AI = "AI candidate (scripts/stop_candidates.py)"


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write(path: Path, cols: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows({c: r.get(c, "") for c in cols} for r in rows)


def add_stop(stop_path: Path, start: float, end: float, context: str, pit: bool, who: str,
             note: str = "") -> str:  # fmt: skip
    """Append a stop the candidates missed (stop_id m<n>); returns its id."""
    rows = read(stop_path)
    n = 1 + max([int(r["stop_id"][1:]) for r in rows if r["stop_id"].startswith("m")] or [0])
    rows.append({"stop_id": f"m{n}", "start_s": start, "end_s": end, "context": context,
                 "in_pit_or_grid": int(pit), "annotator": who, "checked_by": "",
                 "notes": note or "added by hand (not among the candidates)"})  # fmt: skip
    stop_path.parent.mkdir(parents=True, exist_ok=True)
    write(stop_path, STOP_COLUMNS, rows)
    return f"m{n}"


class Shot:
    """The candidates and stops of one shot; every change is written at once."""

    def __init__(self, name: str):
        self.dir = resolve(OUT) / name
        self.cand_path, self.stop_path = self.dir / "stop_candidates.csv", self.dir / "stops.csv"
        if not self.cand_path.exists():
            raise SystemExit(f"no {self.cand_path}: run scripts/stop_candidates.py --shots {name}")
        with self.cand_path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            self.cols, self.cands = list(reader.fieldnames or []), list(reader)

    def decide(self, i: int, decision: str, who: str, context: str = "", pit: bool = False):
        c = self.cands[i]
        c.update(decision=decision, context=context if decision == "stop" else "",
                 in_pit_or_grid=int(pit) if decision == "stop" else "", decided_by=who,
                 decided_on=dt.date.today().isoformat())  # fmt: skip
        self.save()

    def clear(self, i: int) -> None:
        self.cands[i].update(decision="", context="", in_pit_or_grid="", decided_by="",
                             decided_on="")  # fmt: skip
        self.save()

    def save(self) -> None:
        write(self.cand_path, self.cols, self.cands)
        manual = [r for r in read(self.stop_path) if not r["stop_id"].startswith("s_")]
        confirmed = [
            {"stop_id": f"s_{c['cand_id']}", "start_s": c["start_s"], "end_s": c["end_s"],
             "context": c["context"], "in_pit_or_grid": c["in_pit_or_grid"], "annotator": AI,
             "checked_by": c["decided_by"],
             "notes": f"times from sampled frames (one sample interval); time base "
                      f"{c['time_base']}; region {c['region']}"}
            for c in self.cands if c["decision"] == "stop"
        ]  # fmt: skip
        write(self.stop_path, STOP_COLUMNS, confirmed + manual)


def show(shot: Shot, i: int, pit: bool, mode: str) -> np.ndarray:
    c = shot.cands[i]
    img = cv2.imread(str(shot.dir / "stop_candidates" / f"{c['cand_id']}.jpg"))
    if img is None:
        img = np.full((400, 900, 3), 40, np.uint8)
    s = min(1.0, 1500 / img.shape[1], 820 / img.shape[0])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    span = f"{c['start_s']}-{c['end_s']} s ({c['duration_s']} s)"
    where = f"{shot.dir.name}  {c['cand_id']} ({i + 1}/{len(shot.cands)})"
    before = f"start: {c['start_evidence']} (before {c['speed_before_cs'] or '-'} car sizes/s)"
    after = f"end: {c['end_evidence']} (after {c['speed_after_cs'] or '-'})"
    keys = (
        "context? 1 incident 2 mechanical 3 neutralisation 4 congestion 5 unknown"
        if mode == "ctx"
        else "y stop  n not a stop  u cannot tell  p pit/grid  b back  q quit"
    )
    lines = [
        f"{where}  {span}  region {c['region']}  decision: {c['decision'] or '-'}",
        f"{before}   {after}   pit/grid: {'YES' if pit else 'no'}",
        keys,
    ]
    head = np.zeros((26 * len(lines) + 8, img.shape[1], 3), np.uint8)
    for j, t in enumerate(lines):
        cv2.putText(head, t, (8, 22 + 26 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 230, 255) if j == 2 else (255, 255, 255), 1, cv2.LINE_AA)  # fmt: skip
    return np.vstack([head, img])


def gui(shot: Shot, who: str) -> int:
    todo = [i for i, c in enumerate(shot.cands) if not c["decision"]]
    if not todo:
        print(f"{shot.dir.name}: every candidate has a decision")
        return 0
    pos, pit, mode, win = 0, False, "", f"stops {shot.dir.name}"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    while 0 <= pos < len(todo):
        i = todo[pos]
        cv2.imshow(win, show(shot, i, pit, mode))
        k = cv2.waitKey(30) & 0xFF
        if k == 255:
            continue
        if k in (ord("q"), 27):
            break
        if mode == "ctx":
            if ord("1") <= k <= ord("5"):
                shot.decide(i, "stop", who, CONTEXTS[k - ord("1")], pit)
                pos, pit, mode = pos + 1, False, ""
            elif k == ord("p"):
                pit = not pit
            continue
        if k == ord("y"):
            mode = "ctx"
        elif k in (ord("n"), ord("u")):
            shot.decide(i, "not_stop" if k == ord("n") else "unsure", who)
            pos, pit = pos + 1, False
        elif k == ord("p"):
            pit = not pit
        elif k == ord("b") and pos > 0:
            pos -= 1
            shot.clear(todo[pos])
    cv2.destroyAllWindows()
    left = sum(not c["decision"] for c in shot.cands)
    print(f"{shot.dir.name}: {left} candidates without a decision; stops in {shot.stop_path}")
    return 0


MIN_REAL_STOPS = 10  # proposal 6.1: annotated real stops in the test shots for real-data RQ3


def onset_before_clip(stop: dict, cands: dict[str, dict]) -> bool:
    """Protocol section 8: a stop the car was already in when the clip begins counts as a stop,
    is marked apart and stays out of the onset-time evaluation (its speed before stopping is not
    seen). A confirmed candidate says so in its start evidence; a stop added by hand, by
    starting at 0 s. ``cands``: the shot's candidates by cand_id."""
    if stop["stop_id"].startswith("s_") and stop["stop_id"][2:] in cands:
        return cands[stop["stop_id"][2:]].get("start_evidence") == "from_first_sample"
    return float(stop["start_s"]) <= 0


def summary() -> int:
    """Confirmed stops per shot, and per stratum and role, never pooled across strata: the
    proposal's threshold (MIN_REAL_STOPS) is checked for each stratum on its own, and other
    strata or supplementary shots never make up a stratum's count. "Outside pit / grid" means
    in_pit_or_grid = 0: it includes stops off the racing surface (e.g. Solberg's, in the vines),
    which stops.csv does not mark separately. "Before clip": stops outside pit / grid whose onset
    precedes the clip (``onset_before_clip``); they count, but not for onset timing. Counts cover
    the confirmed candidates (and stops added by hand), not every stop a video may hold."""
    reg = load_shots()
    rows, tot = [], {}
    for s in reg.shots.values():
        d = resolve(OUT) / s.name
        cands, stops = read(d / "stop_candidates.csv"), read(d / "stops.csv")
        by_id = {c["cand_id"]: c for c in cands}
        outside = [r for r in stops if str(r.get("in_pit_or_grid")) != "1"]
        before = sum(onset_before_clip(r, by_id) for r in outside)
        open_ = sum(not c.get("decision") for c in cands)
        rows.append((s.name, s.stratum, s.role or "-", s.core, len(cands), open_, len(outside),
                     before, len(stops) - len(outside)))  # fmt: skip
        key = (s.stratum, s.role or "-")
        n_out, n_before, n_pit = tot.get(key, (0, 0, 0))
        tot[key] = (n_out + len(outside), n_before + before, n_pit + len(stops) - len(outside))
    print(f"{'shot':15s} {'stratum':10s} {'role':5s} core  cand  open  stops  before  pit/grid")
    print(f"{'':37s}(stops = outside pit / grid; before = of them, onset before the clip)")
    for r in rows:
        name, stratum, role, core, n_c, n_open, n_on, n_before, n_pit = r
        counts = f"{n_c:4d}  {n_open:4d}  {n_on:5d}  {n_before:6d}  {n_pit:4d}"
        print(f"{name:15s} {stratum:10s} {role:5s} {core!s:5s} {counts}")
    for (stratum, role), (n_out, n_before, n_pit) in sorted(tot.items()):
        print(f"{stratum} / {role}: {n_out} stops outside pit / grid ({n_before} with the onset "
              f"before the clip), {n_pit} in pit / grid")  # fmt: skip
    print(f"feasibility (c), per stratum (threshold >= {MIN_REAL_STOPS} test-shot stops outside "
          "pit / grid; never pooled across strata):")  # fmt: skip
    for stratum in reg.strata:
        tests = [s for s in reg.select("test", stratum)]
        if not tests:
            continue
        n, n_before, _ = tot.get((stratum, "test"), (0, 0, 0))
        met = "met" if n >= MIN_REAL_STOPS else "NOT met"
        notes = [f"{n - n_before} with the onset in the clip, for onset timing"]
        if len(tests) == 1:
            notes.append("one test shot only")
        if reg.parameters_from(stratum) != stratum:
            notes.append(f"parameters from {reg.parameters_from(stratum)}: reported apart")
        extra = f" ({'; '.join(notes)})" if notes else ""
        names = ", ".join(s.name for s in tests)
        print(f"  {stratum}: {n} in {len(tests)} test shot(s) ({names}) -> {met}{extra}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shot", default=None)
    ap.add_argument("--annotator", default="")
    ap.add_argument("--add", nargs=2, type=float, metavar=("START_S", "END_S"), default=None)
    ap.add_argument("--context", choices=CONTEXTS, default="unknown")
    ap.add_argument("--pit", action="store_true", help="--add: in the pit lane or on the grid")
    ap.add_argument("--note", default="")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        return summary()
    if not args.shot or not args.annotator.strip():
        ap.error("give --shot and --annotator (or --summary)")
    if args.add:
        path = resolve(OUT) / args.shot / "stops.csv"
        sid = add_stop(path, *args.add, args.context, args.pit, args.annotator.strip(), args.note)
        print(f"{sid} added to {path}")
        return 0
    return gui(Shot(args.shot), args.annotator.strip())


if __name__ == "__main__":
    sys.exit(main())
