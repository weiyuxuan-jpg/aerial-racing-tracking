"""One command per result table (task F-2): what makes it, where it lands, whether it is current.

    python scripts/make_tables.py --list                 # every table and its status
    python scripts/make_tables.py --run rq1_real rq2_real   # remake these (and what they need)
    python scripts/make_tables.py --all [--test-shots]   # remake everything, in order
    python scripts/make_tables.py --index                # write docs/results_index.md

``TABLES`` below is the results index: each entry names the commands (run in order from the
project root with this Python), the output files, the tables it needs first, and the human
input it waits for. Status, from the run_info.json next to the first output (task F-1):
``missing``; ``current`` (made by the code as it is now: the digest of src/, scripts/ and
configs/ matches); ``code changed since`` (made by older code: remake it); ``no run_info``
(made before F-1). Entries marked ``test`` evaluate test shots: they run only with
``--test-shots`` (frozen parameters; every such run is logged in data/test_runs.csv).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass, field

from aerialrace.config import PROJECT_ROOT, load_config, resolve
from aerialrace.runinfo import code_state
from aerialrace.shots import load_shots

PY = sys.executable


@dataclass
class Table:
    name: str
    what: str
    commands: list[list[str]]
    outputs: list[str]
    needs: list[str] = field(default_factory=list)  # other tables
    waits_for: str = ""  # human input
    test: bool = False


def _s(*args: str) -> list[str]:
    return [PY, f"scripts/{args[0]}.py", *args[1:]]


def _entries() -> tuple[list[str], list[str]]:
    """(dev, test) real_shots entries of configs/default.yaml: an entry whose video is a test
    shot's (configs/splits.yaml) is a test entry; every other one (development shots and
    supplementary clips) is a dev entry."""
    cfg, reg = load_config(), load_shots()
    test = [
        n
        for n, e in cfg["real_shots"].items()
        if (s := reg.find(e["video"])) is not None and s.role == "test"
    ]
    return [n for n in cfg["real_shots"] if n not in test], test


DEV, TEST = _entries()


TABLES = [
    Table(
        "synthetic_data",
        "synthetic shots with exact ground truth (incl. 5 test realisations)",
        [
            _s("make_synthetic"),
            _s("make_synthetic", "--scenario", "follow_car", "--seeds", "1", "2", "3", "4"),
        ],
        [
            "data/synthetic/follow_car/ground_truth.npz",
            "data/synthetic/follow_car_s4/ground_truth.npz",
        ],
    ),
    Table(
        "rq1_synthetic",
        "RQ1: C1-C3 drift against exact homographies",
        [_s("synthetic_drift")],
        ["outputs/synthetic/summary.json"],
        ["synthetic_data"],
    ),
    Table(
        "rq2_synthetic",
        "RQ2: Stage C position / speed error, 5 test realisations (C-5)",
        [_s("stage_c_tracking")],
        ["outputs/stage_c/test_summary.csv"],
        ["synthetic_data"],
    ),
    Table(
        "stage_d_synthetic",
        "Stage D on the Stage C shots, candidate packages (D-2)",
        [_s("stage_d_stops")],
        ["outputs/stage_d/metrics.csv"],
        ["rq2_synthetic"],
    ),
    Table(
        "rq3_synthetic",
        "RQ3: stop candidates on harder synthetic stops (D-4)",
        [_s("rq3_synthetic")],
        ["outputs/rq3/metrics.csv"],
        ["synthetic_data"],
    ),
    Table(
        "rq4_synthetic",
        "RQ4: difficulty sweep, break points, signal AUC",
        [_s("rq4_sweep")],
        ["outputs/rq4/signal_auc.csv", "outputs/rq4/breakpoints.csv"],
        ["synthetic_data"],
    ),
    Table(
        "ground_point_synthetic",
        "B-2: ground-point proxies on synthetic data",
        [
            _s("stage_c_tracking", "--config", f"configs/experiments/b2_{p}.yaml")
            for p in ("box_center", "bottom_center", "lower_centre")
        ]
        + [_s("compare_ground_points")],
        [
            "outputs/ground_point/synthetic/offsets_by_heading.csv",
            "outputs/ground_point/synthetic/stage_c.csv",
        ],
        ["synthetic_data"],
    ),
    Table(
        "registration_real_dev",
        "RQ1 registration (SIFT proxy) on the development shots",
        [_s("compare_registration", "--split", "dev", "--no-video")],
        ["outputs/rq1/shot01/homographies.npz"],
    ),
    Table(
        "registration_real_test",
        "RQ1 registration (SIFT proxy) on the test shots",
        [_s("compare_registration", "--split", "test", "--no-video", "--test-shot")],
        ["outputs/rq1/hua2/homographies.npz"],
        test=True,
    ),
    Table(
        "real_runs",
        "the whole pipeline on every dev real_shots entry (Stage C, D, packages)",
        [_s("run_real_shot", "--shot", s, "--no-video") for s in DEV],
        ["outputs/real/shot01/summary.json"],
    ),
    Table(
        "real_runs_test",
        "the whole pipeline on the test shots' target cars (frozen parameters)",
        [_s("run_real_shot", "--shot", s, "--no-video", "--test-shot") for s in TEST],
        [f"outputs/real/{s}/summary.json" for s in TEST[:1]],
        test=True,
    ),
    Table(
        "rq1_real",
        "A-3: RQ1 against annotated landmarks",
        [_s("rq1_real", "--split", "dev")],
        ["outputs/rq1_real/shots.csv"],
        ["registration_real_dev"],
        "reviewed landmarks (task 0-6)",
    ),
    Table(
        "rq1_real_test",
        "A-3 over every core shot, test shots included (dev and test rows apart)",
        [_s("rq1_real", "--split", "all", "--test-shot")],
        ["outputs/rq1_real/shots.csv"],
        ["registration_real_test"],
        "reviewed landmarks (task 0-6)",
        test=True,
    ),
    Table(
        "registration_bounds_real",
        "A-4 / A-5: registration residual / scale / rotation bounds vs landmarks, dev shots",
        [_s("calibrate_real_registration")],
        ["outputs/registration_calibration/summary.json"],
        [],
        "reviewed landmarks (task 0-6)",
    ),
    Table(
        "rq2_real",
        "C-4 / B-2: RQ2 against tyre points, proxies on real keyframes",
        [_s("rq2_real", "--entries", *DEV)],
        ["outputs/rq2_real/shots.csv"],
        ["real_runs"],
        "reviewed tyre points (task 0-6)",
    ),
    Table(
        "rq3_real",
        "D-5: real stop candidates vs the reviewed stops (cases, or P / R / F1)",
        [_s("rq3_real", "--entries", *DEV)],
        ["outputs/rq3_real/per_shot.csv"],
        ["real_runs"],
    ),
    Table(
        "rq4_real",
        "E-3: do the quality signals predict failures on real keyframes?",
        [_s("rq4_real", "--entries", *DEV)],
        ["outputs/rq4_real/auc.csv"],
        ["real_runs", "rq4_synthetic"],
        "reviewed landmarks and tyre points (task 0-6)",
    ),
    Table(
        "failures",
        "E-2: failure taxonomy and contact sheet",
        [_s("failure_analysis", "--entries", *DEV)],
        ["outputs/failures/failures.csv"],
        ["real_runs", "rq3_real"],
        "reviewed landmarks and tyre points (task 0-6)",
    ),
    Table(
        "real_test_evaluations",
        "rq2_real, rq3_real, rq4_real, failures over every entry, test shots included",
        [
            _s("rq2_real", "--test-shot"),
            _s("rq3_real", "--test-shot"),
            _s("rq4_real", "--test-shot"),
            _s("failure_analysis", "--test-shot"),
        ],
        ["outputs/rq3_real/per_shot.csv"],
        ["real_runs", "real_runs_test", "rq2_real", "rq3_real", "rq4_real", "failures"],
        "reviewed landmarks and tyre points (task 0-6)",
        test=True,
    ),
    Table(
        "kart_monitor_sensitivity",
        "C-6: karting under other monitor thresholds (sensitivity only, nothing tuned)",
        [_s("kart_monitor_sensitivity", "--shot", "karting", "--test-shot")],
        ["outputs/c6_kart_monitor/sensitivity/sensitivity.csv"],
        ["real_runs_test"],
        test=True,
    ),
    Table(
        "condition_tags",
        "E-1: suggested condition tags per shot (test shots too once they are registered)",
        [_s("draft_condition_tags", "--split", "all")],
        ["outputs/condition_tags/measures.csv"],
        ["registration_real_dev"],
        "a person confirms the tags in configs/splits.yaml",
    ),
]
BY_NAME = {t.name: t for t in TABLES}


def status(t: Table, digest: str) -> tuple[str, str]:
    out = resolve(t.outputs[0])
    if not all(resolve(o).exists() for o in t.outputs):
        return "missing", ""
    info = out.parent / "run_info.json"
    if not info.exists():
        return "no run_info", ""
    doc = json.loads(info.read_text())
    run = (
        doc["runs"].get((doc.get("files") or {}).get(out.name, {}).get("run"))
        or doc["runs"][doc["latest_run"]]
    )
    when = run.get("finished", "")[:16]
    if run.get("status") != "ok":
        return f"last run: {run.get('status')}", when
    same = run.get("code", {}).get("digest") == digest
    return ("current" if same else "code changed since"), when


def order(names: list[str]) -> list[Table]:
    seen, out = set(), []

    def visit(n):
        if n in seen:
            return
        seen.add(n)
        for d in BY_NAME[n].needs:
            visit(d)
        out.append(BY_NAME[n])

    for n in names:
        visit(n)
    return out


def write_index(path) -> None:
    lines = [
        "# Results index (task F-2)",
        "",
        "Generated by `python scripts/make_tables.py --index`; `--list` shows each table's "
        "status, `--run <name>` remakes it.",
        "",
        "| table | what | commands | outputs | needs | waits for |",
        "|---|---|---|---|---|---|",
    ]
    for t in TABLES:
        cmds = "<br>".join("`" + " ".join(["python", *c[1:]]) + "`" for c in t.commands)
        outs = "<br>".join(f"`{o}`" for o in t.outputs)
        lines.append(
            f"| {t.name}{' (test)' if t.test else ''} | {t.what} | {cmds} | {outs} | "
            f"{', '.join(t.needs) or '-'} | {t.waits_for or '-'} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--run", nargs="+", choices=list(BY_NAME))
    g.add_argument("--all", action="store_true")
    g.add_argument("--index", action="store_true")
    ap.add_argument("--test-shots", action="store_true", help="also the test-shot evaluations")
    ap.add_argument("--dry-run", action="store_true", help="--run / --all: print the commands")
    args = ap.parse_args()
    if args.index:
        path = PROJECT_ROOT / "docs" / "results_index.md"
        write_index(path)
        print(f"wrote {path}")
        return 0
    digest = code_state()["digest"]
    if args.list:
        for t in TABLES:
            st, when = status(t, digest)
            extra = f"  [waits for: {t.waits_for}]" if t.waits_for and st == "missing" else ""
            print(f"{t.name:24s} {st:20s} {when:16s}{' test' if t.test else ''}{extra}")
        return 0
    todo = order(args.run or [t.name for t in TABLES])
    for t in todo:
        if t.test and not args.test_shots:
            print(f"skip {t.name}: a test-shot evaluation (use --test-shots)")
            continue
        for cmd in t.commands:
            print("$ " + " ".join(cmd[1:]))
            if args.dry_run:
                continue
            r = subprocess.run(cmd, cwd=PROJECT_ROOT)
            if r.returncode != 0:
                print(f"{t.name}: failed (exit {r.returncode}); stopping")
                return r.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
