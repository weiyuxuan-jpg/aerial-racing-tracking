"""Do the karting results depend on the tracker-monitor thresholds? A sensitivity check (task C-6).

The monitor's speed, deceleration and jump bounds are in car sizes and were set on full-size
cars (``real.monitor``): 9 car sizes/s^2 is about 2.7 g for a 3 m car but only about 1.5 g for a
1.6 m kart. The karting shot is a test shot, so nothing is tuned on it. It runs with the
full-size thresholds (the reported setting, ``full_size``) and again with each bound halved or
doubled, one at a time, and once with the speed and deceleration bounds rescaled to the same m/s
and g on a kart (``kart_physical``). The report says whether anything changes; it never picks
the variant that scores best.

Each variant is a full ``run_real_shot.py --test-shot`` run (and, for the tracker-vs-box and
position errors, ``rq2_real.py --test-shot``) with its own config that extends the base one and
writes under ``<out>/runs/<variant>/``. Every run is logged in data/test_runs.csv like any other
test-shot run.

Outputs (outputs/c6_kart_monitor/; with --include-unreviewed: outputs/c6_kart_monitor_draft/):
  runs/<variant>/config.yaml   the variant's config; runs/<variant>/real/<shot>/ its run
  sensitivity/sensitivity.csv  one row per variant: thresholds, tracking, losses, monitor flags,
                               stop candidates, frames that differ from full_size, RQ2 numbers
  sensitivity/summary.json, report.md

Usage:  python scripts/kart_monitor_sensitivity.py --test-shot [--shot karting]
            [--variants full_size decel_x2 ...] [--include-unreviewed] [--reuse] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from aerialrace import runinfo
from aerialrace.config import DEFAULT_CONFIG, load_config, resolve
from aerialrace.pipeline.real import shot_tracker_settings
from aerialrace.shots import ShotRegistryError, load_shots, use_shot

FULL_SIZE_CAR_M = 3.0  # real.monitor.max_decel: "9 car sizes/s^2 (~2.7 g for a 3 m box)"
SPEED_KEYS = ("monitor.moving_speed", "reacquire.min_speed")  # reacquire.min_speed = moving_speed

# name -> (what changes, {block.key: factor on the configured value}); "kart" = the physical
# rescaling FULL_SIZE_CAR_M / car_size_m, filled in per shot
VARIANTS: dict[str, tuple[str, dict[str, float | str]]] = {
    "full_size": ("the configured full-size thresholds (the reported setting)", {}),
    "decel_x0.5": ("monitor.max_decel halved", {"monitor.max_decel": 0.5}),
    "decel_x2": ("monitor.max_decel doubled", {"monitor.max_decel": 2.0}),
    "moving_x0.5": (
        "monitor.moving_speed and reacquire.min_speed halved",
        dict.fromkeys(SPEED_KEYS, 0.5),
    ),
    "moving_x2": (
        "monitor.moving_speed and reacquire.min_speed doubled",
        dict.fromkeys(SPEED_KEYS, 2.0),
    ),
    "jump_x0.5": ("monitor.max_jump halved", {"monitor.max_jump": 0.5}),
    "jump_x2": ("monitor.max_jump doubled", {"monitor.max_jump": 2.0}),
    "kart_physical": (
        "speed and deceleration bounds at the same m/s and g on a kart as on a 3 m car",
        {"monitor.max_decel": "kart", **dict.fromkeys(SPEED_KEYS, "kart")},
    ),
}
WATCHED = ("monitor.max_decel", "monitor.moving_speed", "monitor.max_jump", "reacquire.min_speed")


def variant_overrides(mon: dict, reacq: dict, factors: dict, kart: float) -> dict:
    """``{"monitor": {...}, "reacquire": {...}}`` with each named bound scaled; a bound that is
    null (check off) stays off."""
    out: dict[str, dict] = {"monitor": {}, "reacquire": {}}
    for key, f in factors.items():
        block, name = key.split(".")
        base = (mon if block == "monitor" else reacq)[name]
        if base is not None:
            out[block][name] = round(float(base) * (kart if f == "kart" else float(f)), 4)
    return {k: v for k, v in out.items() if v}


def thresholds(mon: dict, reacq: dict, ov: dict) -> dict:
    """The watched bounds a variant runs with."""
    cur = {"monitor": mon | ov.get("monitor", {}), "reacquire": reacq | ov.get("reacquire", {})}
    return {k: cur[k.split(".")[0]][k.split(".")[1]] for k in WATCHED}


def write_config(path: Path, base: Path, root: Path, shot: str, entry: dict, ov: dict) -> None:
    """A config that extends ``base``, writes under ``root`` and overrides the shot's monitor."""
    sub = {k: (entry.get(k) or {}) | v for k, v in ov.items()}
    cfg = {"extends": str(base.resolve()), "paths": {"outputs": str(root)}}
    if sub:
        cfg["real_shots"] = {shot: sub}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# written by scripts/kart_monitor_sensitivity.py (task C-6): one sensitivity variant\n"
        + yaml.safe_dump(cfg, sort_keys=False)
    )


def run(cmd: list[str], log: Path) -> None:
    with log.open("a", encoding="utf-8") as fh:
        fh.write("$ " + " ".join(cmd) + "\n")
        fh.flush()
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=resolve("."))
    if r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {' '.join(cmd)}; see {log}")


def tracker_differences(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Frames whose measured / not-measured state differs, and the largest box shift (px) on the
    frames both measure."""
    n = min(len(a), len(b))
    a, b = a.iloc[:n], b.iloc[:n]
    ma, mb = a["measured"].astype(bool).to_numpy(), b["measured"].astype(bool).to_numpy()
    both = ma & mb
    cols = ["csrt_x", "csrt_y", "csrt_w", "csrt_h"]
    shift = np.abs(a.loc[both, cols].to_numpy() - b.loc[both, cols].to_numpy())
    return {
        "frames_measured_differently": int((ma != mb).sum()),
        "max_box_shift_px": round(float(shift.max()), 3) if shift.size else 0.0,
    }


def variant_row(name: str, what: str, th: dict, run_root: Path, shot: str, rq2_dir: str) -> dict:
    s = json.loads((run_root / "real" / shot / "summary.json").read_text())
    tr = s["tracker"]
    flags = {k: v for k, v in tr["flag_frames_while_tracking"].items() if v}
    row = {
        "variant": name,
        "change": what,
        **{k.replace(".", "_"): v for k, v in th.items()},
        "measured_frames": tr["measured_frames"],
        "last_measured_s": tr["last_measured_s"],
        "losses": "; ".join(f"{x['t_s']} s {x['reason']}" for x in tr["lost"]) or "none",
        "reacquired": len(tr.get("reacquired", [])),
        "flag_frames": "; ".join(f"{k} {v}" for k, v in flags.items()) or "none",
        **{
            f"candidates_{c}": len(s["stops"][c]["smoothed"])
            for c in ("C0", "C1", "C2", "C3")
            if c in s["stops"]
        },
    }
    p = run_root / rq2_dir / shot / "summary.json"
    if p.exists():
        q = json.loads(p.read_text())
        tb = q.get("tracker_vs_boxes") or {}
        row["iou_ge_0.3_share"] = tb.get("share_iou_ge_threshold")
        row["centre_error_median_car_sizes"] = tb.get("centre_error_median_car_sizes")
        m = [
            x
            for x in q.get("metrics", [])
            if x["source"] == "M-auto" and x["condition"] == "C2" and x["trajectory"] == "smoothed"
        ]
        row["C2_smoothed_pos_median_px"] = m[0]["pos_median_px"] if m else None
    return row


def markdown_table(df: pd.DataFrame) -> str:
    cells = [[str(v) for v in df.columns]] + [
        [str(v) for v in r] for r in df.itertuples(index=False)
    ]
    lines = ["| " + " | ".join(c) + " |" for c in cells]
    return "\n".join([lines[0], "|" + "---|" * len(df.columns), *lines[1:]])


def report(rows: list[dict], shot: str, kart: float, draft: bool, path: Path) -> dict:
    df = pd.DataFrame(rows)
    base = df[df["variant"] == "full_size"].iloc[0] if "full_size" in set(df["variant"]) else None
    keys = ["measured_frames", "losses", "reacquired", "flag_frames"]
    keys += [c for c in df.columns if c.startswith("candidates_")]
    changed = []
    if base is not None:
        for _, r in df.iterrows():
            diff = [k for k in keys if r[k] != base[k]]
            if r.get("frames_measured_differently", 0) or r.get("max_box_shift_px", 0):
                diff.append("tracker boxes")
            if diff:
                changed.append({"variant": r["variant"], "differs_in": diff})
    verdict = (
        "no variant changes the tracking, the monitor flags or the stop candidates"
        if base is not None and not changed
        else "some variants change the results: see changed"
    )
    lines = [
        f"# Task C-6: {shot} under other monitor thresholds (sensitivity check)",
        "",
        ("**DRAFT:** the RQ2 columns use unreviewed annotations.\n" if draft else "")
        + f"The reported setting is `full_size` (the configured thresholds). Nothing here is "
        f"tuned on {shot} (a test shot). Kart rescaling factor: {kart:.3f} "
        f"(= {FULL_SIZE_CAR_M} m / car_size_m).",
        "",
        f"**Verdict:** {verdict}.",
        "",
        markdown_table(df.drop(columns=["change"])),
        "",
    ]
    for c in changed:
        lines.append(f"- {c['variant']} differs from full_size in: {', '.join(c['differs_in'])}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"verdict": verdict, "changed": changed}


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--shot", default="karting", help="entry of real_shots")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--test-shot", action="store_true", help="the shot is a test shot (logged)")
    ap.add_argument("--include-unreviewed", action="store_true", help="RQ2 columns on drafts")
    ap.add_argument("--reuse", action="store_true", help="pass --reuse to run_real_shot.py")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base_cfg = Path(args.config) if args.config else DEFAULT_CONFIG
    cfg = load_config(base_cfg)
    draft = args.include_unreviewed
    out = (
        Path(args.out)
        if args.out
        else resolve(cfg["paths"]["outputs"])
        / ("c6_kart_monitor_draft" if draft else "c6_kart_monitor")
    )
    out = out.absolute()
    # the runs write their own run_info.json under runs/; this script owns sensitivity/
    runinfo.configure(cfg, roots=[out / "sensitivity"], config_path=args.config, args=args)
    entry = cfg["real_shots"][args.shot]
    try:  # a test shot only with --test-shot; the child runs log themselves
        use_shot(load_shots(), entry["video"], "evaluate", "kart_monitor_sensitivity", cfg,
                 allow_test=args.test_shot)  # fmt: skip
    except ShotRegistryError as e:
        raise SystemExit(str(e)) from None
    mon, reacq = shot_tracker_settings(cfg["real"], entry, args.shot)
    car_m = entry.get("car_size_m", cfg["real"]["local"]["car_size_m"])
    kart = FULL_SIZE_CAR_M / float(car_m)
    flag = ["--test-shot"] if args.test_shot else []
    log = out / "sensitivity" / "runs.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("")

    rows, tracks = [], {}
    for name in args.variants:
        what, factors = VARIANTS[name]
        ov = variant_overrides(mon, reacq, factors, kart)
        root = out / "runs" / name
        cfg_path = root / "config.yaml"
        write_config(cfg_path, base_cfg, root, args.shot, entry, ov)
        print(f"{name}: {what}")
        run([sys.executable, "scripts/run_real_shot.py", "--config", str(cfg_path), "--shot",
             args.shot, "--no-video", "--no-clips", *flag, *(["--reuse"] if args.reuse else [])],
            log)  # fmt: skip
        run([sys.executable, "scripts/rq2_real.py", "--config", str(cfg_path), "--entries",
             args.shot, *flag, *(["--include-unreviewed"] if draft else [])], log)  # fmt: skip
        runinfo.note_input(root / "real" / args.shot / "summary.json")
        rq2_dir = "rq2_real_draft" if draft else "rq2_real"
        rows.append(variant_row(name, what, thresholds(mon, reacq, ov), root, args.shot, rq2_dir))
        tracks[name] = pd.read_csv(root / "real" / args.shot / "tracker.csv")
    for r in rows:
        if "full_size" in tracks:
            r |= tracker_differences(tracks["full_size"], tracks[r["variant"]])

    res = out / "sensitivity"
    pd.DataFrame(rows).to_csv(res / "sensitivity.csv", index=False)
    verdict = report(rows, args.shot, kart, draft, res / "report.md")
    summary = {
        "task": "C-6 (2)",
        "shot": args.shot,
        "draft": draft,
        "reported_setting": "full_size",
        "kart_factor": round(kart, 4),
        "variants": {n: VARIANTS[n][0] for n in args.variants},
        **verdict,
        "rows": rows,
    }
    (res / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str)
    )
    print(pd.DataFrame(rows).drop(columns=["change"]).to_string(index=False))
    print(f"\n{verdict['verdict']}\nOutputs in {res}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
