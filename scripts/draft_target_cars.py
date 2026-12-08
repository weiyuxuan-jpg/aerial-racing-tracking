"""Suggest a target car for each new shot (task C-1), for a person to choose.

    python scripts/draft_target_cars.py [--shots hua2 hua3 ...] [--top 6]
    python scripts/draft_target_cars.py --shot hua3 --choose 2 [--write]   # after looking

The proposal tracks one target car per shot, chosen by a person. This draws up the choice: on
the first sample of the shot's first segment, every car box (the shot's reviewed car-box table,
else the multi-view detector every 0.5 s, as scripts/stop_candidates.py) is followed through the
later samples, the camera's motion between samples taken out (ORB homography), by the nearest
box near where it should be that still looks like it (patch NCC). Every car of the first sample
is listed (candidates.csv); the preview shows the top ``--top`` and every car matching a
reviewed stop outside the pit lane. The linking over samples 0.5-1 s apart is rough (a fast car
moves far and turns between samples), so the ranking is a hint for a person looking at the
preview, not a selection. Candidates are ranked by how long they are seen *driving* (camera
motion taken out, at least half a car size per sample interval: a car parked or queued in the
pit lane is easy to follow but no target), then by how long they stay in view and how central
they start; each is flagged when it starts in the pit lane (reviewed region masks) or matches a
reviewed stop of task 0-3 (useful for RQ3's real cases; a pit / grid stop is marked so).

The ranking never uses the pipeline's own tracker: on a test shot, picking the car the pipeline
follows best would flatter the test results. Everything is a draft:

- outputs/target_candidates/<shot>/{candidates.csv, preview.jpg} (numbered boxes on the frame);
- configs/generated/targets_draft.yaml: a real_shots entry per shot for its top candidate
  (``extends: ../default.yaml``), so ``run_real_shot.py --config configs/generated/
  targets_draft.yaml --shot <shot>`` can try it;
- ``--choose N --write`` puts candidate N of a shot into configs/default.yaml's real_shots
  (only when you say so); then run scripts/pick_box.py to refine the box if needed.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np

from aerialrace import runinfo
from aerialrace import stop_candidates as SC
from aerialrace.config import PROJECT_ROOT, load_config, resolve
from aerialrace.shots import load_shots, shot_segments
from aerialrace.video import probe

DRAFT = "configs/generated/targets_draft.yaml"
NEW_SHOTS = ("hua2", "hua3", "track_parking", "bend_race", "karting")


def _stop_candidates_module():
    spec = importlib.util.spec_from_file_location(
        "stop_candidates_script", PROJECT_ROOT / "scripts" / "stop_candidates.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def follow(samples, imgs, homs, start: int, i: int, ncc_fn, patch_fn, min_ncc: float = 0.4):
    """Sample indices and boxes of box i of sample ``start`` as long as it can be followed."""
    track = [(start, samples[start].boxes[i], None)]  # (sample, box, car sizes moved)
    vel = None  # displacement per sample in image px (camera motion taken out), once known
    k = start
    while k + 1 < len(samples) and homs[k] is not None:
        b = track[-1][1]
        size = float(np.sqrt(b[2] * b[3]))
        pred = SC.carry(homs[k], SC.centre(b)) + (vel if vel is not None else 0.0)
        gate = (2.5 if vel is not None else 8.0) * size
        here = patch_fn(imgs[k], SC.centre(b), 0.6 * max(b[2], b[3]))
        best = None
        for j, bj in enumerate(samples[k + 1].boxes):
            d = float(np.linalg.norm(SC.centre(bj) - pred))
            if d > gate or max(SC.car_size(bj), size) / min(SC.car_size(bj), size) > 1.8:
                continue
            sim = ncc_fn(here, patch_fn(imgs[k + 1], SC.centre(bj), 0.6 * max(bj[2], bj[3])))
            if sim < min_ncc:
                continue
            score = d / gate - sim
            if best is None or score < best[0]:
                best = (score, j)
        if best is None:
            break
        nb = samples[k + 1].boxes[best[1]]
        vel = SC.centre(nb) - SC.carry(homs[k], SC.centre(b))
        track.append((k + 1, nb, float(np.linalg.norm(vel)) / size))
        k += 1
    return track


def reviewed_stops(shot: str) -> list[dict]:
    path = resolve("data/annotations") / shot / "stop_candidates.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("decision") == "stop" and r.get("x")]
    return rows


def has_stop(track, samples, stops) -> str:
    """Stop ids of task 0-3 whose box matches the track on a sample inside the stop's span."""
    hits = []
    for s in stops:
        a, b = float(s["start_s"]), float(s["end_s"])
        sc = np.array([float(s["x"]) + float(s["w"]) / 2, float(s["y"]) + float(s["h"]) / 2])
        for k, box, _ in track:
            if a <= samples[k].t <= b and np.linalg.norm(SC.centre(box) - sc) < SC.car_size(box):
                hits.append(
                    f"s_{s['cand_id']}" + ("" if s.get("in_pit_or_grid") != "1" else " (pit/grid)")
                )
                break
    return ";".join(hits)


def draft_shot(shot, tool, top: int, out_root: Path) -> list[dict]:
    key = tool.KEYS.get(shot.name, shot.name)
    if (resolve(tool.BOXES) / key / "annotations").is_dir():
        samples, images, source, _ = tool.table_samples(key)
    else:
        samples, images, source, _ = tool.detector_samples(shot, 0.5, tool.DETECTOR, 0.4)
    info = probe(resolve(shot.video))
    first, last = shot_segments(shot, info.frame_count)[0]
    idx = [k for k, s in enumerate(samples) if first <= s.frame <= last]
    samples = [samples[k] for k in idx]
    if not samples or not samples[0].boxes:
        print(f"{shot.name}: no car boxes on the first sample")
        return []
    imgs = [cv2.imread(str(images[s.frame])) for s in samples]
    homs = [SC_feature(a, b) for a, b in zip(imgs[:-1], imgs[1:], strict=True)]
    regions = tool.Regions(key)
    stops = reviewed_stops(shot.name)
    w, h = samples[0].size
    rows = []
    for i, box in enumerate(samples[0].boxes):
        tr = follow(samples, imgs, homs, 0, i, tool.ncc, tool.box_patch)
        driving = sum(samples[k].t - samples[k - 1].t for k, _, m in tr[1:] if m >= 0.5)
        c = SC.centre(box)
        foot = (box[0] + box[2] / 2, box[1] + box[3])
        rows.append(
            {
                "shot": shot.name,
                "frame": samples[0].frame,
                "t_s": samples[0].t,
                "x": round(box[0], 1),
                "y": round(box[1], 1),
                "w": round(box[2], 1),
                "h": round(box[3], 1),
                "driving_s": round(driving, 2),
                "followed_s": round(samples[tr[-1][0]].t - samples[0].t, 2),
                "followed_samples": len(tr),
                "last_frame": samples[tr[-1][0]].frame,
                "centre_offset": round(float(np.hypot(c[0] / w - 0.5, c[1] / h - 0.5)), 3),
                "region": regions.at(samples[0].frame, imgs[0], foot),
                "reviewed_stops": has_stop(tr, samples, stops),
                "box_source": source,
            }
        )
    rows.sort(key=lambda r: (-r["driving_s"], -r["followed_s"], r["centre_offset"]))
    for n, r in enumerate(rows, 1):  # every car of the first sample is listed, numbered
        r["candidate"] = n
    shown = [r for r in rows if r["candidate"] <= top or on_track_stop(r)]
    out = out_root / shot.name
    out.mkdir(parents=True, exist_ok=True)
    with (out / "candidates.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    preview(imgs[0], shown, out / "preview.jpg")
    return shown


def on_track_stop(r: dict) -> bool:
    """Matches a reviewed stop outside the pit lane and grid (a real RQ3 case)."""
    return any(s and "(pit/grid)" not in s for s in str(r["reviewed_stops"]).split(";"))


def SC_feature(a, b):
    from aerialrace import landmark_draft as LD

    return LD.feature_homography(a, b)


def preview(img, rows, path: Path) -> None:
    out = img.copy()
    for r in rows:
        x, y, w, h = (int(round(r[k])) for k in ("x", "y", "w", "h"))
        pit = str(r["region"]).startswith("pit")
        col = (0, 0, 255) if pit else (0, 220, 255)
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 3)
        label = f"{r['candidate']}: {r['driving_s']}/{r['followed_s']} s"
        label += " stop" if r["reviewed_stops"] else ""
        cv2.putText(
            out,
            label,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.7, out.shape[1] / 2400),
            col,
            2,
            cv2.LINE_AA,
        )
    s = min(1.0, 1920 / out.shape[1])
    cv2.imwrite(str(path), cv2.resize(out, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))


def entry_yaml(shot, r: dict, comment: str) -> str:
    box = [int(round(r[k])) for k in ("x", "y", "w", "h")]
    kart = shot.stratum == "kart"
    return (
        f"  {shot.name}:                # {comment}\n"
        f"    video: {shot.video}\n"
        f"    init_frame: {int(r['frame'])}\n"
        f"    init_box: [{', '.join(map(str, box))}]   # candidate {r['candidate']} of "
        f"draft_target_cars.py (seen driving {r['driving_s']} s)\n"
        "    reinit_boxes: {}\n"
        "    end_frame: null\n"
        f"    car_length_px: {max(box[2], box[3])}     # the box's longer side at init_frame\n"
        "    approx_px_per_m: null\n"
        + (
            "    car_size_m: 1.6           # kart ~1.8 x 1.4 m (task C-1); km/h only\n"
            if kart
            else ""
        )
    )


def write_chosen(shot, r: dict, by: str = "Yuxuan Wei") -> None:
    """Add real_shots.<shot> to configs/default.yaml (before the next top-level key)."""
    path = PROJECT_ROOT / "configs" / "default.yaml"
    text = path.read_text(encoding="utf-8")
    if f"\n  {shot.name}:" in text.split("\nreal_shots:", 1)[1].split("\n\n", 1)[0] or (
        shot.name in (load_config().get("real_shots") or {})
    ):
        raise SystemExit(f"real_shots.{shot.name} exists already: use scripts/pick_box.py")
    lines = text.splitlines(keepends=True)
    start = next(i for i, ln in enumerate(lines) if ln.startswith("real_shots:"))
    end = next(
        (
            i
            for i in range(start + 1, len(lines))
            if lines[i].strip() and not lines[i].startswith((" ", "#"))
        ),
        len(lines),
    )
    while end > start + 1 and not lines[end - 1].strip():
        end -= 1
    block = entry_yaml(shot, r, f"target chosen by {by} from draft_target_cars.py")
    lines.insert(end, block)
    path.write_text("".join(lines), encoding="utf-8")


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--shots", nargs="+", default=list(NEW_SHOTS))
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--shot", default=None, help="with --choose")
    ap.add_argument("--choose", type=int, default=None, help="candidate number to use")
    ap.add_argument("--write", action="store_true", help="--choose: write configs/default.yaml")
    ap.add_argument(
        "--by",
        default="Yuxuan Wei",
        help="--write: who chose, for the config comment (e.g. 'Claude (draft, to be reviewed)')",
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_root = resolve(cfg["paths"]["outputs"]) / "target_candidates"
    reg = load_shots()
    if args.choose is not None:
        shot = reg.shots[args.shot]
        with (out_root / shot.name / "candidates.csv").open(newline="", encoding="utf-8") as fh:
            rows = {int(r["candidate"]): r for r in csv.DictReader(fh)}
        r = {
            k: (float(v) if k in ("x", "y", "w", "h", "followed_s", "driving_s") else v)
            for k, v in rows[args.choose].items()
        }
        print(entry_yaml(shot, r, "chosen target"))
        if args.write:
            write_chosen(shot, r, args.by)
            print(f"written into configs/default.yaml real_shots.{shot.name}")
        return 0
    runinfo.configure(
        cfg, roots=[out_root, resolve("configs/generated")], config_path=args.config, args=args
    )
    tool = _stop_candidates_module()
    blocks = []
    for name in args.shots:
        shot = reg.shots[name]
        rows = draft_shot(shot, tool, args.top, out_root)
        if not rows:
            continue
        for r in rows:
            print(
                f"{name} #{r['candidate']}: driving {r['driving_s']} of {r['followed_s']} s, box "
                f"({r['x']}, {r['y']}, {r['w']}, {r['h']}) at frame {r['frame']}, "
                f"{r['region']}{', stops ' + r['reviewed_stops'] if r['reviewed_stops'] else ''}"
            )
        blocks.append(entry_yaml(shot, rows[0], "DRAFT: top candidate, not chosen yet"))
    if blocks:
        path = resolve(DRAFT)
        path.write_text(
            "# DRAFT target cars (scripts/draft_target_cars.py): the top candidate of each shot,\n"
            "# for trying run_real_shot.py before choosing. Not a decision: choose with\n"
            "# draft_target_cars.py --shot <shot> --choose N --write (into configs/default.yaml).\n"
            "extends: ../default.yaml\nreal_shots:\n" + "".join(blocks),
            encoding="utf-8",
        )
        print(f"wrote {DRAFT}; previews in {out_root}/<shot>/preview.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
