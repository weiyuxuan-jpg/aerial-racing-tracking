"""Leave-one-video-out (LOVO) training and testing of the scene-region segmenter.

    .venv/bin/python scripts/lovo_region_seg.py plan    --run-dir RUN
    .venv/bin/python scripts/lovo_region_seg.py train   --run-dir RUN --variant V [--folds F,F]
    .venv/bin/python scripts/lovo_region_seg.py eval    --run-dir RUN --variant V [--folds F,F]
    .venv/bin/python scripts/lovo_region_seg.py summary --run-dir RUN

Folds: each of the six reviewed videos held out alone, plus shot01 + hua3 held out together
(probably the same venue, IMS). Per fold and variant:
  1. inner: scripts/train_region_seg.py on the fold's training videos minus one
     inner-validation video, which alone picks the iteration (checkpoint; validated every
     --eval-every iterations, stopped after --patience validations without a new best, on the
     first model's 2000-iteration schedule). The held-out video is
     never loaded (it is listed under "test" in the fold's split file, which training ignores).
  2. refit: the same recipe, schedule and seed on all the fold's training videos, stopped at the
     iteration chosen in step 1 (--stop-at). This is the model that is tested. The inner
     model's weights are deleted afterwards (its train_log.csv and model.json stay).
  3. test: scripts/segment_regions.py and scripts/eval_regions.py on each held-out video
     separately (videos are never pooled), with the video's reviewed car boxes for the box check.
The inner-validation video is the next video after the held-out one in VIDEOS that contains all
five learnable classes and is not at a held-out video's venue (aerialrace.region_recipes).

Variants (each one change against the first model's recipe): baseline, weighted_ce,
strong_aug, whole_frame. Training runs in .venv-train (PyTorch, MPS); testing in .venv. Steps
skip work that is already done, so an interrupted run can be resumed. The confirmed split file
is never read or written: each fold's split files are written under RUN/folds/<fold>/.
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

from aerialrace import regions as R
from aerialrace import runinfo
from aerialrace.config import PROJECT_ROOT
from aerialrace.region_recipes import lovo_folds
from aerialrace.region_store import reviewed_frames

VIDEOS = ["overtaking", "single_lap", "truck", "hua2", "hua3", "shot01"]
SAME_VENUE = [{"shot01", "hua3"}]  # probably both IMS
VARIANTS = {
    "baseline": [],
    "weighted_ce": ["--loss", "weighted"],
    "strong_aug": ["--aug", "strong"],
    "whole_frame": ["--whole-frame", "0.5"],
}
COMMON = ["--iters", "2000", "--batch", "8", "--lr", "1e-3", "--device", "mps", "--seed", "0"]
TRUTH = {  # reviewed car boxes and the video name used in their "video" column
    "overtaking": ("人工标注/赛车标注/overtaking/annotations/boxes_ai_draft.csv",
                   "素材/航拍超车素材.mov"),
    "single_lap": ("人工标注/赛车标注/single_lap/annotations/boxes_ai_draft.csv",
                   "素材/航拍单车跑圈素材.mov"),
    "truck": ("人工标注/赛车标注/truck/annotations/boxes_ai_draft.csv", "素材/航拍卡车比赛.mp4"),
    "hua2": ("人工标注/赛车标注/hua2/annotations/boxes_ai_draft.csv", "素材/航拍赛车画面2.mp4"),
    "hua3": ("人工标注/赛车标注/hua3/annotations/boxes_ai_draft.csv", "素材/航拍赛车画面3.mp4"),
    "shot01": ("人工标注/赛车标注/shot01/annotations/car_boxes_draft.csv",
               "data/raw/shot01_aerial.mp4"),
}  # fmt: skip
TRAIN_PY = PROJECT_ROOT / ".venv-train" / "bin" / "python"


def classes_present(root: str, key: str) -> set[str]:
    usable, _ = reviewed_frames(root, [key])
    found = set()
    for u in usable:
        ids = np.unique(R.load_mask(Path(u["mask"])))
        found |= {R.NAMES[int(c)] for c in ids if int(c) in R.TRAIN_CLASSES}
    return found


def plan(args) -> list[dict]:
    run = Path(args.run_dir)
    every = {R.NAMES[c] for c in R.TRAIN_CLASSES}
    present = {v: classes_present(args.root, v) for v in VIDEOS}
    complete = {v for v in VIDEOS if present[v] >= every}
    folds = lovo_folds(VIDEOS, complete, SAME_VENUE)
    for f in folds:
        d = run / "folds" / f["name"]
        d.mkdir(parents=True, exist_ok=True)
        note = (f"LOVO fold {f['name']}: held-out {f['test']} is never trained or validated on. "
                f"Inner validation {f['inner_val']} picks the iteration only.")  # fmt: skip
        for name, train, val in (("inner", f["inner_train"], [f["inner_val"]]),
                                 ("refit", f["refit_train"], [])):  # fmt: skip
            body = {"status": "generated (LOVO fold; not the confirmed split)", "notes": note,
                    "train": train, "val": val, "test": f["test"]}  # fmt: skip
            (d / f"split_{name}.yaml").write_text(
                yaml.safe_dump(body, allow_unicode=True, sort_keys=False), encoding="utf-8"
            )
    info = {"videos": VIDEOS, "same_venue": [sorted(g) for g in SAME_VENUE],
            "classes_present": {k: sorted(v) for k, v in present.items()},
            "complete_videos": sorted(complete), "folds": folds}  # fmt: skip
    (run / "folds.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), "utf-8")
    return folds


def selected(args, names: str | None) -> list[dict]:
    folds = json.loads((Path(args.run_dir) / "folds.json").read_text("utf-8"))["folds"]
    if names:
        keep = names.split(",")
        folds = [f for f in folds if f["name"] in keep]
    return folds


def call(cmd: list[str], log: Path) -> None:
    print("$", " ".join(str(c) for c in cmd), flush=True)
    with log.open("w", encoding="utf-8") as fh:
        r = subprocess.run([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT,
                           cwd=PROJECT_ROOT)  # fmt: skip
    if r.returncode:
        raise SystemExit(f"failed ({r.returncode}), see {log}")


def train(args) -> None:
    run = Path(args.run_dir)
    extra = VARIANTS[args.variant]
    for f in selected(args, args.folds):
        d = run / args.variant / f["name"]
        d.mkdir(parents=True, exist_ok=True)
        splits = run / "folds" / f["name"]
        base = [TRAIN_PY, "-u", "-W", "ignore", "scripts/train_region_seg.py", "--root", args.root,
                *COMMON, *extra]  # fmt: skip
        if not (d / "inner" / "model.json").exists():
            call([*base, "--split", splits / "split_inner.yaml", "--out-dir", d / "inner",
                  "--eval-every", str(args.eval_every), "--patience", str(args.patience)],
                 d / "inner.log")  # fmt: skip
        best = json.loads((d / "inner" / "model.json").read_text("utf-8"))["best_iter"]
        if not (d / "model" / "model.json").exists():
            call([*base, "--split", splits / "split_refit.yaml", "--out-dir", d / "model",
                  "--stop-at", str(best)], d / "refit.log")  # fmt: skip
        for name in ("model.pth", "model.onnx"):  # the inner model is only for picking `best`
            (d / "inner" / name).unlink(missing_ok=True)
        print(f"{args.variant} {f['name']}: inner best iteration {best}, refit done", flush=True)


def evaluate(args) -> None:
    run = Path(args.run_dir)
    py = sys.executable
    for f in selected(args, args.folds):
        d = run / args.variant / f["name"]
        for v in f["test"]:
            if (d / "eval" / v / "eval.json").exists():
                continue
            truth, name = TRUTH[v]
            call([py, "scripts/segment_regions.py", "--backend", "onnx", "--model",
                  d / "model" / "model.onnx", "--frames-dir", Path(args.root) / v / "frames",
                  "--out-dir", d / "predictions" / v, "--truth", truth, "--video-name", name],
                 d / f"predictions_{v}.log")  # fmt: skip
            call([py, "scripts/eval_regions.py", "--pred-dir", d / "predictions" / v, "--video", v,
                  "--root", args.root, "--out-dir", d / "eval" / v, "--truth-boxes", truth,
                  "--video-name", name], d / f"eval_{v}.log")  # fmt: skip
            print(f"{args.variant} {f['name']}: evaluated {v}", flush=True)


def summary(args) -> None:
    run = Path(args.run_dir)
    folds = selected(args, None)
    names = [R.NAMES[c] for c in R.TRAIN_CLASSES]
    rows, cls_rows = [], []
    for variant in [v for v in VARIANTS if (run / v).is_dir()]:
        for f in folds:
            d = run / variant / f["name"]
            for v in f["test"]:
                ej = d / "eval" / v / "eval.json"
                if not ej.exists():
                    continue
                ev = json.loads(ej.read_text("utf-8"))
                inner = json.loads((d / "inner" / "model.json").read_text("utf-8"))
                pc = ev["per_class"]
                present = [c for c in names if pc[c]["gt_pixels"] > 0]
                total = sum(pc[c]["gt_pixels"] for c in names)
                absent_pred = {c: pc[c]["pred_pixels"] for c in names if pc[c]["gt_pixels"] == 0}
                bc = ev.get("box_check", {})
                boxes = pd.read_csv(d / "eval" / v / "box_checks.csv")
                race = boxes[boxes.gt_region.isin(["track", "runoff_grass", "pit"])]
                rows.append({
                    "variant": variant, "fold": f["name"], "video": v,
                    "inner_val": f["inner_val"], "inner_best_iter": inner["best_iter"],
                    "inner_best_miou": round(inner["best_val_mean_iou"], 4),
                    "inner_last_iter": inner.get("last_iter"),
                    "frames": len(ev["frames_scored"]),
                    "mean_iou": round(float(np.mean([pc[c]["iou"] for c in present])), 4),
                    "mean_dice": round(float(np.mean([pc[c]["dice"] for c in present])), 4),
                    "runoff_as_parking_or_fixed": ev[
                        "runoff_predicted_as_parking_or_fixed_scene"]["share"],
                    "absent_class_pred_share": round(sum(absent_pred.values()) / total, 4),
                    "absent_classes": ",".join(absent_pred),
                    "truth_boxes": bc.get("truth_boxes"),
                    "race_car_boxes": len(race),
                    "race_car_predicted_parking": bc.get("race_car_predicted_parking"),
                    "race_car_region_agrees": int((race.gt_region == race.pred_region).sum()),
                })  # fmt: skip
                for c in names:
                    cls_rows.append({"variant": variant, "fold": f["name"], "video": v,
                                     "class": c, **pc[c]})  # fmt: skip
    pd.DataFrame(rows).to_csv(run / "results_per_video.csv", index=False)
    pd.DataFrame(cls_rows).to_csv(run / "results_per_class.csv", index=False)
    (run / "tables.md").write_text(tables(pd.DataFrame(rows), pd.DataFrame(cls_rows)), "utf-8")
    print(pd.DataFrame(rows).to_string(index=False))


ZH = {"track": "赛道", "runoff_grass": "缓冲区 / 草地", "pit": "维修区",
      "parking_paddock": "停车场 / 围场", "fixed_scene": "固定场景"}  # fmt: skip


def _label(r) -> str:
    others = "、".join(v for v in r.fold.split("+") if v != r.video)
    return r.video if r.fold == r.video else f"{r.video}（与 {others} 一起留出）"


def tables(res: pd.DataFrame, cls: pd.DataFrame) -> str:
    """Markdown tables (Chinese headings) for the README; one row per held-out video."""
    if res.empty:
        return "（还没有结果）\n"
    variants = [v for v in VARIANTS if v in set(res.variant)]
    keys = res[res.variant == variants[0]][["fold", "video"]].itertuples(index=False)
    out = ["## 平均 IoU（每段留出视频单独计算；括号内为与 baseline 的差）", "",
           "| 留出视频 | " + " | ".join(variants) + " |",
           "|---" * (len(variants) + 1) + "|"]  # fmt: skip
    for k in keys:
        sub = res[(res.fold == k.fold) & (res.video == k.video)].set_index("variant")
        base = sub.mean_iou.get("baseline")
        best = sub.mean_iou.max()
        cells = []
        for v in variants:
            if v not in sub.index:
                cells.append("—")
                continue
            m = sub.mean_iou[v]
            txt = f"{m:.3f}" + ("" if v == "baseline" or base is None else f" ({m - base:+.3f})")
            cells.append(f"**{txt}**" if m == best else txt)
        out.append(f"| {_label(sub.iloc[0])} | " + " | ".join(cells) + " |")
    for v in variants:
        r = res[res.variant == v]
        out += ["", f"## {v}：逐视频、逐类别 IoU / Dice", "",
                "| 留出视频 | 内部验证（选出的迭代） | 帧数 | 平均 IoU | 平均 Dice | "
                + " | ".join(ZH.values()) + " |", "|---" * (5 + len(ZH)) + "|"]  # fmt: skip
        for x in r.itertuples(index=False):
            c = cls[(cls.variant == v) & (cls.fold == x.fold) & (cls.video == x.video)]
            c = c.set_index("class")
            cells = []
            for name in ZH:
                if c.gt_pixels[name] == 0:
                    cells.append("—")
                else:
                    cells.append(f"{c.iou[name]:.3f} / {c.dice[name]:.3f}")
            head = f"| {_label(x)} | {x.inner_val}（{x.inner_best_iter}） | {x.frames} | "
            out.append(head + f"{x.mean_iou:.3f} | {x.mean_dice:.3f} | " + " | ".join(cells) + " |")
    out += ["", "## 专门检查", "",
            "| 留出视频 | 方案 | 缓冲区 / 草地被预测成停车场或固定场景 | "
            "赛车框被预测成停车场 / 围场 | 赛车框区域与审核掩码一致 | "
            "不存在的类别被预测的像素占比 |",
            "|---|---|---|---|---|---|"]  # fmt: skip
    for x in res.sort_values(["fold", "video"]).itertuples(index=False):
        run_share, absent = x.runoff_as_parking_or_fixed, x.absent_class_pred_share
        share = "—" if pd.isna(run_share) else f"{run_share:.1%}"
        absent = f"{absent:.1%}（{x.absent_classes}）" if x.absent_classes else "—"
        out.append(f"| {_label(x)} | {x.variant} | {share} | "
                   f"{x.race_car_predicted_parking} / {x.race_car_boxes} | "
                   f"{x.race_car_region_agrees} / {x.race_car_boxes} | {absent} |")  # fmt: skip
    return "\n".join(out) + "\n"


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["plan", "train", "eval", "summary"])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--root", default="人工标注/区域标注")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="baseline")
    ap.add_argument("--folds", default=None, help="comma-separated fold names (default: all)")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--patience", type=int, default=6, help="inner run: validations without a "
                    "new best before stopping (0 = run all iterations)")  # fmt: skip
    args = ap.parse_args()
    runinfo.configure(roots=[Path(args.run_dir).absolute()], args=args)
    {"plan": plan, "train": train, "eval": evaluate, "summary": summary}[args.step](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
