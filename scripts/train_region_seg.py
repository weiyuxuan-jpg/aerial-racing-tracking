"""Train a scene-region segmenter on REVIEWED masks only, split by whole video (.venv-train).

    .venv-train/bin/python scripts/train_region_seg.py --split SPLIT.yaml --out-dir OUT
        [--root 人工标注/区域标注] [--iters 2000] [--device mps] [--seed 0]
    .venv-train/bin/python scripts/train_region_seg.py --smoke-test --out-dir DIR  # plumbing only

Optional recipe changes (defaults = the first model's recipe; see aerialrace.region_recipes):
    --loss weighted     class-weighted cross-entropy (median-frequency weights, training masks)
    --aug strong        scale x0.5-2, rotation +-15 deg, stronger colour jitter
    --whole-frame P     with probability P an iteration trains on whole frames at the export input
                        size (batch // 2 frames) instead of random crops
    --stop-at N         keep the --iters schedule but stop after N iterations and save that model
                        (refit to an iteration chosen on a validation video)
    --patience K        stop after K validations without a new best (0 = never)

Refuses to train (exit 3, "BLOCKED") unless every training frame's mask is reviewed by a named
person and unchanged since: drafts, frames in progress and unlabelled frames are never used.
The split file lists video keys per set (train / val / test); a video may be in one set only,
so neighbouring frames of one video never land in different sets.

Model: the YOLOX-S backbone and PAFPN (CSPDarknet, COCO-trained weights from the local
models/yolox_s/yolox_s.pth; nothing is downloaded) with a light head: the three PAFPN levels
are projected to 96 channels, upsampled to stride 8, summed, refined by a 3x3 conv and
classified into the 5 learnable classes, then upsampled to the input. Loss: cross-entropy
that ignores UNLABELLED and "uncertain" pixels. Training views: the frame scaled to 1024 px
wide (x 0.75-1.25), a random 512 x 512 crop, horizontal flip, brightness/contrast jitter.

Writes OUT/model.pth, OUT/model.onnx (input 1 x 3 x 576 x 1024, logits 1 x 5 x 576 x 1024),
OUT/model.json (classes, input size, normalisation, the frames and reviewers used, seed) and
OUT/train_log.csv. The ONNX loads with scripts/segment_regions.py --backend onnx.

--smoke-test trains 30 iterations on synthetic shapes to check the code runs end to end; its
model is meaningless and must never be used or reported.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YOLOX_SRC = ROOT / "third_party" / "YOLOX-0.3.0"
sys.path.insert(0, str(YOLOX_SRC))
sys.path.insert(1, str(ROOT / "src"))
sys.path.append(str(ROOT / ".venv" / "lib" / "python3.12" / "site-packages"))  # OpenCV, PyYAML

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from yolox.models import YOLOPAFPN  # noqa: E402

from aerialrace import region_recipes as RR  # noqa: E402
from aerialrace import regions as R  # noqa: E402
from aerialrace import runinfo  # noqa: E402
from aerialrace.region_store import load_split, reviewed_frames  # noqa: E402

CLASSES = [R.NAMES[c] for c in R.TRAIN_CLASSES]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
INPUT = (1024, 576)  # w, h for inference / export


class RegionNet(nn.Module):
    def __init__(self, n_classes: int = len(CLASSES), width: float = 0.5, depth: float = 0.33):
        super().__init__()
        self.backbone = YOLOPAFPN(depth, width, act="silu")
        chans = [int(c * width) for c in (256, 512, 1024)]
        self.proj = nn.ModuleList(nn.Conv2d(c, 96, 1) for c in chans)
        self.refine = nn.Sequential(nn.Conv2d(96, 96, 3, padding=1), nn.BatchNorm2d(96), nn.SiLU())
        self.cls = nn.Conv2d(96, n_classes, 1)

    def forward(self, x):
        feats = self.backbone(x)  # strides 8, 16, 32
        size = feats[0].shape[-2:]
        y = sum(F.interpolate(p(f), size=size, mode="bilinear", align_corners=False)
                for p, f in zip(self.proj, feats, strict=True))  # fmt: skip
        y = self.cls(self.refine(y))
        return F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)


def load_backbone(model: RegionNet, weights: Path) -> dict:
    sd = torch.load(weights, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd)
    bb = {k[len("backbone.") :]: v for k, v in sd.items() if k.startswith("backbone.")}
    res = model.backbone.load_state_dict(bb, strict=False)
    return {
        "loaded": len(bb),
        "missing": len(res.missing_keys),
        "unexpected": len(res.unexpected_keys),
    }


def to_target(mask: np.ndarray) -> np.ndarray:
    t = mask.astype(np.int64)
    t[(mask == R.UNCERTAIN) | (mask == R.UNLABELLED)] = 255  # ignored
    return t


def normalise(img_bgr: np.ndarray) -> np.ndarray:
    x = img_bgr[:, :, ::-1].astype(np.float32) / 255.0
    return ((x - np.array(MEAN, np.float32)) / np.array(STD, np.float32)).transpose(2, 0, 1)


class Views:
    def __init__(self, items: list[dict], seed: int, crop: int = 512, aug: str = "base",
                 whole_frame: float = 0.0):  # fmt: skip
        self.items = items
        self.rng = random.Random(seed)
        self.crop = crop
        self.aug = aug
        self.whole_frame = whole_frame
        self.cache = {}

    def load(self, it):
        key = (it["image"], it["mask"])
        if key not in self.cache:
            img = cv2.imread(it["image"])
            mask = cv2.imread(it["mask"], cv2.IMREAD_UNCHANGED)
            s = INPUT[0] / img.shape[1]
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            self.cache[key] = (img, mask)
        return self.cache[key]

    def sample(self):
        img, mask = self.load(self.rng.choice(self.items))
        if self.aug == "strong":
            img, mask = RR.strong_view(img, mask, self.rng, self.crop)
            return normalise(img), to_target(mask)
        s = self.rng.uniform(0.75, 1.25)
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        c = self.crop
        if img.shape[0] < c or img.shape[1] < c:
            ph, pw = max(0, c - img.shape[0]), max(0, c - img.shape[1])
            img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
            mask = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=R.UNLABELLED)
        y = self.rng.randint(0, img.shape[0] - c)
        x = self.rng.randint(0, img.shape[1] - c)
        img, mask = img[y : y + c, x : x + c], mask[y : y + c, x : x + c]
        if self.rng.random() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        if self.rng.random() < 0.8:
            a, b = self.rng.uniform(0.8, 1.2), self.rng.uniform(-20, 20)
            img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        return normalise(np.ascontiguousarray(img)), to_target(np.ascontiguousarray(mask))

    def frame_sample(self):
        img, mask = self.load(self.rng.choice(self.items))
        img, mask = RR.whole_frame_view(img, mask, self.rng, INPUT, self.aug == "strong")
        return normalise(img), to_target(mask)

    def batch(self, n):
        if self.whole_frame and self.rng.random() < self.whole_frame:
            xs, ys = zip(*(self.frame_sample() for _ in range(max(1, n // 2))), strict=True)
        else:
            xs, ys = zip(*(self.sample() for _ in range(n)), strict=True)
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


@torch.no_grad()
def evaluate(model, items, device) -> dict:
    """Per-video confusion on full frames at the export input size (val set only)."""
    model.eval()
    per = {}
    for it in items:
        img = cv2.resize(cv2.imread(it["image"]), INPUT, interpolation=cv2.INTER_AREA)
        mask = cv2.imread(it["mask"], cv2.IMREAD_UNCHANGED)
        logits = model(torch.from_numpy(normalise(img)[None]).to(device))
        pred = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
        pred = np.array(R.TRAIN_CLASSES, np.uint8)[pred]
        pred = cv2.resize(pred, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
        per.setdefault(it["video_key"], 0)
        per[it["video_key"]] = per[it["video_key"]] + R.confusion(mask, pred)
    model.train()
    out = {}
    for k, cm in per.items():
        sc = R.per_class_scores(cm)
        ious = [v["iou"] for v in sc.values() if v["iou"] is not None and v["gt_pixels"] > 0]
        out[k] = {"mean_iou": round(float(np.mean(ious)), 4) if ious else None, "classes": sc}
    return out


def smoke_data(tmp: Path, n: int = 6) -> list[dict]:
    rng = np.random.default_rng(0)
    items = []
    for i in range(n):
        img = np.full((720, 1280, 3), 120, np.uint8)
        mask = np.full((720, 1280), R.UNLABELLED, np.uint8)
        for k in range(5):
            col = tuple(int(v) for v in rng.integers(0, 255, 3))
            pts = rng.integers(0, [1280, 720], (5, 2)).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(img, [pts], col)
            cv2.fillPoly(mask, [pts], k)
        cv2.imwrite(str(tmp / f"{i}.jpg"), img)
        cv2.imwrite(str(tmp / f"{i}.png"), mask)
        items.append({"video_key": f"synthetic{i % 2}", "frame": i, "image": str(tmp / f"{i}.jpg"),
                      "mask": str(tmp / f"{i}.png"),
                      "reviewer": "SYNTHETIC (smoke test)"})  # fmt: skip
    return items


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="人工标注/区域标注")
    ap.add_argument("--split", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--weights", default=str(ROOT / "models/yolox_s/yolox_s.pth"))
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--loss", choices=["ce", "weighted"], default="ce")
    ap.add_argument("--aug", choices=["base", "strong"], default="base")
    ap.add_argument("--whole-frame", type=float, default=0.0)
    ap.add_argument("--stop-at", type=int, default=None)
    ap.add_argument("--patience", type=int, default=0)
    args = ap.parse_args()
    runinfo.configure(roots=[Path(args.out_dir).absolute()], args=args)
    if args.stop_at is not None and not 1 <= args.stop_at <= args.iters:
        ap.error("--stop-at must be within 1..--iters")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.smoke_test:
        tmp = Path(tempfile.mkdtemp(prefix="region_smoke_"))
        items = smoke_data(tmp)
        train = [i for i in items if i["video_key"] == "synthetic0"]
        val = [i for i in items if i["video_key"] == "synthetic1"]
        sets, refused = {"train": ["synthetic0"], "val": ["synthetic1"], "test": []}, []
        args.iters, args.batch, args.eval_every = 30, 2, 30
    else:
        if not args.split:
            ap.error("--split is required (video keys per set)")
        sets = load_split(args.split)
        train, refused = reviewed_frames(args.root, sets["train"])
        val, refused_v = reviewed_frames(args.root, sets["val"])
        refused += refused_v
        if not train:
            print(f"BLOCKED: no reviewed masks in the training videos {sets['train']}. "
                  "Annotate and approve frames with scripts/annotate_regions.py first "
                  "(drafts are never used).")  # fmt: skip
            for r in refused[:20]:
                print("  refused:", r)
            return 3
    model = RegionNet()
    load_info = load_backbone(model, Path(args.weights))
    model.to(args.device).train()
    params = [{"params": model.backbone.parameters(), "lr": args.lr * 0.1},
              {"params": [p for n, p in model.named_parameters()
                          if not n.startswith("backbone.")]}]  # fmt: skip
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr * 0.1, args.lr],
                                                total_steps=args.iters, pct_start=0.05)  # fmt: skip
    views = Views(train, args.seed, aug=args.aug, whole_frame=args.whole_frame)
    weights = None
    if args.loss == "weighted":
        weights = RR.class_weights([views.load(i)[1] for i in train])
    weight_t = None if weights is None else torch.tensor(weights, device=args.device)
    last = args.stop_at or args.iters
    log, best, stale = [], (-1.0, None), 0
    t0 = time.time()
    for it in range(1, last + 1):
        x, y = views.batch(args.batch)
        logits = model(x.to(args.device))
        loss = F.cross_entropy(logits, y.to(args.device), weight=weight_t, ignore_index=255)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        row = {
            "iter": it,
            "loss": round(loss.item(), 4),
            "minutes": round((time.time() - t0) / 60, 2),
        }
        if val and (it % args.eval_every == 0 or it == last):
            ev = evaluate(model, val, args.device)
            m = [v["mean_iou"] for v in ev.values() if v["mean_iou"] is not None]
            row["val_mean_iou_per_video"] = json.dumps({k: v["mean_iou"] for k, v in ev.items()})
            score = float(np.mean(m)) if m else -1.0
            if score > best[0]:
                best, stale = (score, it), 0
                torch.save(model.state_dict(), out / "model.pth")
            else:
                stale += 1
        log.append(row)
        if it % 50 == 0 or it == last:
            print(row)
        if args.patience and stale >= args.patience:
            print(f"early stop at iteration {it}: {stale} validations without a new best")
            break
    if not val:
        torch.save(model.state_dict(), out / "model.pth")
    model.load_state_dict(torch.load(out / "model.pth", map_location=args.device))
    model.cpu().eval()
    dummy = torch.zeros(1, 3, INPUT[1], INPUT[0])
    torch.onnx.export(model, dummy, str(out / "model.onnx"), input_names=["images"],
                      output_names=["logits"], opset_version=17, dynamo=False)  # fmt: skip
    with (out / "train_log.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, sorted({k for r in log for k in r}))
        w.writeheader()
        w.writerows(log)
    meta = {"classes": CLASSES, "input_size": list(INPUT), "mean": MEAN, "std": STD,
            "smoke_test": args.smoke_test, "split": sets, "split_file": args.split,
            "train_frames": [(i["video_key"], i["frame"], i["reviewer"]) for i in train],
            "val_frames": [(i["video_key"], i["frame"]) for i in val],
            "refused_frames": len(refused), "best_val_mean_iou": best[0], "best_iter": best[1],
            "iters": args.iters, "batch": args.batch, "lr": args.lr, "seed": args.seed,
            "loss": args.loss, "class_weights": weights, "aug": args.aug,
            "whole_frame": args.whole_frame, "stop_at": args.stop_at,
            "patience": args.patience, "last_iter": log[-1]["iter"] if log else 0,
            "device": args.device, "init_weights": args.weights, "backbone_load": load_info,
            "software": {"torch": torch.__version__, "opencv": cv2.__version__,
                         "python": platform.python_version()}}  # fmt: skip
    if args.smoke_test:
        meta["WARNING"] = "SMOKE TEST on synthetic shapes: meaningless model, never use or report"
    (out / "model.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print(f"wrote {out / 'model.onnx'} and {out / 'model.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
