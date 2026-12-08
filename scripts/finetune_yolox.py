"""Fine-tune an official YOLOX checkpoint on reviewed race-car boxes, one video-level split.

Runs in the separate training environment (PyTorch is not in the project's .venv):

    .venv-train/bin/python scripts/finetune_yolox.py
        --manifest 人工标注/赛车标注/training_runs/<run>/data_manifest.json --fold fold1
        --model yolox_s --weights models/yolox_s/yolox_s.pth
        --out-dir 人工标注/赛车标注/training_runs/<run>/yolox_s/fold1
        [--onnx-out PATH.onnx] [--iters 500] [--device auto|mps|cpu]

What it does (the recipe is fixed here, not tuned on the validation video):

- Data: the fold's TRAIN videos from the manifest (scripts/make_finetune_manifest.py): reviewed
  boxes on the annotation JPGs. Frames without a reviewed box are never used. Validation videos
  are not read at all.
- Model: YOLOX-S or -L from the YOLOX 0.3.0 source (third_party/, Apache-2.0) with the official
  COCO checkpoint. The 80-class head is kept and every box is trained as COCO "car" (id 2), so
  the exported ONNX has the same (1, 8400, 85) output as the official one and loads with the
  project's detector interface unchanged (format yolox, classes car).
- Views, matching how scripts/detect_frames.py runs the model: the whole frame letterboxed to
  640 (25 %), or a square crop of side 640-1600 px around a car or at random (75 %), resized to
  640; horizontal flip; mild brightness / contrast change; optional rotations (--rot90 for
  k x 90 degree turns, --rotate-deg / --rotate-p for small random angles; off by default, so a
  run without them reproduces the earlier views). Letterbox as at inference: BGR 0-255,
  top-left, pad 114. A car cut by the crop keeps its box if >= 50 % stays inside; otherwise its
  visible part is greyed out, so it is not learned as background.
- Training: backbone frozen (few images), neck + head trained; SGD momentum 0.9, lr 0.002 for
  batch 8, weight decay 5e-4 (not on norms / biases), 30 warm-up iterations, cosine to 5 %;
  --iters iterations; seed 0. The last checkpoint is kept (no early stopping on any video).
- Output: model_final.pth (weights only), train_log.csv, train_config.json and, with
  --onnx-out, an ONNX export (opset 11, raw grid output, decode outside the model).

YOLOX's code casts tensors with CUDA-style type strings, which Apple's MPS device rejects; three
small overrides below do the same computation with dtype casts. The YOLOX files are not edited.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YOLOX_SRC = ROOT / "third_party" / "YOLOX-0.3.0"
sys.path.insert(0, str(YOLOX_SRC))
sys.path.insert(1, str(ROOT / "src"))
sys.path.append(str(ROOT / ".venv" / "lib" / "python3.12" / "site-packages"))  # OpenCV, PyYAML

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead  # noqa: E402
from yolox.models import losses as yolox_losses  # noqa: E402
from yolox.models import yolo_head as yolox_head  # noqa: E402
from yolox.utils import meshgrid  # noqa: E402

from aerialrace import runinfo  # noqa: E402
from aerialrace.augment import rot90, rotate  # noqa: E402
from aerialrace.detection import letterbox  # noqa: E402

SIZES = {"yolox_s": (0.33, 0.50), "yolox_m": (0.67, 0.75), "yolox_l": (1.0, 1.0)}
CAR = 2  # COCO class id of "car"
INPUT = 640


# ---------------------------------------------------------------- MPS-safe overrides


def _grid(self, output, k, stride, dtype):
    grid = self.grids[k]
    b, n_ch = output.shape[0], 5 + self.num_classes
    hs, ws = output.shape[-2:]
    if grid.shape[2:4] != output.shape[2:4] or grid.device != output.device:
        dev = output.device
        yv, xv = meshgrid([torch.arange(hs, device=dev), torch.arange(ws, device=dev)])
        grid = torch.stack((xv, yv), 2).view(1, 1, hs, ws, 2).to(output.dtype)
        self.grids[k] = grid
    output = output.view(b, self.n_anchors, n_ch, hs, ws).permute(0, 1, 3, 4, 2)
    output = output.reshape(b, self.n_anchors * hs * ws, -1)
    grid = grid.view(1, -1, 2)
    output[..., :2] = (output[..., :2] + grid) * stride
    output[..., 2:4] = torch.exp(output[..., 2:4]) * stride
    return output, grid


def _bboxes_iou(a, b, xyxy=True):
    if xyxy:
        tl, br = torch.max(a[:, None, :2], b[:, :2]), torch.min(a[:, None, 2:], b[:, 2:])
        area_a, area_b = torch.prod(a[:, 2:] - a[:, :2], 1), torch.prod(b[:, 2:] - b[:, :2], 1)
    else:
        tl = torch.max(a[:, None, :2] - a[:, None, 2:] / 2, b[:, :2] - b[:, 2:] / 2)
        br = torch.min(a[:, None, :2] + a[:, None, 2:] / 2, b[:, :2] + b[:, 2:] / 2)
        area_a, area_b = torch.prod(a[:, 2:], 1), torch.prod(b[:, 2:], 1)
    en = (tl < br).to(tl.dtype).prod(dim=2)
    area_i = torch.prod(br - tl, 2) * en
    return area_i / (area_a[:, None] + area_b - area_i)


def _iou_loss(self, pred, target):
    pred, target = pred.view(-1, 4), target.view(-1, 4)
    tl = torch.max(pred[:, :2] - pred[:, 2:] / 2, target[:, :2] - target[:, 2:] / 2)
    br = torch.min(pred[:, :2] + pred[:, 2:] / 2, target[:, :2] + target[:, 2:] / 2)
    area_p, area_g = torch.prod(pred[:, 2:], 1), torch.prod(target[:, 2:], 1)
    en = (tl < br).to(tl.dtype).prod(dim=1)
    area_i = torch.prod(br - tl, 1) * en
    iou = area_i / (area_p + area_g - area_i + 1e-16)
    if self.loss_type != "iou":
        raise NotImplementedError("only the default IoU loss is overridden")
    loss = 1 - iou**2
    return (
        loss.mean() if self.reduction == "mean" else loss.sum() if self.reduction == "sum" else loss
    )


YOLOXHead.get_output_and_grid = _grid
yolox_head.bboxes_iou = _bboxes_iou
yolox_losses.IOUloss.forward = _iou_loss


# ---------------------------------------------------------------- data


def load_split(manifest: dict, fold: str) -> tuple[list[dict], dict]:
    f = next((x for x in manifest["folds"] if x["fold"] == fold), None)
    if f is None:
        raise SystemExit(f"fold {fold!r} not in the manifest")
    items = []
    for v in manifest["videos"]:
        if v["name"] not in f["train"]:
            continue
        t = pd.read_csv(ROOT / v["table"], encoding="utf-8-sig")
        if hashlib.sha256((ROOT / v["table"]).read_bytes()).hexdigest() != v["table_sha256"]:
            raise SystemExit(f"{v['table']} changed since the manifest was written")
        for fr in v["labelled_frames"]:
            g = t[t.frame == fr]
            items.append(
                {
                    "video": v["name"],
                    "frame": int(fr),
                    "jpg": ROOT / v["dir"] / "frames" / f"{int(fr):06d}.jpg",
                    "boxes": g[["x", "y", "w", "h"]].to_numpy(float),
                }
            )
    return items, f


class Views:
    """Random training views, letterboxed like scripts/detect_frames.py."""

    def __init__(self, items, seed: int, rot90: float = 0.0, rotate_deg: float = 0.0,
                 rotate_p: float = 0.0):  # fmt: skip
        self.rot90, self.rotate_deg, self.rotate_p = rot90, rotate_deg, rotate_p
        self.items = items
        self.rng = random.Random(seed)
        self.cache: dict[Path, np.ndarray] = {}

    def image(self, p: Path) -> np.ndarray:
        if p not in self.cache:
            img = cv2.imread(str(p))
            if img is None:
                raise SystemExit(f"cannot read {p}")
            self.cache[p] = img
        return self.cache[p]

    def sample(self) -> tuple[np.ndarray, np.ndarray]:
        it = self.rng.choice(self.items)
        img, boxes = self.image(it["jpg"]), it["boxes"].copy()
        H, W = img.shape[:2]
        if self.rng.random() < 0.25:
            x0, y0, x1, y1 = 0, 0, W, H
        else:
            s = int(math.exp(self.rng.uniform(math.log(INPUT), math.log(1600))))
            s = min(s, W, H)
            if len(boxes) and self.rng.random() < 0.8:
                bx, by, bw, bh = boxes[self.rng.randrange(len(boxes))]
                cx = bx + bw / 2 + self.rng.uniform(-0.4, 0.4) * s
                cy = by + bh / 2 + self.rng.uniform(-0.4, 0.4) * s
            else:
                cx, cy = self.rng.uniform(0, W), self.rng.uniform(0, H)
            x0 = int(min(max(cx - s / 2, 0), W - s))
            y0 = int(min(max(cy - s / 2, 0), H - s))
            x1, y1 = x0 + s, y0 + s
        crop = img[y0:y1, x0:x1].copy()
        keep = []
        for bx, by, bw, bh in boxes:
            ix0, iy0 = max(bx, x0), max(by, y0)
            ix1, iy1 = min(bx + bw, x1), min(by + bh, y1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            frac = (ix1 - ix0) * (iy1 - iy0) / (bw * bh)
            if frac >= 0.5:
                keep.append([ix0 - x0, iy0 - y0, ix1 - ix0, iy1 - iy0])
            else:  # mostly cut off: grey it out rather than teach it as background
                crop[int(iy0 - y0) : int(iy1 - y0) + 1, int(ix0 - x0) : int(ix1 - x0) + 1] = 114
        keep = np.asarray(keep, float).reshape(-1, 4)
        if self.rng.random() < 0.5:
            crop = crop[:, ::-1].copy()
            keep[:, 0] = crop.shape[1] - keep[:, 0] - keep[:, 2]
        if self.rng.random() < 0.8:
            a, b = self.rng.uniform(0.85, 1.15), self.rng.uniform(-15, 15)
            crop = np.clip(crop.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        # optional rotations (off by default; no random draw is made when off, so runs without
        # them reproduce the earlier views exactly)
        if self.rot90 > 0 and self.rng.random() < self.rot90:
            crop, keep = rot90(crop, keep, self.rng.choice((1, 2, 3)))
        if self.rotate_deg > 0 and self.rotate_p > 0 and self.rng.random() < self.rotate_p:
            crop, keep = rotate(crop, keep, self.rng.uniform(-self.rotate_deg, self.rotate_deg))
        lb_img, lb = letterbox(crop, INPUT, centred=False)
        keep = keep * lb.ratio
        labels = np.zeros((len(keep), 5), np.float32)
        labels[:, 0] = CAR
        labels[:, 1] = keep[:, 0] + keep[:, 2] / 2
        labels[:, 2] = keep[:, 1] + keep[:, 3] / 2
        labels[:, 3], labels[:, 4] = keep[:, 2], keep[:, 3]
        labels = labels[(labels[:, 3] >= 2) & (labels[:, 4] >= 2)]
        return lb_img.transpose(2, 0, 1).astype(np.float32), labels


def batch(views: Views, n: int, max_labels: int = 50):
    imgs, targets = [], np.zeros((n, max_labels, 5), np.float32)
    for i in range(n):
        img, lab = views.sample()
        imgs.append(img)
        targets[i, : min(len(lab), max_labels)] = lab[:max_labels]
    return torch.from_numpy(np.stack(imgs)), torch.from_numpy(targets)


# ---------------------------------------------------------------- model


def build(name: str) -> YOLOX:
    depth, width = SIZES[name]
    inc = [256, 512, 1024]
    backbone = YOLOPAFPN(depth, width, in_channels=inc, act="silu")
    return YOLOX(backbone, YOLOXHead(80, width, in_channels=inc, act="silu"))


def param_groups(model, lr, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or n.endswith(".bias") else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def export_onnx(model, path: Path) -> None:
    model = model.to("cpu").eval()
    model.head.decode_in_inference = False  # raw grid, as the official ONNX files
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        torch.zeros(1, 3, INPUT, INPUT),
        str(path),
        input_names=["images"],
        output_names=["output"],
        opset_version=11,
        dynamo=False,
    )


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--model", choices=sorted(SIZES), required=True)
    ap.add_argument("--weights", required=True, help="official YOLOX .pth checkpoint")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--onnx-out", default=None)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rot90", type=float, default=0.0, help="probability of a k x 90 deg turn")
    ap.add_argument("--rotate-deg", type=float, default=0.0, help="max random angle (deg)")
    ap.add_argument("--rotate-p", type=float, default=0.0, help="probability of a random angle")
    args = ap.parse_args()

    out = Path(args.out_dir)
    runinfo.configure(roots=[out.absolute()], args=args)
    if (out / "model_final.pth").exists():
        raise SystemExit(f"{out} has a trained model already; use another --out-dir")
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    items, fold = load_split(manifest, args.fold)
    if not items:
        raise SystemExit("no training frames")
    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    model = build(args.model)
    ck = torch.load(args.weights, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ck["model"], strict=True), []
    for p in model.backbone.backbone.parameters():  # CSPDarknet frozen
        p.requires_grad = False
    model.to(device).train()
    model.backbone.backbone.eval()
    opt = torch.optim.SGD(
        param_groups(model, args.lr, 5e-4), lr=args.lr, momentum=0.9, nesterov=True
    )
    warm = 30

    def lr_at(i):
        if i < warm:
            return args.lr * (i + 1) / warm
        q = (i - warm) / max(1, args.iters - warm)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * q)))

    out.mkdir(parents=True, exist_ok=True)
    cfg = {
        "started_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "manifest": args.manifest,
        "fold": fold,
        "train_frames": len(items),
        "train_boxes": int(sum(len(i["boxes"]) for i in items)),
        "model": args.model,
        "init_weights": args.weights,
        "init_sha256": hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(),
        "yolox_source": "YOLOX 0.3.0 (third_party/YOLOX-0.3.0, Apache-2.0), MPS-safe overrides",
        "classes": "80-class COCO head kept; every box trained as COCO car (id 2)",
        "frozen": "backbone (CSPDarknet); neck and head trained",
        "views": "25% whole frame letterboxed to 640; 75% square crop 640-1600 px (80% around a "
        "car) resized to 640; flip 0.5; brightness/contrast 0.8 prob; letterbox top-left pad 114",
        "optimizer": f"SGD nesterov momentum 0.9, lr {args.lr}, wd 5e-4 (not norms/biases)",
        "schedule": f"{warm} warm-up iters, cosine to 5%, {args.iters} iters, batch {args.batch}",
        "device": device,
        "seed": args.seed,
        "rotation": {
            "rot90_probability": args.rot90,
            "random_angle_deg": args.rotate_deg,
            "random_angle_probability": args.rotate_p,
            "boxes": "exact for 90 deg turns; axis-aligned box around turned corners otherwise",
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "load_state_dict": str(missing),
        "unexpected": unexpected,
    }
    (out / "train_config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), "utf-8")
    views = Views(items, args.seed, args.rot90, args.rotate_deg, args.rotate_p)
    log = open(out / "train_log.csv", "w", newline="", encoding="utf-8")
    w = csv.writer(log)
    w.writerow(["iter", "lr", "total_loss", "iou_loss", "conf_loss", "cls_loss", "num_fg", "sec"])
    t_start = time.time()
    print(f"{args.model} {args.fold}: {len(items)} frames from {fold['train']} on {device}")
    for i in range(args.iters):
        for g in opt.param_groups:
            g["lr"] = lr_at(i)
        x, t = batch(views, args.batch)
        x, t = x.to(device), t.to(device)
        t0 = time.time()
        outd = model(x, t)
        loss = outd["total_loss"]
        if not torch.isfinite(loss):
            raise SystemExit(f"loss is {float(loss)} at iteration {i}")
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 10 == 0 or i == args.iters - 1:
            vals = [float(outd[k]) for k in ("total_loss", "iou_loss", "conf_loss", "cls_loss")]
            fg = f"{float(outd['num_fg']):.1f}"
            row = [i, f"{lr_at(i):.6f}", *[f"{v:.4f}" for v in vals], fg, f"{time.time() - t0:.2f}"]
            w.writerow(row)
            log.flush()
            if i % 50 == 0 or i == args.iters - 1:
                el = time.time() - t_start
                print(f"  iter {i:4d}  loss {vals[0]:.3f}  ({el / 60:.1f} min)", flush=True)
    log.close()
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"model": state, "config": cfg}, out / "model_final.pth")
    cfg["finished_at"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    cfg["train_minutes"] = round((time.time() - t_start) / 60, 1)
    cfg["model_final_sha256"] = hashlib.sha256((out / "model_final.pth").read_bytes()).hexdigest()
    if args.onnx_out:
        export_onnx(model, Path(args.onnx_out))
        cfg["onnx"] = args.onnx_out
        cfg["onnx_sha256"] = hashlib.sha256(Path(args.onnx_out).read_bytes()).hexdigest()
    (out / "train_config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), "utf-8")
    print(f"saved {out / 'model_final.pth'}" + (f" and {args.onnx_out}" if args.onnx_out else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
