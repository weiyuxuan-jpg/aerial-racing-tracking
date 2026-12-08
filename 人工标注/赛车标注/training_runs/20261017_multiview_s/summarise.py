"""Per held-out video: official YOLOX-S vs. the previous fine-tune (only where that video was not
its training data) vs. the multi-view fold models. Run from the project root:

    .venv/bin/python 人工标注/training_runs/20261017_multiview_s/summarise.py

Every row uses the same annotation JPGs, the same detect_frames.py defaults (640 px tiles, 25 %
overlap, full frame, NMS 0.5, tile_merge nms) and the same scoring (eval_detector_matrix.py:
IoU 0.5, score 0.3, PASCAL VOC AP). Videos are never pooled. Writes heldout_comparison.csv,
heldout_comparison.md and, where a race area exists, zones_*.json next to each run's results
(confirmed area: shot01; candidate areas: hua2, hua3 = provisional).
"""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

RUN = Path("人工标注/training_runs/20261017_multiview_s")
OLD = Path("人工标注/training_runs/20261017_yolox_finetune")
VIDEOS = {  # video -> (truth table, video column value, race area, status)
    "shot01": ("人工标注/最初两个示例/shot01/car_boxes_draft.csv", "data/raw/shot01_aerial.mp4",
               "configs/race_areas/shot01.yaml"),
    "single_lap": ("人工标注/new_video_annotations_20261016/single_lap/boxes_ai_draft.csv",
                   "素材/航拍单车跑圈素材.mov", None),
    "overtaking": ("人工标注/new_video_annotations_20261016/overtaking/boxes_ai_draft.csv",
                   "素材/航拍超车素材.mov", None),
    "hua2": (str(RUN / "truth/航拍赛车画面2_truth_for_eval.csv"), "素材/航拍赛车画面2.mp4",
             "configs/race_areas/candidates/hua2_candidate.yaml"),
    "hua3": (str(RUN / "truth/航拍赛车画面3_truth_for_eval.csv"), "素材/航拍赛车画面3.mp4",
             "configs/race_areas/candidates/hua3_candidate.yaml"),
    "truck": (str(RUN / "truth/航拍卡车比赛_truth_for_eval.csv"), "素材/航拍卡车比赛.mp4", None),
}  # fmt: skip
VIEW = {"hua2": "top-down", "shot01": "steep oblique (near part close to top-down)",
        "single_lap": "low oblique chase", "overtaking": "oblique follow",
        "hua3": "shallow oblique", "truck": "steep oblique"}  # fmt: skip
# (video, model label, result dir, what the model was trained on)
EV = RUN / "eval"
SL, OV, H2, H3 = "single_lap", "overtaking", "hua2", "hua3"
ROWS = [
    ("shot01", "official YOLOX-S", EV / "shot01/official_yolox_s", "COCO only"),
    ("shot01", "previous fine-tune (final S)", EV / "shot01/prev_final_s", f"{SL}+{OV}"),
    ("shot01", "multi-view lovo_shot01", EV / "shot01/mv_lovo_shot01",
     f"{SL}+{OV}+{H2}+{H3} (hua3 same venue)"),
    ("shot01", "multi-view venue_ims_out", EV / "shot01/mv_venue_ims_out", f"{SL}+{OV}+{H2}"),
    (SL, "official YOLOX-S", OLD / "baseline/single_lap/yolox_s", "COCO only"),
    (SL, "previous fine-tune (fold2 S)", OLD / "yolox_s/fold2/val_single_lap", OV),
    (SL, "multi-view lovo_single_lap", EV / "single_lap/mv_lovo_single_lap",
     f"shot01+{OV}+{H2}+{H3}"),
    (OV, "official YOLOX-S", OLD / "baseline/overtaking/yolox_s", "COCO only"),
    (OV, "previous fine-tune (fold1 S)", OLD / "yolox_s/fold1/val_overtaking", SL),
    (OV, "multi-view lovo_overtaking", EV / "overtaking/mv_lovo_overtaking",
     f"shot01+{SL}+{H2}+{H3}"),
    (H2, "official YOLOX-S", EV / "hua2/official_yolox_s", "COCO only"),
    (H2, "previous fine-tune (final S)", EV / "hua2/prev_final_s", f"{SL}+{OV}"),
    (H2, "multi-view lovo_hua2", EV / "hua2/mv_lovo_hua2",
     f"shot01+{SL}+{OV}+{H3} (no top-down video)"),
    (H2, "multi-view lovo_hua2, NO rotation", EV / "hua2/mv_lovo_hua2_norot",
     "same, without rotation augmentation"),
    (H3, "official YOLOX-S", EV / "hua3/official_yolox_s", "COCO only"),
    (H3, "previous fine-tune (final S)", EV / "hua3/prev_final_s", f"{SL}+{OV}"),
    (H3, "multi-view lovo_hua3", EV / "hua3/mv_lovo_hua3",
     f"shot01+{SL}+{OV}+{H2} (shot01 same venue)"),
    (H3, "multi-view venue_ims_out", EV / "hua3/mv_venue_ims_out", f"{SL}+{OV}+{H2}"),
    ("truck", "official YOLOX-S", EV / "truck/official_yolox_s", "COCO only"),
    ("truck", "previous fine-tune (final S)", EV / "truck/prev_final_s", f"{SL}+{OV}"),
    ("truck", "multi-view final", EV / "truck/mv_final", "all five race-car videos (no trucks)"),
]  # fmt: skip
KEYS = ["precision", "recall", "f1", "ap", "true_boxes", "true_positives", "misses",
        "false_boxes", "matched_iou_mean"]  # fmt: skip


def main() -> int:
    out = []
    for video, label, d, trained in ROWS:
        if not (d / "eval_car.json").exists():
            out.append(
                {"video": video, "model": label, "trained_on": trained, "status": "not run yet"}
            )
            continue
        run = json.loads((d / "run.json").read_text(encoding="utf-8"))
        row = {"video": video, "view": VIEW[video], "model": label, "trained_on": trained,
               "status": "ok", "sec_per_frame": run.get("seconds_per_frame_median"),
               "image_source": run.get("image_source", "")[:28]}  # fmt: skip
        for setting in ("car", "vehicle"):
            e = json.loads((d / f"eval_{setting}.json").read_text(encoding="utf-8"))
            c = json.loads((d / f"review_{setting}/causes.json").read_text(encoding="utf-8"))
            for k in KEYS:
                row[f"{setting}_{k}"] = e[k]
            row[f"{setting}_duplicates"] = c["false_causes"].get("duplicate", 0)
        truth, vid, area = VIDEOS[video]
        # supplement, never a replacement: drop a box with >= 80 % of its area inside a
        # higher-scoring box (partial tile boxes), as in 20261017_yolox_finetune
        sup = RUN / "eval_supplement" / video / f"{d.name}_{d.parent.name}_car_contained08.json"
        sup.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "scripts/eval_detections.py", "--truth", truth,
               "--pred", str(d / "detections.csv"), "--video", vid, "--classes", "car",
               "--suppress-contained", "0.8", "--out", str(sup)]  # fmt: skip
        subprocess.run(cmd, capture_output=True, check=True)
        e = json.loads(sup.read_text(encoding="utf-8"))
        for k in ("precision", "recall", "f1", "ap", "false_boxes"):
            row[f"car_c08_{k}"] = e[k]
        if area:
            zj = d / "zones_car.json"
            cmd = [sys.executable, "scripts/eval_zones.py", "--truth", truth,
                   "--pred", str(d / "detections.csv"), "--video", vid, "--race-area", area,
                   "--classes", "car", "--out", str(zj)]  # fmt: skip
            subprocess.run(cmd, capture_output=True, check=True)
            z = json.loads(zj.read_text(encoding="utf-8"))
            row["area_status"] = z["race_area"]["status"]
            for part in ("in_area", "outside_area"):
                for k in ("precision", "recall", "false_boxes", "true_boxes"):
                    row[f"{part}_{k}"] = z[part][k]
        out.append(row)
    df = pd.DataFrame(out)
    df.to_csv(RUN / "heldout_comparison.csv", index=False)
    head = "video | model | trained on | P | R | F1 | AP | FN | FP | dup | IoU | s/frame*"
    lines = [f"| {head} | P / F1 / FP, contained 0.8 | in-area P / R (FP) |", "|---" * 14 + "|"]
    for _, r in df.iterrows():
        if r.status != "ok":
            lines.append(f"| {r.video} | {r.model} | {r.trained_on} | not run |" + " |" * 10)
            continue
        za = ""
        if isinstance(r.get("area_status"), str):
            tag = "" if r.area_status == "confirmed" else " (provisional)"
            za = f"{r.in_area_precision} / {r.in_area_recall} ({int(r.in_area_false_boxes)}){tag}"
        c08 = f"{r.car_c08_precision} / {r.car_c08_f1} / {r.car_c08_false_boxes}"
        lines.append(
            f"| {r.video} | {r.model} | {r.trained_on} | {r.car_precision} | {r.car_recall} | "
            f"{r.car_f1} | {r.car_ap} | {r.car_misses} | {r.car_false_boxes} | "
            f"{r.car_duplicates} | {r.car_matched_iou_mean} | {r.sec_per_frame:.2f} | {c08} | "
            f"{za} |"
        )
    lines += ["", "*s/frame was measured while other jobs shared the machine: not a speed "
              "comparison (see timing/ for the clean run)."]  # fmt: skip
    (RUN / "heldout_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
