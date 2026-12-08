"""Full-frame detection scores for ONE video, split by race-area zone (nothing is removed).

    python scripts/eval_zones.py --truth TRUTH.csv --pred DIR/detections.csv --video VIDEO
        [--race-area configs/race_areas/<shot>.yaml] [--classes car] [--score 0.3] [--iou 0.5]
        [--nms-iou 0.5] [--out FILE.json]

The full-frame result is the main one: every prediction and every truth box takes part, matched
one-to-one exactly as scripts/eval_detections.py does. The zone split then attributes that SAME
matching, it does not re-match:

  a hit or a miss  belongs to the zone of the truth box's centre;
  a false box      belongs to the zone of the predicted box's centre.

So in-area + outside add up to the full-frame counts. "outside" is any excluded zone of the
race area (also listed zone by zone). Truth boxes outside the area are kept and scored: they may
be race cars that left the track, which is why the area is never used to delete boxes. AP per
zone uses the hits of that zone's truth boxes and the false boxes inside it. With a candidate
(unconfirmed) area every zone number is provisional, and the output says so.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

from aerialrace import runinfo
from aerialrace.race_area import RaceAreaError, load_race_area

ROOT = Path(__file__).resolve().parents[1]


def _eval_module():
    spec = importlib.util.spec_from_file_location(
        "eval_detections", ROOT / "scripts" / "eval_detections.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


E = _eval_module()


def zones_for(area, df: pd.DataFrame) -> list[str]:
    out = [""] * len(df)
    pos = {i: k for k, i in enumerate(df.index)}
    for f, g in df.groupby("frame"):
        pts = list(zip(g.x + g.w / 2, g.y + g.h / 2, strict=True))
        for i, z in zip(g.index, area.zone_of(int(f), pts), strict=True):
            out[pos[i]] = z or "in_area"
    return out


def part(truth: pd.DataFrame, preds: pd.DataFrame, score: float, name: str) -> dict:
    """Scores of one zone set from the full-frame matching (see module docstring)."""
    t = truth[truth.zone_group == name]
    tp = int(t.hit.sum())
    fn = len(t) - tp
    on = preds[preds.score >= score]
    fp = int(((~on.tp) & (on.zone_group == name)).sum())
    ap_rows = preds[
        (preds.tp & (preds.truth_zone_group == name)) | (~preds.tp & (preds.zone_group == name))
    ]
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / len(t) if len(t) else None
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    ap = E.average_precision(ap_rows.score, ap_rows.tp, len(t)) if len(t) else None
    r3 = lambda v: None if v is None else round(v, 3)  # noqa: E731
    return {"true_boxes": len(t), "true_positives": tp, "misses": fn, "false_boxes": fp,
            "precision": r3(prec), "recall": r3(rec), "f1": r3(f1), "ap": r3(ap)}  # fmt: skip


@runinfo.recorded
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--truth", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--race-area", default=None)
    ap.add_argument("--classes", default="car")
    ap.add_argument("--score", type=float, default=0.3)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--nms-iou", type=float, default=None, help="merge several classes' boxes")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    runinfo.configure(
        roots=[Path(args.out).absolute().parent] if args.out else None,
        args=args,
        inputs=[args.truth, args.pred],
    )

    truth = pd.read_csv(args.truth, encoding="utf-8-sig")
    truth = truth[truth.video == args.video] if "video" in truth else truth
    if truth.empty:
        ap.error(f"no truth rows for {args.video!r}")
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    pred = E.load_pred(args.pred, "detector", classes, 0.0, args.nms_iou)
    full = E.evaluate(truth, pred, args.iou, args.score)
    res = {
        "video": args.video,
        "truth": args.truth,
        "pred": args.pred,
        "classes": classes,
        "score_threshold": args.score,
        "iou": args.iou,
        "full_frame": {
            k: full[k]
            for k in (
                "frames_scored",
                "true_boxes",
                "true_positives",
                "misses",
                "false_boxes",
                "precision",
                "recall",
                "f1",
                "ap",
                "matched_iou_mean",
            )
        },  # fmt: skip
        "attribution": "hits/misses by the truth box's centre zone, false boxes by the predicted "
        "box's centre zone; one full-frame matching, no re-matching",
    }
    try:
        area = load_race_area(args.race_area)
    except RaceAreaError as e:
        print(f"RACE AREA UNUSABLE: {e}")
        return 2
    if area is None:
        res["zones"] = None
        res["note"] = "no race area configured: full-frame result only"
    else:
        tr = pd.DataFrame(full["truth_records"])
        pr = pd.DataFrame(full["pred_records"])
        try:
            tr["zone"] = zones_for(area, tr) if len(tr) else []
            pr["zone"] = zones_for(area, pr) if len(pr) else []
        except RaceAreaError as e:
            print(f"RACE AREA UNUSABLE: {e}\nNo zone split written (full frame above stands).")
            return 2
        tr["zone_group"] = (tr.zone != "in_area").map({True: "outside", False: "in_area"})
        pr["zone_group"] = (pr.zone != "in_area").map({True: "outside", False: "in_area"})
        tzg = tr.set_index("truth_row").zone_group
        pr["truth_zone_group"] = pr.truth_row.map(tzg)
        pr["tp"] = pr.tp.astype(bool)
        res["race_area"] = {"config": args.race_area, "status": area.status,
                            "provisional": area.status != "confirmed"}  # fmt: skip
        res["in_area"] = part(tr, pr, args.score, "in_area")
        res["outside_area"] = part(tr, pr, args.score, "outside")
        on = pr[pr.score >= args.score]
        res["outside_by_zone"] = {
            z: {"true_boxes": int((tr.zone == z).sum()), "hits": int(tr[(tr.zone == z)].hit.sum()),
                "false_boxes": int(((~on.tp) & (on.zone == z)).sum())}
            for z in sorted(set(tr.zone) | set(on.zone)) if z != "in_area"
        }  # fmt: skip
        f = res["full_frame"]
        for key in ("true_positives", "misses", "false_boxes"):
            assert res["in_area"][key] + res["outside_area"][key] == f[key], key
    print(
        json.dumps(
            {k: v for k, v in res.items() if k != "attribution"}, indent=1, ensure_ascii=False
        )
    )
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
