"""Write AI-drawn draft polygons (a YAML per video) into the region records (helper).

    python 人工标注/region_segmentation/tools/apply_ai_drafts.py --video overtaking
        [--root 人工标注/region_segmentation] [--spec <root>/<video>/ai_draft_polygons.yaml]
        [--keep-existing] [--reopened-ok]

The spec maps frame -> list of {label, points, note}, painted in order (later shapes cover
earlier ones; label "unlabelled" erases). The polygons were drawn by an AI assistant from each
frame's picture (no segmentation model, no SAM). Each record gets status
"draft_pending_review": NOT ground truth until a person edits and approves it.

Records a person has approved (reviewed) are never touched. Records in human_in_progress are
touched only with --reopened-ok and only when their last history entry is a reopen (a frame a
person asked to have redrawn). --keep-existing keeps every shape that is not an AI draft
(e.g. polygons a person reviewed earlier) and paints it ON TOP of the new draft, so those
labels win where they overlap; re-running is idempotent.
"""

import argparse
import sys
from pathlib import Path

import yaml

from aerialrace import regions as R
from aerialrace.region_store import VideoDir

WHO = "Claude (AI draft)"
SOURCE = "ai_draft:claude_manual_polygons"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--root", default="人工标注/region_segmentation")
    ap.add_argument("--spec", default=None)
    ap.add_argument("--keep-existing", action="store_true")
    ap.add_argument("--reopened-ok", action="store_true")
    args = ap.parse_args()
    vd = VideoDir(args.root, args.video)
    spec_path = Path(args.spec or vd.dir / "ai_draft_polygons.yaml")
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    for f, shapes in sorted(spec["frames"].items()):
        rec = vd.record(int(f))
        reopened = rec["history"][-1]["what"].startswith("reopened")
        if rec["status"] == R.REVIEWED or (
            rec["status"] == R.IN_PROGRESS and not (args.reopened_ok and reopened)
        ):
            print(f"frame {f}: {rec['status']}, left untouched")
            continue
        for s in shapes:
            R.class_id(s["label"])  # validate
        new = [{"label": s["label"], "points": [[float(x), float(y)] for x, y in s["points"]],
                "source": SOURCE, "note": s.get("note", "")} for s in shapes]  # fmt: skip
        kept = [s for s in rec["shapes"] if not str(s.get("source", "")).startswith("ai_draft:")]
        rec["shapes"] = new + (kept if args.keep_existing else [])
        rec["status"] = R.DRAFT
        rec["draft_source"] = (f"AI draft polygons drawn by Claude from the frame "
                               f"({spec_path.name}); no segmentation model; "
                               "needs human review")  # fmt: skip
        if args.keep_existing and kept:
            rec["draft_source"] += f"; {len(kept)} earlier shapes kept on top"
        rec["history"].append({"time": R.now(), "who": WHO,
                               "what": f"{len(shapes)} AI draft polygons from "
                                       f"{spec_path.name}"
                                       + (f" + {len(kept)} kept on top"
                                          if args.keep_existing else "")})  # fmt: skip
        vd.save(rec, WHO, f"AI draft: {len(shapes)} polygons ({R.DRAFT})")
        m = R.rasterise(rec)
        print(f"frame {f}: {len(shapes)} polygons"
              + (f" + {len(kept)} kept" if args.keep_existing else "")
              + f", labelled {(m != R.UNLABELLED).mean():.0%}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
