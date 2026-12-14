"""Zip the final-report submission: report PDF, videos, slides, result tables and report sources.

    .venv/bin/python report/make_submission.py

Run after report/make_report.py. Copies the PDF, the presentation video, the unedited live demo
and the slide deck (from 提交文件夹/, the copies handed in for the presentation), the flat result
tables behind every table and figure of the report, the test-run log and the three report scripts
into a staging folder, replaces this machine's project path with "<project>" in the text files, and
writes 期末报告提交文件夹/EECE5639_Final_Report_Wei_Tong.zip plus a loose copy of the PDF. Both
folders are git-ignored. No footage frame is copied apart from those already inside the PDF and
the slides.
"""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
NAME = "EECE5639_Final_Report_Wei_Tong"
PDF = OUT / "report" / f"{NAME}.pdf"
HANDED_IN = ROOT / "提交文件夹"
DEST = ROOT / "期末报告提交文件夹"
STAGE = OUT / "report" / "submission" / NAME
GITHUB = "https://github.com/weiyuxuan-jpg/aerial-racing-tracking"

MEDIA = {
    "video/EECE5639_Project_Presentation_Wei_Tong.mp4": HANDED_IN
    / "EECE5639_Project_Presentation_Wei_Tong.mp4",
    "video/EECE5639_Live_Demo_Full_Take.mp4": HANDED_IN / "EECE5639_Live_Demo_Full_Take.mp4",
    "slides/EECE5639_Project_Presentation_Wei_Tong.pptx": HANDED_IN
    / "EECE5639_Project_Presentation_Wei_Tong.pptx",
}
RESULT_DIRS = ["rq1_real", "rq2_real", "rq3", "rq3_real", "rq4", "rq4_real"]
TEXT = {".csv", ".json", ".md", ".txt", ".py"}

README = f"""EECE 5639 Computer Vision, Fall 2026 - Final Project
Tracking Race Cars from a Moving Aerial Camera:
Camera-Motion Compensation for Trajectories and Stops
Team: Yuxuan Wei and Tong Xiaoxing

CONTENTS
  {NAME}.pdf
      The final report (IEEE two-column, Times New Roman 11 pt).
  video/EECE5639_Project_Presentation_Wei_Tong.mp4
      The recorded final presentation.
  video/EECE5639_Live_Demo_Full_Take.mp4
      Unedited screen recording of the live demo: one command runs the whole
      pipeline on shot01 and reproduces the reported output files.
  slides/EECE5639_Project_Presentation_Wei_Tong.pptx
      The slide deck used in the presentation. After the recording, the unit
      "car lengths" was corrected to "car sizes" (the square root of the
      first box's area, as in the report) and C2 is described as a keyframe
      every 2 s; nothing else differs from the recorded slides.
  results/
      The result tables behind the report's tables and figures, exactly as the
      project's scripts wrote them (CSV, JSON, Markdown); only this machine's
      project path is replaced by <project>.
        rq1_real/   RQ1 on real shots (Tables I-II, Fig. 3; per_keyframe.csv per shot)
        synthetic/  RQ1 on synthetic shots (Fig. 2; errors.csv per scenario)
        rq2_real/   RQ2 position and speed on real shots (Fig. 4)
        rq3/        RQ3 on synthetic stop shots (Table III, Fig. 5)
        rq3_real/   RQ3 real stop cases
        rq4/        RQ4 difficulty sweeps (Table IV, synthetic AUC in Fig. 6)
        rq4_real/   RQ4 failure taxonomy and AUC on real keyframes (Fig. 6)
        test_runs.csv  log of every run on a held-out test shot (frozen parameters)
      Every folder has a run_info.json with the code version, configuration
      hash, inputs and command of the run that wrote it.
  report_source/
      The scripts that draw the figures and typeset the PDF from these tables
      (make_report_figures.py, make_report.py, layout.py, make_submission.py).

CODE AND DATA
  {GITHUB}
  Code, configurations, annotations and project records; start with README.md.
  The footage itself is not redistributed: six clips are under the Pexels
  License and the others were found online with their authors' statement
  that they are free to use.

USE OF AI
  Claude (Anthropic) was used under Yuxuan Wei's direction for code, for
  drafting and reviewing the real-data annotations, and for drafting the
  figures, slides and this report. The ground truth of the real footage was
  drafted and reviewed by AI; only shot01's reference frame was annotated by
  hand. Every number in the report comes from a logged run.
"""


def copy_text(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix in TEXT:
        dst.write_text(
            src.read_text(encoding="utf-8").replace(str(ROOT), "<project>"), encoding="utf-8"
        )
    else:
        shutil.copy2(src, dst)


def main() -> int:
    missing = [p for p in [PDF, *MEDIA.values()] if not p.exists()]
    if missing:
        sys.exit(f"missing: {', '.join(str(p) for p in missing)}")
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)

    shutil.copy2(PDF, STAGE / PDF.name)
    (STAGE / "README.txt").write_text(README, encoding="utf-8")
    for rel, src in MEDIA.items():
        (STAGE / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, STAGE / rel)

    res = STAGE / "results"
    for d in RESULT_DIRS:
        for f in sorted((OUT / d).glob("*")):
            if f.is_file() and (f.suffix in TEXT or f.name.endswith(".csv.gz")):
                copy_text(f, res / d / f.name)
    for f in sorted((OUT / "rq1_real").glob("*/per_keyframe.csv")):
        copy_text(f, res / "rq1_real" / f.parent.name / f.name)
    for f in sorted((OUT / "synthetic").glob("*/errors.csv")):
        copy_text(f, res / "synthetic" / f.parent.name / f.name)
    copy_text(OUT / "synthetic" / "run_info.json", res / "synthetic" / "run_info.json")
    copy_text(ROOT / "data" / "test_runs.csv", res / "test_runs.csv")
    for f in ("make_report_figures.py", "make_report.py", "layout.py", "make_submission.py"):
        copy_text(ROOT / "report" / f, STAGE / "report_source" / f)

    DEST.mkdir(exist_ok=True)
    zpath = DEST / f"{NAME}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(STAGE.rglob("*")):
            if f.is_file():
                z.write(f, Path(NAME) / f.relative_to(STAGE))
    shutil.copy2(PDF, DEST / PDF.name)
    print(zpath, f"{zpath.stat().st_size / 2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
