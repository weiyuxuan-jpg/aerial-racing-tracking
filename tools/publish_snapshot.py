"""Build the public GitHub snapshot of this repository.

    python3 tools/publish_snapshot.py OUT_DIR

Copies every tracked file at HEAD, minus the exclusions below, into OUT_DIR, then commits there.
OUT_DIR is a clone of the public repository, or a new folder. The commit message names the local
HEAD. Pushing is left to the caller. The working tree must be clean, so the snapshot is exactly
HEAD.

The local history itself is not published: its early commits hold the course documents.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# path prefix -> why it stays out
EXCLUDE = {
    "课程文档/": "course documents: the proposal PDFs carry a personal e-mail address",
    "人工标注/整理记录_20261018/": "bookkeeping of the 2026-10-18 file move (old paths, hashes)",
    "presentation/README.md": "the slide team's working notes; make_deck.py builds the deck",
    "presentation/make_package.py": "the presenter handover guide: internal team notes, as in "
    "presentation/README.md",
}
# Per-box prediction dumps of the Level 3 detector experiments; their reports and summaries stay.
DUMP_DIR = re.compile(r"^人工标注/.*/(training_runs|evaluations|race_area)/")
DUMP_FILE = re.compile(
    r"(^|/)(detections|raw_boxes|detections_tagged|boxes_with_causes|truth_with_causes)\.csv$"
    r"|(^|/)eval_[^/]*(preds|truth)\.csv$"
)


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def reason(path: str) -> str | None:
    for prefix, why in EXCLUDE.items():
        if path == prefix or path.startswith(prefix):
            return why
    if DUMP_DIR.search(path) and DUMP_FILE.search(path):
        return "per-box prediction dump of a Level 3 detector experiment"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path, help="clone of the public repository, or a new folder")
    args = ap.parse_args()
    out = args.out.resolve()
    if out == ROOT or ROOT in out.parents:
        sys.exit("OUT_DIR must be outside this repository")
    if git("status", "--porcelain", "--untracked-files=no").strip():
        sys.exit("commit or stash your changes first: the snapshot must be exactly HEAD")

    files = [f for f in git("ls-files", "-z").split("\0") if f]
    kept, left_out = [], {}
    for f in files:
        why = reason(f)
        if why:
            left_out[why] = left_out.get(why, 0) + 1
        else:
            kept.append(f)

    if not (out / ".git").exists():
        out.mkdir(parents=True, exist_ok=True)
        git("init", "-q", "-b", "main", cwd=out)
    for child in out.iterdir():  # start from empty so deletions carry over
        if child.name != ".git":
            shutil.rmtree(child) if child.is_dir() and not child.is_symlink() else child.unlink()
    size = 0
    for f in kept:
        src, dst = ROOT / f, out / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        size += src.stat().st_size

    head = git("log", "-1", "--format=%h %s").strip()
    name = git("config", "user.name").strip()
    email = git("config", "user.email").strip()
    git("add", "-A", cwd=out)
    if not git("status", "--porcelain", cwd=out).strip():
        print("nothing changed since the last snapshot")
        return 0
    message = (
        f"Snapshot of local commit {head}\n\n"
        "Built by tools/publish_snapshot.py from the local repository.\n\n"
        "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
    )
    git(
        "-c",
        f"user.name={name}",
        "-c",
        f"user.email={email}",
        "commit",
        "-q",
        "-m",
        message,
        cwd=out,
    )
    print(f"{len(kept)} files, {size / 2**20:.1f} MB -> {out}")
    for why, n in left_out.items():
        print(f"  left out {n:5d}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
