"""Load YAML configs, resolve project-relative paths, edit target boxes in place."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None, _depth: int = 0) -> dict[str, Any]:
    """Read a YAML config; defaults to ``configs/default.yaml``.

    A config may build on another one: a top-level ``extends: <file>`` (relative to this file)
    loads that config first and merges this one over it with ``deep_merge``, so a generated draft
    (``configs/generated/<shot>.yaml``) only holds its own ``real_shots`` entries. Configs without
    ``extends`` load exactly as before."""
    path = Path(path or DEFAULT_CONFIG)
    from aerialrace.runinfo import note_input  # here: runinfo imports this module

    note_input(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or "extends" not in cfg:
        return cfg
    if _depth >= 5:
        raise ValueError(f"{path}: 'extends' nested too deep (a cycle?)")
    base = Path(cfg.pop("extends"))
    base = base if base.is_absolute() else path.parent / base
    return deep_merge(load_config(base, _depth + 1), cfg)


def merge_known(base: dict, override: dict | None, known, where: str) -> dict:
    """``deep_merge(base, override)``, refusing keys of ``override`` outside ``known``: a
    misspelt per-shot setting must not silently do nothing."""
    bad = sorted(set(override or {}) - set(known))
    if bad:
        raise ValueError(f"{where}: unknown setting(s) {', '.join(bad)} "
                         f"(known: {', '.join(sorted(known))})")  # fmt: skip
    return deep_merge(base, override)


def deep_merge(base: dict, override: dict | None) -> dict:
    """``base`` with ``override`` applied key by key; nested dicts merge instead of replacing."""
    out = dict(base)
    for k, v in (override or {}).items():
        nested = isinstance(v, dict) and isinstance(out.get(k), dict)
        out[k] = deep_merge(out[k], v) if nested else v
    return out


def resolve(path: str | Path) -> Path:
    """Resolve a config path relative to the project root (absolute paths pass through)."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _shot_block(lines: list[str], shot: str) -> tuple[int, int]:
    """[start, end) line range of ``real_shots.<shot>`` (start = the ``  <shot>:`` line)."""
    top = next(
        (i for i, ln in enumerate(lines) if ln.split("#")[0].rstrip() == "real_shots:"), None
    )
    if top is None:
        raise KeyError("real_shots")
    start = None
    for i in range(top + 1, len(lines)):
        body = lines[i].strip()
        if not body or body.startswith("#"):
            continue
        indent = len(lines[i]) - len(lines[i].lstrip(" "))
        if indent == 0 or (indent == 2 and start is not None):
            if start is None:
                break
            return start, i
        if indent == 2 and body.split(":")[0] == shot:
            start = i
    if start is None:
        raise KeyError(f"real_shots.{shot}")
    return start, len(lines)


def _put(line: str, value: str) -> str:
    """``line`` (``    key: old   # comment``) with a new value; the comment keeps its column."""
    body = line.rstrip("\n")
    nl = line[len(body) :]
    key = body.split(":", 1)[0]
    new = f"{key}: {value}"
    hash_at = body.find(" #", len(key))
    if hash_at < 0:
        return new + nl
    col = hash_at + 1
    new = new.ljust(col) if len(new) < col else new + "  "
    return new + body[col:] + nl


def set_target_box(
    text: str, shot: str, box, frame: int | None = None, reinit: bool = False
) -> str:
    """Config text with a box written into ``real_shots.<shot>``, comments and layout kept.

    ``reinit=False``: ``init_box`` = box (and ``init_frame`` = frame if given). ``reinit=True``:
    add or replace ``reinit_boxes[frame]``, written as a flow mapping sorted by frame.
    Raises KeyError if the shot or one of its keys is missing.
    """
    lines = text.splitlines(keepends=True)
    start, end = _shot_block(lines, shot)
    box = [int(round(float(v))) for v in box]

    def find(key: str) -> int:
        for j in range(start + 1, end):
            if lines[j].startswith("    ") and lines[j].lstrip().startswith(f"{key}:"):
                return j
        raise KeyError(f"real_shots.{shot}.{key}")

    if reinit:
        if frame is None:
            raise ValueError("a re-init box needs its frame")
        j = find("reinit_boxes")
        value = lines[j].split(":", 1)[1].split(" #", 1)[0].strip()
        boxes = {int(k): v for k, v in (yaml.safe_load(value) or {}).items()}
        boxes[int(frame)] = box
        items = (f"{k}: [{', '.join(str(int(x)) for x in v)}]" for k, v in sorted(boxes.items()))
        lines[j] = _put(lines[j], "{" + ", ".join(items) + "}")
    else:
        j = find("init_box")
        lines[j] = _put(lines[j], "[" + ", ".join(map(str, box)) + "]")
        if frame is not None:
            j = find("init_frame")
            lines[j] = _put(lines[j], str(int(frame)))
    return "".join(lines)
