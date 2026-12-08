"""Run metadata (task F-1): every output directory says which code, settings and inputs made it.

A script decorates its ``main`` with ``recorded`` and, once it knows its settings, calls
``configure(cfg, ...)``. When ``main`` returns or raises, every file under the run's output
roots (default: the config's ``paths.outputs``) written since the run started is listed with
its SHA-256 in a ``run_info.json`` in that file's own directory, next to the run's record:

- the script, command line, parsed arguments, working directory, start and end time, status
  (``ok``, ``exit code N``, ``failed: ...``, ``interrupted``);
- the code as the run started: git commit, whether src/, scripts/ or configs/ differ from it, and
  a digest of those three folders, so uncommitted code is pinned too; Python and library versions;
- the whole config as loaded, its files and its digest (the same as ``shots.config_digest``);
- the inputs: every file read through the shared loaders (videos, synthetic ground truth,
  cached front ends, annotation tables, detector weights, configs, ...; ``note_input``) and any
  the script adds, each with size and SHA-256 as read. Worker processes report theirs too.

A directory written by several runs keeps one record per run that still owns a file there:
``files`` maps each file to its hash and the run that wrote it, ``runs`` holds those runs, so a
table rewritten by a partial rerun and one left from an earlier run each point to their own
run. "Written since the run started" goes by modification time: two runs writing into the same
tree at the same time cannot be told apart.
"""

from __future__ import annotations

import datetime as dt
import functools
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import uuid
from importlib import metadata
from pathlib import Path
from typing import Any

from aerialrace.config import PROJECT_ROOT, resolve

NAME = "run_info.json"
CODE_DIRS = ("src", "scripts", "configs")
SKIP = {NAME, ".DS_Store"}
LIBRARIES = ("numpy", "opencv-python", "opencv-contrib-python", "opencv-python-headless",
             "pandas", "scipy", "onnxruntime", "torch", "matplotlib")  # fmt: skip
CHILD_LOG = "AERIALRACE_RUN_INPUTS"  # env: worker processes append their inputs to this file

_ACTIVE: Run | None = None
_HASHES: dict[tuple[str, int, int], str] = {}  # (path, size, mtime_ns) -> sha256, per process


def sha256_file(path: Path) -> str:
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _HASHES:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        _HASHES[key] = h.hexdigest()
    return _HASHES[key]


def _rel(path: Path) -> str:
    path = Path(os.path.normpath(path))  # configs/experiments/../default.yaml -> configs/...
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def describe_input(path: str | Path) -> dict:
    """Size and SHA-256 of a file (a directory: of its files, combined); ``missing`` if absent."""
    p = Path(resolve(path)).absolute()
    out: dict[str, Any] = {}
    if p.is_symlink():
        out["target"] = _rel(p.resolve())
    if p.is_file():
        return out | {"size": p.stat().st_size, "sha256": sha256_file(p)}
    if p.is_dir():
        h, n, size = hashlib.sha256(), 0, 0
        for f in sorted(q for q in p.rglob("*") if q.is_file() and q.name not in SKIP):
            h.update(f"{f.relative_to(p)}\0{sha256_file(f)}\n".encode())
            n, size = n + 1, size + f.stat().st_size
        return out | {"files": n, "size": size, "sha256": h.hexdigest()}
    return out | {"missing": True}


def note_input(path: str | Path) -> None:
    """Record ``path`` as an input of the active run (a no-op outside a recorded run)."""
    p = Path(resolve(path)).absolute()
    if _ACTIVE is not None:
        if _rel(p) not in _ACTIVE.inputs:  # hashed now, as this run read it
            _ACTIVE.inputs[_rel(p)] = describe_input(p)
        return
    log = os.environ.get(CHILD_LOG)
    if log:  # a worker of a recorded run: hash here, while the file is as this worker read it
        line = json.dumps({"path": _rel(p), **describe_input(p)})
        with open(log, "a", encoding="utf-8") as fh:  # one short append per line
            fh.write(line + "\n")


def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True,
                             timeout=30)  # fmt: skip
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def code_state() -> dict:
    """Git commit and status of the code folders, and a digest of their current contents."""
    h, n = hashlib.sha256(), 0
    for d in CODE_DIRS:
        root = PROJECT_ROOT / d
        files = sorted(
            f
            for f in root.rglob("*")
            if f.is_file() and "__pycache__" not in f.parts and f.name != ".DS_Store"
        )
        for f in files:
            h.update(f"{f.relative_to(PROJECT_ROOT)}\0{sha256_file(f)}\n".encode())
            n += 1
    status = _git("status", "--porcelain", "--", *CODE_DIRS)
    return {
        "commit": _git("rev-parse", "HEAD"),
        "describe": _git("describe", "--always", "--dirty"),
        "uncommitted_changes": bool(status),
        "changed_files": len(status.splitlines()),
        "digest": h.hexdigest(),
        "digest_files": n,
        "digest_of": list(CODE_DIRS),
    }


def environment() -> dict:
    libs = {}
    for name in LIBRARIES:
        try:
            libs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return {"python": sys.version.split()[0], "platform": platform.platform(), "libraries": libs}


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


class Run:
    def __init__(self, script: str, argv: list[str]):
        self.id = f"{dt.datetime.now():%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
        self.script, self.argv, self.cwd = script, argv, os.getcwd()
        self.started, self.t0 = _now(), time.time_ns()
        self.code, self.env = code_state(), environment()  # as the run starts
        self.cfg: dict | None = None
        self.config_path: str | None = None
        self.args: dict | None = None
        self.roots: list[Path] = []
        self.inputs: dict[str, dict] = {}
        self.configured = False
        self.child_log = Path(tempfile.gettempdir()) / f"aerialrace_run_{self.id}.jsonl"

    def record(self, status: str, finished: str, duration_s: float) -> dict:
        from aerialrace.shots import config_digest

        if self.child_log.exists():
            for line in self.child_log.read_text(encoding="utf-8").splitlines():
                d = json.loads(line)
                self.inputs.setdefault(d.pop("path"), d)
        return {
            "run_id": self.id,
            "script": self.script,
            "argv": self.argv,
            "args": self.args,
            "cwd": self.cwd,
            "started": self.started,
            "finished": finished,
            "duration_s": round(duration_s, 1),
            "status": status,
            "code": self.code,
            "environment": self.env,
            "config_path": self.config_path,
            "config_digest": config_digest(self.cfg),
            "config": self.cfg,
            "inputs": dict(sorted(self.inputs.items())),
            "output_roots": [_rel(r) for r in self.roots],
        }

    def written(self) -> dict[Path, list[Path]]:
        """Files under the roots modified since the start, by directory."""
        out: dict[Path, list[Path]] = {}
        seen = set()
        for root in self.roots:
            if not root.exists():
                continue
            for dirpath, _, filenames in os.walk(root):
                for f in filenames:
                    p = Path(dirpath) / f
                    if f in SKIP or f.endswith(".tmp") or p in seen:
                        continue
                    try:
                        if os.lstat(p).st_mtime_ns >= self.t0 and p.is_file():
                            seen.add(p)
                            out.setdefault(p.parent, []).append(p)
                    except OSError:
                        continue
        return out

    def finish(self, status: str) -> list[Path]:
        try:
            by_dir = self.written() if self.configured else {}
            if not by_dir:
                return []
            rec = self.record(status, _now(), (time.time_ns() - self.t0) / 1e9)
            return [_merge(d, files, rec) for d, files in sorted(by_dir.items())]
        finally:
            self.child_log.unlink(missing_ok=True)


def _merge(d: Path, files: list[Path], rec: dict) -> Path:
    path = d / NAME
    old: dict = {}
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = {}
    entries = {k: v for k, v in (old.get("files") or {}).items() if (d / k).exists()}
    for f in files:
        entries[f.name] = {"sha256": sha256_file(f), "size": f.stat().st_size, "run": rec["run_id"]}
    runs = dict(old.get("runs") or {}) | {rec["run_id"]: rec}
    used = {v["run"] for v in entries.values()}
    doc = {
        "about": "which run wrote each file here (aerialrace.runinfo, task F-1)",
        "latest_run": rec["run_id"],
        "files": dict(sorted(entries.items())),
        "runs": {k: v for k, v in runs.items() if k in used},
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def _plain(v):
    if isinstance(v, (str, int, float, bool, type(None))):
        return v
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return str(v)


def configure(
    cfg: dict | None = None,
    *,
    roots: list[str | Path] | None = None,
    config_path: str | Path | None = None,
    args: Any = None,
    inputs: tuple[str | Path, ...] | list[str | Path] = (),
) -> None:
    """Settings of the active run: the config, the output roots (default: ``paths.outputs``),
    the parsed arguments and extra inputs. A no-op outside a recorded run."""
    run = _ACTIVE
    if run is None:
        return
    if cfg is not None:
        run.cfg = cfg
    if config_path is not None:
        run.config_path = _rel(Path(resolve(config_path)).absolute())
    if args is not None:
        run.args = {k: _plain(v) for k, v in vars(args).items()}
    if roots is None and cfg is not None and not run.roots:
        roots = [cfg["paths"]["outputs"]]
    for r in roots or ():
        p = Path(resolve(r)).absolute()
        if p not in run.roots:
            run.roots.append(p)
    for p in inputs:
        note_input(p)
    run.configured = bool(run.roots)


def recorded(main):
    """Decorator for a script's ``main``: start a run record, finish it however main ends."""

    @functools.wraps(main)
    def wrapper(*a, **kw):
        global _ACTIVE
        if _ACTIVE is not None:  # nested (a script calling another's main): one record
            return main(*a, **kw)
        run = Run(Path(sys.argv[0]).name or main.__module__, list(sys.argv))
        _ACTIVE = run
        prev = os.environ.get(CHILD_LOG)
        os.environ[CHILD_LOG] = str(run.child_log)
        status = "interrupted"
        try:
            rc = main(*a, **kw)
            status = "ok" if rc in (0, None) else f"exit code {rc}"
            return rc
        except SystemExit as e:
            status = "ok" if e.code in (0, None) else f"exit code {e.code}"
            raise
        except Exception as e:
            status = f"failed: {type(e).__name__}: {e}"
            raise
        finally:
            _ACTIVE = None
            if prev is None:
                os.environ.pop(CHILD_LOG, None)
            else:
                os.environ[CHILD_LOG] = prev
            try:
                written = run.finish(status)
                if written:
                    print(f"run_info.json written in {len(written)} folder(s) (run {run.id})")
            except Exception as e:  # metadata must never hide the run's own result or error
                print(f"warning: run_info.json not written: {type(e).__name__}: {e}")

    return wrapper
