"""Run metadata (task F-1): run_info.json in every folder a run writes, one record per run."""

import json
import multiprocessing as mp
import time

import pytest

from aerialrace import runinfo
from aerialrace.config import load_config


def _info(d):
    return json.loads((d / runinfo.NAME).read_text(encoding="utf-8"))


def _worker_reads(path: str) -> None:
    runinfo.note_input(path)


def _script(tmp_path, write, rc=0, configure=True, inputs=()):
    """A recorded main that writes files (relative path -> text) under tmp_path/out."""

    @runinfo.recorded
    def main():
        if configure:
            cfg = load_config() | {"paths": {"outputs": str(tmp_path / "out")}}
            runinfo.configure(cfg, inputs=inputs)
        for rel, text in write.items():
            p = tmp_path / "out" / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        return rc

    return main


def test_every_written_folder_gets_the_run_record(tmp_path):
    src = tmp_path / "input.csv"
    src.write_text("a,b\n1,2\n")
    main = _script(tmp_path, {"table.csv": "x", "shot/metrics.csv": "y"}, inputs=[src])
    assert main() == 0
    top, sub = _info(tmp_path / "out"), _info(tmp_path / "out" / "shot")
    assert set(top["files"]) == {"table.csv"} and set(sub["files"]) == {"metrics.csv"}
    run = top["runs"][top["latest_run"]]
    assert run == sub["runs"][sub["latest_run"]]  # the same record in both folders
    assert run["status"] == "ok" and run["argv"] and run["started"] <= run["finished"]
    assert len(run["code"]["digest"]) == 64 and "commit" in run["code"]
    assert run["config"]["paths"]["outputs"] == str(tmp_path / "out")
    assert run["config_digest"] and "environment" in run
    entry = run["inputs"][str(src)]
    assert entry["size"] == src.stat().st_size and len(entry["sha256"]) == 64
    assert any(k.endswith("configs/default.yaml") for k in run["inputs"])  # load_config noted it
    assert top["files"]["table.csv"]["sha256"] == runinfo.sha256_file(tmp_path / "out/table.csv")


def test_a_partial_rerun_keeps_the_older_files_record(tmp_path):
    _script(tmp_path, {"a.csv": "1", "b.csv": "2"})()
    first = _info(tmp_path / "out")["latest_run"]
    time.sleep(0.01)
    _script(tmp_path, {"b.csv": "3"})()  # rewrites only b.csv
    doc = _info(tmp_path / "out")
    second = doc["latest_run"]
    assert second != first and doc["files"]["a.csv"]["run"] == first
    assert doc["files"]["b.csv"]["run"] == second and set(doc["runs"]) == {first, second}
    time.sleep(0.01)
    _script(tmp_path, {"a.csv": "4", "b.csv": "5"})()  # the first run owns nothing any more
    assert set(_info(tmp_path / "out")["runs"]) == {_info(tmp_path / "out")["latest_run"]}


def test_failures_and_exit_codes_are_recorded(tmp_path):
    assert _script(tmp_path, {"a.csv": "1"}, rc=2)() == 2
    doc = _info(tmp_path / "out")
    assert doc["runs"][doc["latest_run"]]["status"] == "exit code 2"

    @runinfo.recorded
    def broken():
        runinfo.configure(roots=[tmp_path / "broken"])
        (tmp_path / "broken").mkdir()
        (tmp_path / "broken" / "partial.csv").write_text("x")
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError, match="disk full"):  # the run's own error still surfaces
        broken()
    doc = _info(tmp_path / "broken")
    assert doc["runs"][doc["latest_run"]]["status"] == "failed: RuntimeError: disk full"


def test_nothing_is_written_without_settings_or_outside_a_run(tmp_path):
    _script(tmp_path, {"a.csv": "1"}, configure=False)()
    assert not (tmp_path / "out" / runinfo.NAME).exists()
    runinfo.configure(roots=[tmp_path])  # no active run: a no-op
    runinfo.note_input(tmp_path / "a.csv")


def test_inputs_read_by_worker_processes_are_recorded(tmp_path):
    src = tmp_path / "front_end.npz"
    src.write_bytes(b"cached")

    @runinfo.recorded
    def main():
        runinfo.configure(roots=[tmp_path / "out"])
        with mp.get_context("spawn").Pool(1) as pool:
            pool.map(_worker_reads, [str(src)])
        (tmp_path / "out").mkdir()
        (tmp_path / "out" / "r.csv").write_text("x")

    main()
    doc = _info(tmp_path / "out")
    inputs = doc["runs"][doc["latest_run"]]["inputs"]
    assert inputs[str(src)]["sha256"] == runinfo.sha256_file(src)
