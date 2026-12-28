from __future__ import annotations

import pytest

from mapreader.cli.runlog import RunLog, fingerprint


@pytest.fixture
def log(tmp_path):
    return RunLog(tmp_path / "runs" / "log.jsonl", root=tmp_path)


def test_fingerprint_file(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("x\n1\n")
    first = fingerprint(f)
    assert first == fingerprint(f)
    f.write_text("x\n2\n")
    assert fingerprint(f) != first


def test_fingerprint_folder(tmp_path):
    (tmp_path / "a.png").write_bytes(b"1")
    first = fingerprint(tmp_path)
    (tmp_path / "b.png").write_bytes(b"2")
    assert fingerprint(tmp_path) != first


def test_fingerprint_missing(tmp_path):
    assert fingerprint(tmp_path / "nope") is None


def test_record_ok(log, tmp_path):
    (tmp_path / "maps").mkdir()
    with log.record("patchify", {"size": 100}) as run:
        run.add_input("maps")
        run.add_output(tmp_path / "patches")
    [entry] = log.entries()
    assert entry["step"] == "patchify"
    assert entry["status"] == "ok"
    assert entry["args"] == {"size": 100}
    assert list(entry["inputs"]) == ["maps"]
    assert entry["outputs"] == ["patches"]
    assert entry["finished"] is not None


def test_record_failed(log):
    with pytest.raises(RuntimeError):
        with log.record("train"):
            raise RuntimeError("out of memory")
    [entry] = log.entries()
    assert entry["status"] == "failed"
    assert entry["error"] == "RuntimeError: out of memory"
    assert log.last("train") is None
    assert log.last("train", status=None)[1]["status"] == "failed"


def test_last(log):
    for size in (100, 200):
        with log.record("patchify", {"size": size}):
            pass
    position, entry = log.last("patchify")
    assert position == 1
    assert entry["args"] == {"size": 200}


def test_skips_broken_line(log, capsys):
    with log.record("init"):
        pass
    with open(log.path, "a") as f:
        f.write('{"step": "patch')
    assert len(log.entries()) == 1
    assert "[WARNING]" in capsys.readouterr().out
