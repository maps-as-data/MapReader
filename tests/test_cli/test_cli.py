from __future__ import annotations

import json
import subprocess
import sys
from importlib.metadata import version

from click.testing import CliRunner

from mapreader.cli.commands import main


def test_version():
    result = CliRunner().invoke(main, ["--version"])
    assert result.exit_code == 0
    assert version("mapreader") in result.output


def test_init_and_status(tmp_path):
    runner = CliRunner()
    result = runner.invoke(
        main, ["init", str(tmp_path / "proj"), "--layer", "6inch_2nd_ed"]
    )
    assert result.exit_code == 0, result.output
    assert "[INFO] Made project 'proj'" in result.output

    result = runner.invoke(main, ["-C", str(tmp_path / "proj" / "maps"), "status"])
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[0].startswith("proj")
    assert "download" in result.output and "not run" in result.output


def test_status_json(tmp_path):
    runner = CliRunner()
    runner.invoke(main, ["init", str(tmp_path)])
    result = runner.invoke(main, ["-C", str(tmp_path), "status", "--json"])
    data = json.loads(result.output)
    assert data["project"] == tmp_path.name
    assert [row["step"] for row in data["steps"]][:2] == ["download", "patchify"]


def test_init_twice_fails(tmp_path):
    runner = CliRunner()
    runner.invoke(main, ["init", str(tmp_path)])
    result = runner.invoke(main, ["init", str(tmp_path)])
    assert result.exit_code == 1
    assert "already exists" in result.output


def test_status_outside_project(tmp_path):
    result = CliRunner().invoke(main, ["-C", str(tmp_path), "status"])
    assert result.exit_code == 1
    assert "mapreader init" in result.output


def test_imports_nothing_heavy():
    # Commands import what they need (torch, geopandas, ...) when they run, so
    # loading the CLI adds nothing beyond itself, click and the standard library.
    code = (
        "import json, sys, mapreader; before = set(sys.modules); import mapreader.cli.commands; "
        "print(json.dumps(sorted(m.split('.')[0] for m in set(sys.modules) - before)))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    new = set(json.loads(out.stdout.strip().splitlines()[-1]))
    allowed = {"mapreader", "click", "tomli", *sys.stdlib_module_names}
    assert new <= allowed, new - allowed
