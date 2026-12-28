from __future__ import annotations

import os

import pytest

from mapreader.cli import steps


def _states(project):
    return {row["step"]: row["state"] for row in steps.status(project)}


@pytest.fixture
def project(tmp_path):
    return steps.init(tmp_path, name="railspace")


def test_init_logs(project):
    assert project.log.last("init") is not None


def test_status_empty(project):
    assert set(_states(project).values()) == {"not run"}


def test_status_on_disk(project):
    # e.g. maps downloaded in a notebook, not through the CLI
    (project.path("maps") / "map_1.png").write_bytes(b"x")
    (project.path("annotations") / "railspace.csv").write_text(
        "image_id,label\na,no\nb,railspace\n"
    )
    report = {row["step"]: row for row in steps.status(project)}
    assert report["download"]["state"] == "on disk"
    assert report["download"]["count"] == 1
    assert report["annotate"]["count"] == 2


def test_status_done_then_input_changed(project):
    labels = project.path("annotations") / "railspace.csv"
    labels.write_text("image_id,label\na,no\n")
    with project.log.record("train") as run:
        run.add_input(labels)
    assert _states(project)["train"] == "done"

    labels.write_text("image_id,label\na,no\nb,railspace\n")
    report = {row["step"]: row for row in steps.status(project)}
    assert report["train"]["state"] == "stale"
    assert report["train"]["reasons"] == [
        "annotations/railspace.csv changed since this ran"
    ]


def test_status_dependency_reran(project):
    for step in ("download", "patchify", "download"):
        with project.log.record(step):
            pass
    report = {row["step"]: row for row in steps.status(project)}
    assert report["download"]["state"] == "done"
    assert report["patchify"]["state"] == "stale"
    assert report["patchify"]["reasons"] == ["download ran again after this"]


def test_status_stale_passes_down(project):
    for step in ("patchify", "train", "predict"):
        with project.log.record(step) as run:
            if step == "patchify":
                run.add_input("maps")
    (project.path("maps") / "new.png").write_bytes(b"x")
    os.utime(project.path("maps") / "new.png")
    states = _states(project)
    assert states["patchify"] == "stale"
    assert states["train"] == "stale"
    assert states["predict"] == "stale"


def test_status_rerun_without_change(project):
    (project.path("maps") / "map_1.png").write_bytes(b"x")
    for step in ("download", "patchify", "download"):
        with project.log.record(step) as run:
            if step == "patchify":
                run.add_input("maps")
    assert _states(project)["patchify"] == "done"
