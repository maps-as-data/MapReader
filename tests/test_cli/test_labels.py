from __future__ import annotations

import pytest

from mapreader.cli import steps

pd = pytest.importorskip("pandas")


@pytest.fixture
def project(tmp_path):
    return steps.init(tmp_path, source="local")


def _write(project, name, rows, source=False):
    df = pd.DataFrame(
        rows, columns=["image_id", "label"] + (["source"] if source else [])
    )
    df.to_csv(project.path("annotations") / name, index=False)


def test_annotation_files(project):
    _write(project, "railspace_#kalle#.csv", [("a", "no")])
    _write(project, "railspace_#katie#.csv", [("b", "no")])
    _write(project, "railspace.csv", [("c", "no")])
    _write(project, "railspace_#kalle#_notes.csv", [("a", "no")])
    _write(project, "buildings_#kalle#.csv", [("a", "no")])
    names = [p.name for p in steps.annotation_files(project, "railspace")]
    assert names == ["railspace.csv", "railspace_#kalle#.csv", "railspace_#katie#.csv"]


def test_load_labels_merges_annotators(project, capsys):
    _write(
        project, "railspace_#kalle#.csv", [("a", "no"), ("b", "railspace"), ("c", "no")]
    )
    _write(
        project, "railspace_#katie#.csv", [("a", "no"), ("b", "no"), ("d", "railspace")]
    )
    labels = steps.load_labels(project, "railspace")
    assert labels["label"].to_dict() == {"a": "no", "c": "no", "d": "railspace"}
    assert "1 patch(es) the annotators labelled differently" in capsys.readouterr().out


def test_load_labels_accepted(project):
    _write(
        project,
        "railspace_#kalle#.csv",
        [
            ("a", "no", "human"),
            ("b", "no", "accepted"),
            ("c", "railspace", "human_blind"),
        ],
        source=True,
    )
    assert list(steps.load_labels(project, "railspace").index) == ["a", "c"]
    assert len(steps.load_labels(project, "railspace", include_accepted=True)) == 3


def test_load_labels_none(project):
    with pytest.raises(ValueError, match="No labels"):
        steps.load_labels(project, "railspace")


def test_bad_task_name(project):
    with pytest.raises(ValueError, match="task name"):
        steps.annotation_files(project, "rail/space")


def test_labels_map_follows_config(project):
    with open(project.config_path, "a") as f:
        f.write('\n[tasks.railspace]\nlabels = ["railspace", "no"]\n')
    project.reload()
    labels = pd.DataFrame({"label": ["no", "railspace", "other"]})
    assert steps._labels_map(project, "railspace", labels) == {
        0: "railspace",
        1: "no",
        2: "other",
    }
