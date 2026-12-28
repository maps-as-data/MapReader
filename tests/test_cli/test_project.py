from __future__ import annotations

import pytest

import mapreader.cli
from mapreader.cli.project import CONFIG_NAME, FOLDERS, LAYERS, Project


def test_create(tmp_path):
    project = Project.create(tmp_path / "proj", layer="6inch_2nd_ed")
    assert project.name == "proj"
    assert (project.root / CONFIG_NAME).is_file()
    for folder in FOLDERS:
        assert project.path(folder).is_dir()
    assert project.config["source"]["url"] == LAYERS["6inch_2nd_ed"]
    assert project.config["source"]["zoom"] == 14
    assert project.config["patches"] == {
        "size": 100,
        "unit": "pixel",
        "overlap": 0,
        "skip_blank": False,
    }


def test_create_sheet_index_absolute(tmp_path, monkeypatch):
    (tmp_path / "index.json").write_text("{}")
    monkeypatch.chdir(tmp_path)
    project = Project.create(tmp_path / "proj", sheet_index="index.json")
    assert project.config["source"]["sheet_index"] == str(tmp_path / "index.json")


def test_create_layer_and_url(tmp_path):
    with pytest.raises(ValueError, match="not both"):
        Project.create(
            tmp_path, layer="1inch_2nd_ed", url="https://example.com/{z}/{x}/{y}.png"
        )
    with pytest.raises(ValueError, match="layer"):
        Project.create(tmp_path, layer="10inch")


def test_create_iiif(tmp_path):
    project = Project.create(tmp_path, source="iiif")
    assert project.config["source"] == {"kind": "iiif", "manifests": []}


def test_create_quotes_name(tmp_path):
    project = Project.create(tmp_path, name='rail "space" \\ test')
    assert project.name == 'rail "space" \\ test'


def test_create_twice(tmp_path):
    Project.create(tmp_path)
    with pytest.raises(FileExistsError, match="already exists"):
        Project.create(tmp_path)
    assert Project.create(tmp_path, name="again", force=True).name == "again"


def test_create_bad_source(tmp_path):
    with pytest.raises(ValueError, match="source"):
        Project.create(tmp_path, source="ftp")


def test_find_from_subfolder(tmp_path):
    Project.create(tmp_path)
    project = Project.find(tmp_path / "patches")
    assert project.root == tmp_path.resolve()


def test_open(tmp_path):
    Project.create(tmp_path)
    assert mapreader.cli.open(tmp_path / "maps").root == tmp_path.resolve()


def test_find_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="mapreader init"):
        Project.find(tmp_path)


def test_bad_config(tmp_path):
    (tmp_path / CONFIG_NAME).write_text("[project\n")
    with pytest.raises(ValueError, match="Could not read"):
        Project(tmp_path)


def test_bad_folder(tmp_path):
    with pytest.raises(ValueError, match="folder"):
        Project.create(tmp_path).path("elsewhere")
