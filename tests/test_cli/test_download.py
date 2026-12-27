from __future__ import annotations

import os
import urllib.error
import urllib.request

import pytest
from PIL import Image

from mapreader.cli import steps
from mapreader.download.tile_loading import TileDownloader
from mapreader.download.tile_merging import TileMerger

URL = "https://mapseries-tilesets.s3.amazonaws.com/1inch_2nd_ed/{z}/{x}/{y}.png"


@pytest.fixture
def mock_tiles(monkeypatch):
    # As in MapReader's own tests: no tiles are fetched, each sheet is a blank image.
    def mock_download_tiles(self, *args, **kwargs):
        os.makedirs(self.temp_folder, exist_ok=True)

    def mock_merge(self, *args, **kwargs):
        os.makedirs(self.output_folder, exist_ok=True)
        file_name = kwargs["file_name"] or self._get_output_name(kwargs["grid_bb"])
        out_path = f"{self.output_folder}{file_name}.{self.img_output_format[0]}"
        Image.new("RGB", (250, 200), "white").save(out_path, self.img_output_format[1])
        return out_path, True

    def no_network(*args, **kwargs):
        raise urllib.error.URLError("no network in tests")

    monkeypatch.setattr(TileDownloader, "download_tiles", mock_download_tiles)
    monkeypatch.setattr(TileMerger, "merge", mock_merge)
    monkeypatch.setattr(urllib.request, "urlopen", no_network)


@pytest.fixture
def project(tmp_path, sample_dir):
    return steps.init(
        tmp_path / "proj", url=URL, sheet_index=str(sample_dir / "test_json.json")
    )


def test_download_wfs_ids(project, mock_tiles, tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    count = steps.download(project, wfs_ids=[16320, 16321], force=True)
    assert count == 2
    assert (project.path("maps") / "metadata.csv").is_file()
    _, entry = project.log.last("download")
    assert entry["args"]["wfs_ids"] == [16320, 16321]
    assert entry["args"]["zoom"] == 14
    # MapReader's tile cache goes in the project, not the working directory
    assert list(elsewhere.iterdir()) == []


def test_download_combines_queries(project, mock_tiles):
    count = steps.download(
        project,
        point=(-0.99, 53.43),
        search="Westminster",
        columns=["PARISH"],
        force=True,
    )
    assert count == 2


def test_download_skips_existing(project, mock_tiles, capsys):
    steps.download(project, wfs_ids=[16320], force=True)
    steps.download(project, wfs_ids=[16320], force=True)
    assert "already exists. Skipping download" in capsys.readouterr().out
    assert len(list(project.path("maps").glob("*.png"))) == 1


def test_download_dry_run(project, mock_tiles):
    assert steps.download(project, wfs_ids=[16320, 16321], dry_run=True) == 2
    assert list(project.path("maps").glob("*.png")) == []
    assert project.log.last("download") is None


def test_download_needs_confirmation(project, mock_tiles):
    # Without network the size can't be estimated, so MapReader asks for force.
    with pytest.raises(Warning):
        steps.download(project, wfs_ids=[16320])
    assert project.log.last("download", status="failed") is not None


def test_download_no_query(project):
    with pytest.raises(ValueError, match="Say which sheets"):
        steps.download(project)


def test_download_no_match(project, mock_tiles):
    with pytest.raises(ValueError, match="No sheets match"):
        steps.download(project, search="Atlantis")


def test_download_polygon_file(project, mock_tiles, tmp_path):
    import geopandas as gpd
    from shapely.geometry import box

    shape = tmp_path / "area.geojson"
    gpd.GeoDataFrame(geometry=[box(-1.0, 53.4, -0.9, 53.5)], crs="EPSG:4326").to_file(
        shape
    )
    assert steps.download(project, polygon=shape, intersects=True, dry_run=True) >= 1


def test_download_local_project(tmp_path):
    project = steps.init(tmp_path, source="local")
    with pytest.raises(ValueError, match="nothing to download"):
        steps.download(project, all_sheets=True)


def test_download_missing_sheet_index(tmp_path):
    project = steps.init(tmp_path, url=URL)
    with pytest.raises(ValueError, match="Sheet index not found"):
        steps.download(project, all_sheets=True)
