from __future__ import annotations

import io
import os
import urllib.error
import urllib.request

import pytest
from PIL import Image
from shapely.geometry import Polygon

from mapreader import Downloader
from mapreader.download.data_structures import Coordinate, GridBoundingBox
from mapreader.download.downloader_utils import get_index_from_coordinate
from mapreader.download.tile_loading import DEFAULT_TEMP_FOLDER

DOWNLOAD_URL = "https://example.com/{z}/{x}/{y}.png"
TILE_SIZE = 8


def _tile_bytes(size: int = TILE_SIZE) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), (255, 0, 0)).save(buf, "PNG")
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, data: bytes):
        self._data = data

    def read(self) -> bytes:
        return self._data


@pytest.fixture
def polygon():
    # small area in London: 2 x 2 tiles at zoom level 14
    return Polygon([(-0.11, 51.5), (-0.11, 51.51), (-0.09, 51.51), (-0.09, 51.5)])


def _grid_bb(polygon, zoom_level=14):
    min_x, min_y, max_x, max_y = polygon.bounds
    start = get_index_from_coordinate(Coordinate(min_y, max_x), zoom_level)
    end = get_index_from_coordinate(Coordinate(max_y, min_x), zoom_level)
    return GridBoundingBox(start, end)


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """Run every test in tmp_path, with no network access.

    Tile downloads and the size estimate both go through
    ``urllib.request.urlopen``, which here returns a small PNG and records
    the URLs requested.
    """
    monkeypatch.chdir(tmp_path)
    requested = []

    def fake_urlopen(request, *args, **kwargs):
        requested.append(request.full_url)
        return _FakeResponse(_tile_bytes())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return requested


# init


def test_init_str():
    downloader = Downloader(DOWNLOAD_URL)
    assert downloader.download_url == [DOWNLOAD_URL]


def test_init_list():
    urls = [DOWNLOAD_URL, "https://example.org/{z}/{x}/{y}.png"]
    downloader = Downloader(urls)
    assert downloader.download_url == urls


def test_init_errors():
    with pytest.raises(ValueError, match="string or list of strings"):
        Downloader(10)


def test_str():
    assert str(Downloader(DOWNLOAD_URL)) == f"[INFO] Downloading from {[DOWNLOAD_URL]}."


# download_map_by_polygon


def test_download_map_by_polygon(polygon, offline, tmp_path):
    grid_bb = _grid_bb(polygon)
    assert grid_bb.covered_cells == 4

    downloader = Downloader(DOWNLOAD_URL)
    downloader.download_map_by_polygon(polygon, path_save="maps")

    map_name = f"map_z14_x{grid_bb.lower_corner.x}-{grid_bb.upper_corner.x}_y{grid_bb.lower_corner.y}-{grid_bb.upper_corner.y}"
    out_path = tmp_path / "maps" / f"{map_name}.png"
    assert out_path.is_file()
    with Image.open(out_path) as img:
        assert img.size == (2 * TILE_SIZE, 2 * TILE_SIZE)

    # one request to estimate size, then one per tile
    assert len(offline) == 1 + grid_bb.covered_cells
    assert all(url.startswith("https://example.com/14/") for url in offline)

    # temporary tile folder is cleaned up
    assert not os.path.exists(DEFAULT_TEMP_FOLDER)


def test_download_map_by_polygon_map_name(polygon, tmp_path):
    downloader = Downloader(DOWNLOAD_URL)
    downloader.download_map_by_polygon(polygon, path_save="maps", map_name="my_map")
    assert (tmp_path / "maps" / "my_map.png").is_file()


def test_download_map_by_polygon_zoom_level(polygon, offline):
    downloader = Downloader(DOWNLOAD_URL)
    downloader.download_map_by_polygon(polygon, zoom_level=10, map_name="z10")
    assert os.path.isfile("maps/z10.png")
    assert all(url.startswith("https://example.com/10/") for url in offline)


def test_download_map_by_polygon_existing(polygon, offline, capsys):
    os.makedirs("maps")
    Image.new("RGB", (1, 1)).save("maps/my_map.png")

    downloader = Downloader(DOWNLOAD_URL)
    downloader.download_map_by_polygon(polygon, map_name="my_map")

    assert "already exists. Skipping download." in capsys.readouterr().out
    assert offline == []
    assert sorted(os.listdir("maps")) == ["my_map.png"]
    with Image.open("maps/my_map.png") as img:
        assert img.size == (1, 1)


def test_download_map_by_polygon_overwrite(polygon):
    os.makedirs("maps")
    Image.new("RGB", (1, 1)).save("maps/my_map.png")

    downloader = Downloader(DOWNLOAD_URL)
    downloader.download_map_by_polygon(polygon, map_name="my_map", overwrite=True)

    assert sorted(os.listdir("maps")) == ["my_map.png"]
    with Image.open("maps/my_map.png") as img:
        assert img.size == (2 * TILE_SIZE, 2 * TILE_SIZE)


def test_download_map_by_polygon_errors():
    downloader = Downloader(DOWNLOAD_URL)
    with pytest.raises(ValueError, match="shapely.geometry.Polygon"):
        downloader.download_map_by_polygon([(0, 0), (0, 1), (1, 1)])


# size estimate and ``force``


@pytest.fixture
def large_tiles(monkeypatch):
    """The first tile (used for the size estimate) is 30MB, so 4 tiles are
    over the 100MB threshold; later tiles are small PNGs so merging works."""
    calls = []

    def fake_urlopen(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            return _FakeResponse(b"0" * 30_000_000)
        return _FakeResponse(_tile_bytes())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)


@pytest.fixture
def unreachable(monkeypatch):
    def fake_urlopen(*args, **kwargs):
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)


def test_download_large_requires_force(polygon, large_tiles):
    downloader = Downloader(DOWNLOAD_URL)
    with pytest.raises(Warning, match="force=True"):
        downloader.download_map_by_polygon(polygon)
    assert not os.path.exists("maps")


def test_download_large_force(polygon, large_tiles, capsys):
    downloader = Downloader(DOWNLOAD_URL)
    downloader.download_map_by_polygon(polygon, map_name="big", force=True)
    out = capsys.readouterr().out
    assert "Estimated total size: 0.12GB" in out
    assert os.path.isfile("maps/big.png")


def test_download_unreachable_requires_force(polygon, unreachable, capsys):
    downloader = Downloader(DOWNLOAD_URL)
    with pytest.raises(Warning, match="force=True"):
        downloader.download_map_by_polygon(polygon)
    assert "Unable to estimate download size" in capsys.readouterr().out


def test_download_unreachable_force(polygon, unreachable, capsys):
    # with ``force=True`` the download goes ahead, but every tile fails, so
    # there is nothing to merge
    downloader = Downloader(DOWNLOAD_URL)
    with pytest.raises(FileNotFoundError, match="missing tiles"):
        downloader.download_map_by_polygon(polygon, map_name="none", force=True)
    out = capsys.readouterr().out
    assert "Unable to estimate download size" in out
    assert "not found" in out
