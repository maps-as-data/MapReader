from __future__ import annotations

import errno
import io
import json
import os
from pathlib import Path

import pandas as pd
import piffle.load_iiif
import pytest
import rasterio
from piffle.iiif_dataclasses.presentation2 import Annotation2, IIIFPresentation2
from piffle.iiif_dataclasses.presentation3 import Annotation3, IIIFPresentation3
from piffle.load_iiif import UnknownClassError, load_iiif_presentation
from piffle.utils import format_manifest
from PIL import Image

from mapreader import IIIFDownloader
from mapreader.download.iiif_downloader import (
    DEFAULT_TILE_SIZE,
    get_image_api_version,
    get_image_id,
    get_tile_size,
    parse_svg_points,
)


@pytest.fixture(scope="function")
def mock_get_manifest(monkeypatch, sample_dir):
    def mock_get_manifest(url):
        url = sample_dir / url
        with open(url) as f:
            return json.load(f, object_hook=format_manifest)

    monkeypatch.setattr(piffle.load_iiif, "get_manifest", mock_get_manifest)


@pytest.fixture(scope="function")
def mock_download_image(monkeypatch):
    def mock_download_image(self, *args, **kwargs):
        return Image.new("RGB", (10, 10), color=1)

    monkeypatch.setattr(IIIFDownloader, "download_image", mock_download_image)


@pytest.fixture
def sample_dir():
    return Path(__file__).resolve().parent.parent / "sample_files" / "iiif_sample_files"


@pytest.fixture
def downloader_str(mock_get_manifest):
    files = ["annotationpage3.json", "annotation3.json", "manifest2.json"]
    versions = [3, 3, 2]
    uris = ["https://annotations.allmaps.org/manifests/a0d6d3379cfd9f0a", None, None]
    return IIIFDownloader(files, iiif_versions=versions, iiif_uris=uris)


@pytest.fixture
def downloader_obj(mock_get_manifest):
    files = ["annotationpage3.json", "annotation3.json", "manifest2.json"]
    versions = [3, 3, 2]
    uris = ["https://annotations.allmaps.org/manifests/a0d6d3379cfd9f0a", None, None]
    files = [
        load_iiif_presentation(file, version) for file, version in zip(files, versions)
    ]
    return IIIFDownloader(files, iiif_uris=uris)


def test_init_str(mock_get_manifest):
    downloader = IIIFDownloader("annotation3.json", 3)
    assert isinstance(downloader, IIIFDownloader)
    assert isinstance(downloader.iiif, list)


def test_init_iiif3(mock_get_manifest):
    iiif3 = load_iiif_presentation("annotation3.json", 3)
    downloader = IIIFDownloader(iiif3)
    assert isinstance(downloader, IIIFDownloader)
    assert isinstance(downloader.iiif, list)
    assert isinstance(downloader.iiif[0], IIIFPresentation3)


def test_init_iiif2(mock_get_manifest):
    iiif2 = load_iiif_presentation("manifest2.json", 2)
    downloader = IIIFDownloader(iiif2)
    assert isinstance(downloader, IIIFDownloader)
    assert isinstance(downloader.iiif, list)
    assert isinstance(downloader.iiif[0], IIIFPresentation2)


def test_init_list(mock_get_manifest):
    downloader = IIIFDownloader(
        ["annotation3.json", "manifest2.json"],
        iiif_versions=[3, 2],
    )
    assert isinstance(downloader, IIIFDownloader)
    assert isinstance(downloader.iiif, list)


def test_init_mismatched_length_value_error(mock_get_manifest):
    with pytest.raises(ValueError, match="must match length"):
        IIIFDownloader(["annotation3.json", "manifest2.json"], iiif_versions=[3])

    with pytest.raises(ValueError, match="must match length"):
        IIIFDownloader(
            ["annotation3.json", "manifest2.json"],
            iiif_versions=[3, 2],
            iiif_uris=["https://test.com"],
        )


def test_iiif_uris(mock_get_manifest):
    downloader = IIIFDownloader(
        "annotationpage3.json",
        iiif_versions=3,
        iiif_uris="https://annotations.allmaps.org/manifests/a0d6d3379cfd9f0a",
    )
    assert isinstance(downloader, IIIFDownloader)
    assert downloader.iiif[0].id is None


def test_missing_id(mock_get_manifest):
    iiif_downloader = IIIFDownloader("annotationpage3.json", 3)
    assert isinstance(iiif_downloader, IIIFDownloader)  # we want it to load fine


def test_save_georeferenced_maps(tmp_path, mock_get_manifest, mock_download_image):
    files = ["annotationpage3.json", "annotation3.json"]
    versions = [3, 3]
    downloader = IIIFDownloader(
        files,
        iiif_versions=versions,
        iiif_uris=["https://annotations.allmaps.org/manifests/a0d6d3379cfd9f0a", None],
    )
    downloader.save_georeferenced_maps(
        path_save=tmp_path,
    )
    assert os.path.exists(tmp_path / "metadata.csv")
    files = [
        "5cf13f6681d355e3_masked.tif",
        "5cf13f6681d355e3.tif",
        "bb4029969eeff948.tif",
        "bb4029969eeff948_masked.tif",
    ]
    assert all([file in os.listdir(tmp_path) for file in files])
    for file in files:
        with rasterio.open(tmp_path / file) as src:
            assert src.crs.to_epsg() == 4326
    metadata = pd.read_csv(tmp_path / "metadata.csv")
    assert "iiif_image_id" in metadata.columns
    assert set(metadata["iiif_image_id"]) == {
        "https://dlc.services/iiif-img/7/4/26174d19-1d4f-4dcb-9920-4c1692c18fe0",
        "https://dlc.services/iiif-img/7/4/e76da87d-0c22-4e59-b161-4119b1d87deb",
    }


def test_save_georeferenced_map_from_str(
    tmp_path, mock_get_manifest, mock_download_image
):
    downloader = IIIFDownloader(
        [],
    )
    downloader.save_georeferenced_map(
        "annotationpage3.json",
        path_save=tmp_path,
        iiif_uri="https://annotations.allmaps.org/manifests/a0d6d3379cfd9f0a",
    )
    assert os.path.exists(tmp_path / "metadata.csv")
    files = [
        "5cf13f6681d355e3_masked.tif",
        "5cf13f6681d355e3.tif",
        "bb4029969eeff948.tif",
        "bb4029969eeff948_masked.tif",
    ]
    assert all([file in os.listdir(tmp_path) for file in files])
    for file in files:
        with rasterio.open(tmp_path / file) as src:
            assert src.crs.to_epsg() == 4326
    metadata = pd.read_csv(tmp_path / "metadata.csv")
    assert "iiif_image_id" in metadata.columns
    assert set(metadata["iiif_image_id"]) == {
        "https://dlc.services/iiif-img/7/4/26174d19-1d4f-4dcb-9920-4c1692c18fe0",
        "https://dlc.services/iiif-img/7/4/e76da87d-0c22-4e59-b161-4119b1d87deb",
    }


# def test_save_georeferenced_map_value_error(
#     tmp_path, mock_get_manifest, mock_download_image
# ):
#     downloader = IIIFDownloader(
#         [],
#     )
#     with pytest.raises(ValueError, match="missing an 'id' field"):
#         downloader.save_georeferenced_map(
#             "annotationpage3_missing_id.json",
#             path_save=tmp_path,
#         )


def test_save_maps(tmp_path, mock_download_image, mock_get_manifest):
    files = ["annotationpage3.json", "annotation3.json", "manifest2.json"]
    versions = [3, 3, 2]
    downloader = IIIFDownloader(
        files,
        iiif_versions=versions,
        iiif_uris=[
            "https://annotations.allmaps.org/manifests/a0d6d3379cfd9f0a",
            None,
            None,
        ],
    )
    downloader.save_maps(
        path_save=tmp_path,
    )
    assert os.path.exists(tmp_path / "metadata.csv")
    files = [
        "5cf13f6681d355e3.png",
        "5cf13f6681d355e3_masked.png",
        "g3974am.g3974am_g000031927.seq-1..png",
        "bb4029969eeff948_masked.png",
        "g3974am.g3974am_g000031927.seq-2..png",
        "bb4029969eeff948.png",
    ]
    assert all([file in os.listdir(tmp_path) for file in files])
    metadata = pd.read_csv(tmp_path / "metadata.csv")
    assert "iiif_image_id" in metadata.columns
    assert set(metadata["iiif_image_id"]) == {
        "https://dlc.services/iiif-img/7/4/26174d19-1d4f-4dcb-9920-4c1692c18fe0",
        "https://dlc.services/iiif-img/7/4/e76da87d-0c22-4e59-b161-4119b1d87deb",
        "https://tile.loc.gov/image-services/iiif/service:gmd:gmd397m:g3974m:g3974am:g3974am_g000031927:00003_1927-0001",
        "https://tile.loc.gov/image-services/iiif/service:gmd:gmd397m:g3974m:g3974am:g3974am_g000031927:00003_1927-0002",
    }


def test_save_maps_multi_canvas_manifest(
    tmp_path, mock_download_image, mock_get_manifest
):
    # manifest2.json is a Library of Congress Sanborn manifest with two sheets
    # (canvases): MapReader should save one png and one metadata row per canvas.
    downloader = IIIFDownloader("manifest2.json", iiif_versions=2)
    downloader.save_maps(path_save=tmp_path)

    pngs = sorted(f for f in os.listdir(tmp_path) if f.endswith(".png"))
    assert pngs == [
        "g3974am.g3974am_g000031927.seq-1..png",
        "g3974am.g3974am_g000031927.seq-2..png",
    ]
    metadata = pd.read_csv(tmp_path / "metadata.csv", index_col=0)
    assert list(metadata.columns) == ["filename", "iiif_uri", "iiif_image_id"]
    assert len(metadata) == 2
    assert set(metadata["iiif_uri"]) == {
        "https://www.loc.gov/item/sanborn00003_001/manifest.json"
    }
    # filename column has no file extension
    assert list(metadata["filename"]) == [
        "g3974am.g3974am_g000031927.seq-1.",
        "g3974am.g3974am_g000031927.seq-2.",
    ]
    assert list(metadata["iiif_image_id"]) == [
        "https://tile.loc.gov/image-services/iiif/service:gmd:gmd397m:g3974m:g3974am:g3974am_g000031927:00003_1927-0001",
        "https://tile.loc.gov/image-services/iiif/service:gmd:gmd397m:g3974m:g3974am:g3974am_g000031927:00003_1927-0002",
    ]


def test_save_maps_subset_of_canvases(tmp_path, mock_download_image, mock_get_manifest):
    # Keep only some sheets by trimming the canvases before downloading
    manifest = load_iiif_presentation("manifest2.json", 2)
    canvases = manifest.sequences[0].canvases
    manifest.sequences[0].canvases = [c for c in canvases if c.label == "Page 2"]

    downloader = IIIFDownloader(manifest)
    downloader.save_maps(path_save=tmp_path)

    pngs = [f for f in os.listdir(tmp_path) if f.endswith(".png")]
    assert pngs == ["g3974am.g3974am_g000031927.seq-2..png"]
    metadata = pd.read_csv(tmp_path / "metadata.csv", index_col=0)
    assert len(metadata) == 1


def test_save_map_from_str(tmp_path, mock_download_image, mock_get_manifest):
    downloader = IIIFDownloader(
        [],
    )
    downloader.save_map(
        "annotationpage3.json",
        path_save=tmp_path,
        iiif_uri="https://annotations.allmaps.org/manifests/a0d6d3379cfd9f0a",
    )
    assert os.path.exists(tmp_path / "metadata.csv")
    files = [
        "5cf13f6681d355e3.png",
        "5cf13f6681d355e3_masked.png",
        "bb4029969eeff948_masked.png",
        "bb4029969eeff948.png",
    ]
    assert all([file in os.listdir(tmp_path) for file in files])

    downloader.save_map(
        "manifest2.json",
        iiif_version=2,
        path_save=tmp_path,
    )
    assert os.path.exists(tmp_path / "metadata.csv")
    files = [
        "g3974am.g3974am_g000031927.seq-1..png",
        "g3974am.g3974am_g000031927.seq-2..png",
    ]
    assert all([file in os.listdir(tmp_path) for file in files])


# def test_save_map_value_error(tmp_path, mock_download_image, mock_get_manifest):
#     downloader = IIIFDownloader(
#         [],
#     )
#     with pytest.raises(ValueError, match="missing an 'id' field"):
#         downloader.save_map(
#             "annotationpage3_missing_id.json",
#             path_save=tmp_path,
#         )


def test_save_map_unknown_class_error(tmp_path, mock_download_image, mock_get_manifest):
    downloader = IIIFDownloader(
        [],
    )
    with pytest.raises(UnknownClassError):
        downloader.save_map(
            "annotationpage3.json",
            iiif_version=2,
            path_save=tmp_path,
        )


# --- download_image: tile URLs use the size keyword of the image service's version ---

IMAGE_URL = "https://example.org/iiif/image"

INFO_JSON_V3 = {
    "@context": "http://iiif.io/api/image/3/context.json",
    "id": IMAGE_URL,
    "type": "ImageService3",
    "protocol": "http://iiif.io/api/image",
    "profile": "level1",
    "width": 20,
    "height": 10,
    "tiles": [{"width": 10, "scaleFactors": [1]}],
}

INFO_JSON_V2 = {
    "@context": "http://iiif.io/api/image/2/context.json",
    "@id": IMAGE_URL,
    "protocol": "http://iiif.io/api/image",
    "profile": ["http://iiif.io/api/image/2/level1.json"],
    "width": 20,
    "height": 10,
    "tiles": [{"width": 10, "scaleFactors": [1]}],
}


def image_annotation(source=IMAGE_URL):
    return Annotation3(id="a", type="Annotation", target={"source": source})


@pytest.fixture
def mock_image_requests(monkeypatch):
    """Serve `info_json` for the image service and record every tile request."""
    import mapreader.download.iiif_downloader as iiif_downloader_module

    state = {"info_json": None, "tile_urls": []}

    def mock_get_manifest(url):
        assert url == f"{IMAGE_URL}/info.json"
        return json.loads(json.dumps(state["info_json"]), object_hook=format_manifest)

    class FakeResponse:
        def __init__(self, content):
            self.content = content

        def raise_for_status(self):
            pass

    def mock_requests_get(url, *args, **kwargs):
        state["tile_urls"].append(url)
        # Serve a tile of exactly the requested region size, like a real server
        region = url.removeprefix(f"{IMAGE_URL}/").split("/")[0]
        x, y, w, h = (int(v) for v in region.split(","))
        assert x >= 0 and y >= 0 and w > 0 and h > 0, f"invalid region {region}"
        tile = io.BytesIO()
        Image.new("RGB", (w, h), color=(200, 100, 50)).save(tile, format="PNG")
        return FakeResponse(tile.getvalue())

    def mock_load_manifest(path):
        # What opening a URL as a local file does on Windows (#711)
        raise OSError(errno.EINVAL, "Invalid argument", path)

    monkeypatch.setattr(piffle.load_iiif, "load_manifest", mock_load_manifest)
    monkeypatch.setattr(iiif_downloader_module, "get_manifest", mock_get_manifest)
    monkeypatch.setattr(iiif_downloader_module.requests, "get", mock_requests_get)
    return state


@pytest.mark.parametrize(
    "info_json,iiif_version,size",
    [
        (INFO_JSON_V3, 3, "max"),
        (INFO_JSON_V2, 2, "full"),
        # the version passed in is only a fallback: the image service decides
        (INFO_JSON_V2, 3, "full"),
        (INFO_JSON_V3, 2, "max"),
    ],
)
def test_download_image_size_keyword(
    mock_image_requests, info_json, iiif_version, size
):
    mock_image_requests["info_json"] = info_json
    downloader = IIIFDownloader([])
    image = downloader.download_image(iiif_version, image_annotation())

    assert image.size == (20, 10)
    urls = mock_image_requests["tile_urls"]
    assert urls
    assert all(url.startswith(f"{IMAGE_URL}/") for url in urls)
    assert all(url.endswith(f"/{size}/0/default.jpg") for url in urls)
    assert f"{IMAGE_URL}/0,0,10,10/{size}/0/default.jpg" in urls


@pytest.mark.parametrize(
    "info,expected",
    [
        ({"context": "http://iiif.io/api/image/3/context.json"}, 3),
        ({"context": "http://iiif.io/api/image/2/context.json"}, 2),
        (
            {
                "context": [
                    "http://example.org/extension/context.json",
                    "http://iiif.io/api/image/3/context.json",
                ]
            },
            3,
        ),
        ({"type": "ImageService3"}, 3),
        ({"type": "ImageService2"}, 2),
        ({"profile": ["http://iiif.io/api/image/2/level2.json", {}]}, 2),
        ({"@context": "http://iiif.io/api/image/2/context.json"}, 2),
    ],
)
def test_get_image_api_version(info, expected):
    assert get_image_api_version(info) == expected


def test_get_image_api_version_default():
    assert get_image_api_version({}, default="2") == 2
    assert get_image_api_version({}, default=3) == 3
    with pytest.raises(ValueError, match="IIIF Image API version"):
        get_image_api_version({})
    with pytest.raises(ValueError, match="IIIF Image API version"):
        get_image_api_version({}, default="infer")


def _regions(urls):
    return [url.removeprefix(f"{IMAGE_URL}/").split("/")[0] for url in urls]


@pytest.mark.parametrize(
    "width,height,tiles,expected_regions",
    [
        # smaller than one tile in both directions (#704)
        (300, 200, [{"width": 512}], ["0,0,300,200"]),
        # narrower than one tile, taller than one tile
        (300, 700, [{"width": 512}], ["0,0,300,512", "0,512,300,188"]),
        # non-square tiles, edge tiles cut down to fit
        (
            25,
            15,
            [{"width": 10, "height": 8}],
            [
                "0,0,10,8",
                "0,8,10,7",
                "10,0,10,8",
                "10,8,10,7",
                "20,0,5,8",
                "20,8,5,7",
            ],
        ),
        # exact multiple of the tile size: no duplicate edge tiles
        (20, 10, [{"width": 10}], ["0,0,10,10", "10,0,10,10"]),
    ],
)
def test_download_image_tile_regions(
    mock_image_requests, width, height, tiles, expected_regions
):
    mock_image_requests["info_json"] = {
        **INFO_JSON_V3,
        "width": width,
        "height": height,
        "tiles": tiles,
    }
    image = IIIFDownloader([]).download_image(3, image_annotation())

    assert _regions(mock_image_requests["tile_urls"]) == expected_regions
    assert image.size == (width, height)
    # every pixel was covered by a tile (nothing left black)
    assert image.getextrema() == ((200, 200), (100, 100), (50, 50))


@pytest.mark.parametrize("tiles", [None, []])
def test_download_image_no_tiles(mock_image_requests, tiles):
    # #705: `tiles` is optional in info.json
    info_json = {**INFO_JSON_V3, "width": 1500, "height": 600}
    if tiles is None:
        info_json.pop("tiles")
    else:
        info_json["tiles"] = tiles
    mock_image_requests["info_json"] = info_json

    image = IIIFDownloader([]).download_image(3, image_annotation())

    assert image.size == (1500, 600)
    assert _regions(mock_image_requests["tile_urls"]) == [
        f"0,0,{DEFAULT_TILE_SIZE},600",
        f"{DEFAULT_TILE_SIZE},0,{1500 - DEFAULT_TILE_SIZE},600",
    ]


class FakeImageInfo:
    def __init__(self, tiles=None, maxWidth=None, maxHeight=None, maxArea=None):
        self.tiles = tiles
        self.maxWidth = maxWidth
        self.maxHeight = maxHeight
        self.maxArea = maxArea


@pytest.mark.parametrize(
    "info,expected",
    [
        (FakeImageInfo(tiles=[{"width": 256}]), (256, 256)),
        (FakeImageInfo(tiles=[{"width": 256, "height": 128}]), (256, 128)),
        (FakeImageInfo(), (DEFAULT_TILE_SIZE, DEFAULT_TILE_SIZE)),
        (FakeImageInfo(tiles=[]), (DEFAULT_TILE_SIZE, DEFAULT_TILE_SIZE)),
        # maxWidth alone also limits the height (IIIF spec)
        (FakeImageInfo(maxWidth=400), (400, 400)),
        (FakeImageInfo(maxWidth=400, maxHeight=2000), (400, DEFAULT_TILE_SIZE)),
        (FakeImageInfo(maxHeight=300), (DEFAULT_TILE_SIZE, 300)),
        (FakeImageInfo(maxArea=250_000), (500, 500)),
        # listed tiles win over the default
        (FakeImageInfo(tiles=[{"width": 512}], maxWidth=400), (512, 512)),
    ],
)
def test_get_tile_size(info, expected):
    assert get_tile_size(info) == expected


# --- valid IIIF that servers and manifests are allowed to use ---


@pytest.mark.parametrize("suffix", ["", "/", "/info.json"])
def test_download_image_requests_info_json(mock_image_requests, suffix):
    # #706: the fixture only answers at {id}/info.json
    mock_image_requests["info_json"] = INFO_JSON_V3
    annot = image_annotation({"id": IMAGE_URL + suffix, "type": "ImageService3"})
    image = IIIFDownloader([]).download_image(3, annot)

    assert image.size == (20, 10)
    assert _regions(mock_image_requests["tile_urls"]) == ["0,0,10,10", "10,0,10,10"]


@pytest.mark.parametrize("version", [3, "infer"])
def test_init_url_windows(monkeypatch, sample_dir, version):
    # #711: on Windows, opening a URL as a file raises OSError
    import mapreader.download.iiif_downloader as iiif_downloader_module

    def mock_load_manifest(path):
        raise OSError(errno.EINVAL, "Invalid argument", path)

    def mock_get_manifest(url):
        with open(sample_dir / url.split("/")[-1]) as f:
            return json.load(f, object_hook=format_manifest)

    monkeypatch.setattr(piffle.load_iiif, "load_manifest", mock_load_manifest)
    monkeypatch.setattr(iiif_downloader_module, "get_manifest", mock_get_manifest)

    downloader = IIIFDownloader("https://example.org/annotation3.json", version)
    assert isinstance(downloader.iiif[0], IIIFPresentation3)

    with pytest.raises(UnknownClassError):
        IIIFDownloader("https://example.org/annotation3.json", 2)
    with pytest.raises(ValueError, match="not supported"):
        IIIFDownloader("https://example.org/annotation3.json", 4)


SERVICE_V2 = {"id": "https://example.org/v2", "type": "ImageService2"}
SERVICE_V3 = {"id": "https://example.org/v3", "type": "ImageService3"}
SERVICE_AUTH = {"id": "https://example.org/auth", "type": "AuthCookieService1"}
CANVAS = "https://example.org/canvas/1"


@pytest.mark.parametrize(
    "service,expected",
    [
        (SERVICE_V2, "https://example.org/v2"),
        ([SERVICE_V2], "https://example.org/v2"),
        ([SERVICE_V2, SERVICE_V3], "https://example.org/v3"),
        ([SERVICE_AUTH, SERVICE_V2], "https://example.org/v2"),
    ],
)
def test_get_image_id_service(service, expected):
    # #708: `service` can be a list
    annot2 = Annotation2(id="a", type="oa:Annotation", resource={"service": service})
    assert get_image_id(annot2) == expected

    # #707: painting annotations target a canvas, so the image is in the body
    body = {"id": "https://example.org/v3/full/max/0/default.jpg", "service": service}
    for target in [
        CANVAS,
        {"type": "SpecificResource", "source": CANVAS},
        {"type": "SpecificResource", "source": {"id": CANVAS, "type": "Canvas"}},
    ]:
        annot3 = Annotation3(
            id="a", type="Annotation", motivation="painting", target=target, body=body
        )
        assert get_image_id(annot3) == expected


@pytest.mark.parametrize("source", [IMAGE_URL, {"id": IMAGE_URL}])
def test_get_image_id_target_source(source):
    assert get_image_id(image_annotation(source)) == IMAGE_URL


def test_get_image_id_error():
    annot = Annotation3(id="a", type="Annotation", target=CANVAS, body={"id": "x.jpg"})
    with pytest.raises(ValueError, match="Could not find a IIIF image service"):
        get_image_id(annot)


@pytest.mark.parametrize(
    "points",
    [
        "0,0 10,0 10,20",
        "0.2,0 10.4,-0.3 9.5,20.0",
        "0 0 10 0 10 20",
        " 0, 0, 10, 0,\n10, 20 ",
    ],
)
def test_parse_svg_points(points):
    # #709: SVG allows decimals and any mix of commas and spaces
    assert parse_svg_points(points).tolist() == [[0, 0], [10, 0], [10, 20]]


def test_save_map_string_target(tmp_path, mock_download_image):
    annot = Annotation3(
        id="https://example.org/iiif/annotation/1",
        type="Annotation",
        motivation="painting",
        target=CANVAS,
        body={"service": [SERVICE_V3]},
    )
    IIIFDownloader([]).save_map(annot, path_save=tmp_path)

    assert (tmp_path / "annotation.1.png").exists()
    assert not (tmp_path / "annotation.1_masked.png").exists()
    metadata = pd.read_csv(tmp_path / "metadata.csv", index_col=0)
    assert list(metadata["iiif_image_id"]) == ["https://example.org/v3"]


def test_decimal_selector(tmp_path, mock_get_manifest, mock_download_image):
    annot = load_iiif_presentation("annotationpage3.json", 3).items[0]
    annot.target["selector"][
        "value"
    ] = '<svg><polygon points="0.4,0 5.2,0 5.2,5.1 0.4,5.1" /></svg>'
    downloader = IIIFDownloader([])
    downloader.save_map(annot, path_save=tmp_path)
    downloader.save_georeferenced_map(annot, path_save=tmp_path)

    assert len(list(tmp_path.glob("*_masked.png"))) == 1
    assert len(list(tmp_path.glob("*_masked.tif"))) == 1
