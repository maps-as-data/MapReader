from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import piffle.load_iiif
import pytest
import rasterio
from piffle.iiif_dataclasses.presentation2 import IIIFPresentation2
from piffle.iiif_dataclasses.presentation3 import IIIFPresentation3
from piffle.load_iiif import UnknownClassError, load_iiif_presentation
from piffle.utils import format_manifest
from PIL import Image

from mapreader import IIIFDownloader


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


# Transformation types


IMAGE_WIDTH, IMAGE_HEIGHT = 100, 80


def _make_annotation(transformation, n_gcps):
    """Build a georeference annotation for a small IMAGE_WIDTH x IMAGE_HEIGHT image
    with GCPs on a slightly curved grid (so higher order transforms are meaningful).
    """
    grid = [
        (x, y)
        for y in np.linspace(5, IMAGE_HEIGHT - 5, 4)
        for x in np.linspace(5, IMAGE_WIDTH - 5, 4)
    ][:n_gcps]
    features = [
        {
            "type": "Feature",
            "properties": {"resourceCoords": [int(x), int(y)]},
            "geometry": {
                "type": "Point",
                "coordinates": [
                    4.9 + x * 1e-4 + (y**2) * 1e-7,
                    52.35 - y * 1e-4 + (x**2) * 1e-7,
                ],
            },
        }
        for x, y in grid
    ]
    return {
        "id": "https://annotations.allmaps.org/maps/testmap",
        "type": "Annotation",
        "@context": [
            "http://iiif.io/api/extension/georef/1/context.json",
            "http://iiif.io/api/presentation/3/context.json",
        ],
        "motivation": "georeferencing",
        "target": {
            "type": "SpecificResource",
            "source": {
                "id": "https://example.com/iiif-img/testmap",
                "type": "ImageService2",
                "height": IMAGE_HEIGHT,
                "width": IMAGE_WIDTH,
            },
            "selector": {
                "type": "SvgSelector",
                "value": f'<svg width="{IMAGE_WIDTH}" height="{IMAGE_HEIGHT}"><polygon points="10,10 10,70 90,70 90,10" /></svg>',
            },
        },
        "body": {
            "type": "FeatureCollection",
            "transformation": transformation,
            "features": features,
        },
    }


@pytest.fixture
def mock_download_small_image(monkeypatch):
    def mock_download_image(self, *args, **kwargs):
        return Image.new("RGB", (IMAGE_WIDTH, IMAGE_HEIGHT), color=(100, 150, 200))

    monkeypatch.setattr(IIIFDownloader, "download_image", mock_download_image)


@pytest.fixture
def save_annotation(tmp_path):
    def _save(transformation, n_gcps=16):
        path = tmp_path / "annotationpage.json"
        annotation = _make_annotation(transformation, n_gcps)
        annotation.pop("@context")
        annotation_page = {
            "id": "https://annotations.allmaps.org/manifests/testpage",
            "type": "AnnotationPage",
            "@context": [
                "http://iiif.io/api/extension/georef/1/context.json",
                "http://iiif.io/api/presentation/3/context.json",
            ],
            "items": [annotation],
        }
        with open(path, "w") as f:
            json.dump(annotation_page, f)
        return str(path)

    return _save


@pytest.mark.parametrize(
    "transformation",
    [
        {"type": "polynomial", "options": {"order": 1}},
        {"type": "polynomial"},
        {"type": "polynomial", "options": {"order": 2}},
        {"type": "polynomial", "options": {"order": 3}},
        {"type": "thinPlateSpline"},
    ],
)
def test_save_georeferenced_map_transformations(
    tmp_path,
    mock_get_manifest,
    mock_download_small_image,
    save_annotation,
    transformation,
):
    annotation = save_annotation(transformation)
    path_save = tmp_path / "maps"
    IIIFDownloader([]).save_georeferenced_map(annotation, path_save=path_save)

    gcp_coords = [
        feature["geometry"]["coordinates"]
        for feature in _make_annotation(transformation, 16)["body"]["features"]
    ]
    for file in ["testmap.tif", "testmap_masked.tif"]:
        with rasterio.open(path_save / file) as src:
            assert src.crs.to_epsg() == 4326
            # the georeferenced image should cover all the GCPs
            for lon, lat in gcp_coords:
                assert src.bounds.left <= lon <= src.bounds.right
                assert src.bounds.bottom <= lat <= src.bounds.top

    with rasterio.open(path_save / "testmap.tif") as src:
        full = src.read(1)
    with rasterio.open(path_save / "testmap_masked.tif") as src:
        masked = src.read(1)
    # masking removes some, but not all, of the image
    assert 0 < np.count_nonzero(masked) < np.count_nonzero(full)

    metadata = pd.read_csv(path_save / "metadata.csv")
    assert metadata["name"].to_list() == ["testmap_masked.tif"]


@pytest.mark.parametrize(
    "transformation, match",
    [
        ({"type": "helmert"}, "'helmert' transformations are not supported"),
        ({"type": "projective"}, "'projective' transformations are not supported"),
        ({"type": "polynomial", "options": {"order": 4}}, "order 4"),
    ],
)
def test_save_georeferenced_map_unsupported_transformation(
    tmp_path,
    mock_get_manifest,
    mock_download_small_image,
    save_annotation,
    transformation,
    match,
):
    annotation = save_annotation(transformation)
    with pytest.raises(ValueError, match=match):
        IIIFDownloader([]).save_georeferenced_map(
            annotation, path_save=tmp_path / "maps"
        )


@pytest.mark.parametrize(
    "transformation, n_gcps",
    [
        ({"type": "polynomial", "options": {"order": 1}}, 2),
        ({"type": "polynomial", "options": {"order": 2}}, 5),
        ({"type": "polynomial", "options": {"order": 3}}, 9),
        ({"type": "thinPlateSpline"}, 2),
    ],
)
def test_save_georeferenced_map_too_few_gcps(
    tmp_path,
    mock_get_manifest,
    mock_download_small_image,
    save_annotation,
    transformation,
    n_gcps,
):
    annotation = save_annotation(transformation, n_gcps=n_gcps)
    with pytest.raises(ValueError, match="ground control points"):
        IIIFDownloader([]).save_georeferenced_map(
            annotation, path_save=tmp_path / "maps"
        )
