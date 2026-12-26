from __future__ import annotations

import json
import os
from pathlib import Path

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


def test_save_maps_subset_of_canvases(
    tmp_path, mock_download_image, mock_get_manifest
):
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


def test_save_maps_metadata_loadable(tmp_path, mock_download_image, mock_get_manifest):
    from mapreader import loader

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
    downloader.save_maps(path_save=tmp_path)

    metadata = pd.read_csv(tmp_path / "metadata.csv", index_col=0)
    assert {"name", "id", "iiif_uri", "iiif_image_id", "masked"}.issubset(
        metadata.columns
    )
    # one row per file written, masked pngs included
    pngs = {f for f in os.listdir(tmp_path) if f.endswith(".png")}
    assert set(metadata["name"]) == pngs
    assert len(metadata) == len(pngs)
    masked = metadata.set_index("name")["masked"]
    assert masked["5cf13f6681d355e3_masked.png"]
    assert not masked["5cf13f6681d355e3.png"]
    assert not masked["g3974am.g3974am_g000031927.seq-1..png"]

    my_files = loader(f"{tmp_path}/*.png")
    my_files.add_metadata(f"{tmp_path}/metadata.csv")
    parent_df, _ = my_files.convert_images()
    assert "iiif_image_id" in parent_df.columns
    assert parent_df["iiif_image_id"].notna().all()
    assert (
        parent_df.loc["5cf13f6681d355e3_masked.png", "iiif_image_id"]
        == parent_df.loc["5cf13f6681d355e3.png", "iiif_image_id"]
    )


def test_save_maps_legacy_metadata(tmp_path, mock_download_image, mock_get_manifest):
    downloader = IIIFDownloader(
        "manifest2.json",
        iiif_versions=2,
    )
    downloader.save_maps(path_save=tmp_path)
    new_metadata = pd.read_csv(tmp_path / "metadata.csv", index_col=0)

    # rewrite metadata.csv in the old format (``filename`` without extension)
    legacy = pd.DataFrame(
        {
            "filename": new_metadata["id"],
            "iiif_uri": new_metadata["iiif_uri"],
            "iiif_image_id": new_metadata["iiif_image_id"],
        }
    )
    legacy.to_csv(tmp_path / "metadata.csv")

    # re-running over existing files converts the old metadata
    downloader.save_maps(path_save=tmp_path)
    metadata = pd.read_csv(tmp_path / "metadata.csv", index_col=0)
    assert "filename" not in metadata.columns
    assert len(metadata) == len(new_metadata)
    assert set(metadata["name"]) == set(new_metadata["name"])
    assert set(metadata["iiif_image_id"]) == set(new_metadata["iiif_image_id"])
