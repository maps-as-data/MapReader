from __future__ import annotations

import pathlib

import pandas as pd
import pytest
from shapely import LineString, Polygon

from mapreader.load import MapImages
from mapreader.spot_text.runner_base import DetRecRunner


@pytest.fixture
def sample_dir():
    return pathlib.Path(__file__).resolve().parent.parent / "sample_files"


@pytest.fixture
def init_dataframes(sample_dir, tmp_path):
    """Initializes MapImages object (with metadata from csv and patches) and creates parent and patch dataframes.
    Returns
    -------
    tuple
        parent and patch dataframes
    """
    maps = MapImages(f"{sample_dir}/mapreader_text.png")
    maps.add_metadata(f"{sample_dir}/mapreader_text_metadata.csv")
    maps.patchify_all(patch_size=800, path_save=tmp_path)
    maps.check_georeferencing()
    parent_df, patch_df = maps.convert_images()
    return parent_df, patch_df


@pytest.fixture
def init_runner(init_dataframes):
    """Creates a DetRecRunner with patch predictions loaded, without a model."""
    parent_df, patch_df = init_dataframes
    runner = DetRecRunner.__new__(DetRecRunner)
    runner._load_df(patch_df, parent_df)
    patch_id = patch_df.index[0]
    patch_preds = pd.DataFrame(
        {
            "image_id": [patch_id, patch_id],
            "pixel_geometry": [
                Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
                Polygon([(20, 20), (30, 20), (30, 30), (20, 30)]),
            ],
            "pixel_line": [
                LineString([(0, 5), (10, 5)]),
                LineString([(20, 25), (30, 25)]),
            ],
            "score": [0.9, 0.8],
            "text": ["MAP", "READER"],
        }
    )
    runner.load_patch_predictions(patch_preds)
    return runner


def test_convert_to_parent_pixel_bounds_twice(init_runner):
    runner = init_runner
    out = runner.convert_to_parent_pixel_bounds()
    assert len(out["mapreader_text.png"]) == 2
    out = runner.convert_to_parent_pixel_bounds()
    assert len(out["mapreader_text.png"]) == 2
    out = runner.convert_to_parent_pixel_bounds(return_dataframe=True)
    assert len(out) == 2


def test_convert_to_coords_twice(init_runner):
    runner = init_runner
    out = runner.convert_to_coords()
    assert len(out["mapreader_text.png"]) == 2
    out = runner.convert_to_coords()
    assert len(out["mapreader_text.png"]) == 2
    out = runner.convert_to_coords(return_dataframe=True)
    assert len(out) == 2


def test_search_predictions_twice(init_runner):
    runner = init_runner
    out = runner.search_predictions("map")
    assert len(out["mapreader_text.png"]) == 1
    out = runner.search_predictions("map")
    assert len(out["mapreader_text.png"]) == 1
