"""Georeferenced search results keep the prediction's text and score."""

from __future__ import annotations

import pathlib

import geopandas as gpd
import pytest
from shapely import LineString, box

from mapreader.load import MapImages
from mapreader.spot_text.dataclasses import PatchPrediction
from mapreader.spot_text.runner_base import DetRecRunner

PARENT_ID = "mapreader_text.png"
PATCH_ID = "patch-0-0-800-40-#mapreader_text.png#.png"


@pytest.fixture
def runner(tmp_path):
    sample_dir = pathlib.Path(__file__).resolve().parent.parent / "sample_files"
    maps = MapImages(f"{sample_dir}/mapreader_text.png")
    maps.add_metadata(f"{sample_dir}/mapreader_text_metadata.csv")
    maps.patchify_all(patch_size=800, path_save=tmp_path)
    parent_df, patch_df = maps.convert_images()

    runner = DetRecRunner.__new__(DetRecRunner)
    runner._load_df(patch_df, parent_df)
    runner.patch_predictions = {
        PATCH_ID: [
            PatchPrediction(
                pixel_geometry=box(x, 5, x + 90, 35),
                pixel_line=LineString([(x, 20), (x + 90, 20)]),
                score=score,
                text=text,
            )
            for x, score, text in [(10, "0.91", "MAP"), (200, "0.80", "READER")]
        ]
    }
    runner.geo_predictions = {}
    runner.convert_to_parent_pixel_bounds()
    runner.search_predictions("MAP")
    return runner


def test_geo_search_results_text_and_score(runner):
    geo = runner._get_geo_search_results()[PARENT_ID]
    assert [(p.text, p.score) for p in geo] == [("MAP", "0.91")]


def test_search_results_to_geojson_text(runner, tmp_path):
    runner.search_results_to_geojson(tmp_path / "search.geojson")
    gdf = gpd.read_file(tmp_path / "search.geojson", engine="pyogrio")
    assert gdf["text"].tolist() == ["MAP"]
    assert gdf["score"].astype(float).tolist() == [0.91]
