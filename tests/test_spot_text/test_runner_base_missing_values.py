"""Predictions where some, but not all, have no line or text (#669)."""

from __future__ import annotations

import pathlib

import geopandas as gpd
import pandas as pd
import pytest
from shapely import LineString, box

from mapreader.load import MapImages
from mapreader.spot_text.dataclasses import GeoPrediction, PatchPrediction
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
                pixel_geometry=box(10, 5, 100, 35),
                pixel_line=LineString([(10, 20), (100, 20)]),
                score=0.9,
                text="MAP",
            ),
            PatchPrediction(
                pixel_geometry=box(200, 5, 300, 35),
                pixel_line=None,
                score=0.8,
                text="READER",
            ),
        ]
    }
    runner.parent_predictions = {}
    runner.geo_predictions = {}
    runner.search_results = {}
    return runner


def _geo_prediction(line, text):
    return GeoPrediction(
        pixel_geometry=box(0, 0, 1, 1),
        pixel_line=line,
        score=0.9,
        patch_id="patch.png",
        geometry=box(0, 0, 1, 1),
        line=line,
        crs="EPSG:4326",
        text=text,
    )


def test_dict_to_dataframe_keeps_partly_missing_columns():
    line = LineString([(0, 0), (1, 1)])
    preds = {"parent.png": [_geo_prediction(line, "a"), _geo_prediction(None, None)]}
    df = DetRecRunner._dict_to_dataframe(preds)
    assert {"pixel_line", "line", "text"} <= set(df.columns)
    assert df.loc[0, "line"] == line
    assert df.loc[0, "text"] == "a"
    assert df.loc[1, "line"] is None


def test_dict_to_dataframe_drops_empty_columns():
    preds = {"parent.png": [_geo_prediction(None, None), _geo_prediction(None, None)]}
    df = DetRecRunner._dict_to_dataframe(preds)
    assert not {"pixel_line", "line", "text"} & set(df.columns)
    assert isinstance(df, gpd.GeoDataFrame)


def test_return_dataframe_keeps_lines(runner):
    df = runner.convert_to_coords(return_dataframe=True)
    assert {"pixel_line", "line"} <= set(df.columns)
    assert df["line"].notna().sum() == 1


def test_csv_round_trip_keeps_lines(runner, tmp_path):
    runner.to_csv(tmp_path)
    patch_df = pd.read_csv(tmp_path / "patch_predictions.csv", index_col=0)
    assert "pixel_line" in patch_df.columns

    runner.load_patch_predictions(tmp_path / "patch_predictions.csv")
    lines = [p.pixel_line for p in runner.patch_predictions[PATCH_ID]]
    assert lines == [LineString([(10, 20), (100, 20)]), None]


def test_geojson_round_trip_keeps_lines(runner, tmp_path):
    runner.convert_to_coords()
    runner.to_geojson(tmp_path / "text.geojson")
    runner.load_geo_predictions(tmp_path / "text.geojson")
    geo = sorted(runner.geo_predictions[PARENT_ID], key=lambda p: p.text)
    assert isinstance(geo[0].line, LineString)  # MAP
    assert geo[1].line is None  # READER
    lines = sorted(
        runner.patch_predictions[PATCH_ID], key=lambda p: p.text
    )  # rebuilt from the parent predictions
    assert lines[0].pixel_line == LineString([(10, 20), (100, 20)])
    assert lines[1].pixel_line is None


def test_explore_with_partly_missing_lines(runner):
    pytest.importorskip("folium")
    runner.convert_to_coords()
    assert runner.explore_predictions(PARENT_ID) is not None
    runner.search_predictions("MAP|READER")
    assert runner.explore_search_results(PARENT_ID) is not None


def test_explore_without_any_lines(runner):
    pytest.importorskip("folium")
    for preds in runner.patch_predictions.values():
        preds[:] = [p.__class__(p.pixel_geometry, None, p.score, p.text) for p in preds]
    runner.convert_to_coords()
    assert runner.explore_predictions(PARENT_ID) is not None
