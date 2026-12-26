"""Tests for ``DetRunner``/``DetRecRunner`` that need no text spotting model.

``FakeDetRecRunner`` replaces the model with canned ``PatchPrediction`` objects,
so these tests run without detectron2, the model forks or any weights. The tests
for the real models live in ``tests/test_text_spotting/``.
"""

from __future__ import annotations

import json
import pathlib

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from shapely import LineString, Point, Polygon, box

from mapreader.load import MapImages
from mapreader.spot_text.dataclasses import (
    GeoPrediction,
    ParentPrediction,
    PatchPrediction,
)
from mapreader.spot_text.runner_base import DetRecRunner
from mapreader.utils.load_frames import load_from_geojson

matplotlib.use("Agg")

PARENT_ID = "mapreader_text.png"
# patch_size=800 and overlap=0.1 on the 1500x40 sample image gives these patches
PATCH_A = "patch-0-0-800-40-#mapreader_text.png#.png"  # pixel bounds (0, 0, 800, 40)
PATCH_B = "patch-720-0-1500-40-#mapreader_text.png#.png"  # (720, 0, 1500, 40)
PATCH_C = "patch-1440-0-1500-40-#mapreader_text.png#.png"  # (1440, 0, 1500, 40)


def _pred(minx, miny, maxx, maxy, text, score=0.9, line=True):
    return PatchPrediction(
        pixel_geometry=box(minx, miny, maxx, maxy),
        pixel_line=(
            LineString([(minx, (miny + maxy) / 2), (maxx, (miny + maxy) / 2)])
            if line
            else None
        ),
        score=score,
        text=text,
    )


def canned_predictions():
    """Patch-level predictions, keyed by patch ID, as a model would return them."""
    return {
        PATCH_A: [
            _pred(10, 5, 100, 35, "MAP"),
            # mostly inside "MAP", so _deduplicate drops it
            _pred(12, 6, 90, 34, "MA", score=0.5),
            _pred(200, 5, 300, 35, "READER"),
            # inside the overlap with PATCH_B (parent x 730-790)
            _pred(730, 5, 790, 35, "Glasgow"),
        ],
        PATCH_B: [
            # contains a smaller box listed after it, so the other ioa branch runs
            _pred(300, 0, 400, 40, "Clyde"),
            _pred(305, 2, 395, 38, "Clyd", score=0.4),
            # same word as PATCH_A's "Glasgow" (parent x 732-788)
            _pred(12, 5, 68, 35, "Glasgow", score=0.8),
        ],
        PATCH_C: [],
    }


class FakeDetRecRunner(DetRecRunner):
    """A ``DetRecRunner`` whose model returns canned predictions."""

    def __init__(self, patch_df, parent_df=None, predictions=None, delimiter=","):
        self._load_df(patch_df, parent_df, delimiter)
        self.patch_predictions = {}
        self.parent_predictions = {}
        self.geo_predictions = {}
        self.search_results = {}
        self._canned = predictions if predictions is not None else {}
        self.predictor = lambda img_array: {"shape": img_array.shape}

    def _get_patch_predictions(self, outputs, return_dataframe=False, min_ioa=0.7):
        image_id = outputs["image_id"]
        self.patch_predictions[image_id] = list(self._canned.get(image_id, []))
        self._deduplicate(image_id, min_ioa=min_ioa)
        if return_dataframe:
            return self._dict_to_dataframe(self.patch_predictions)
        return self.patch_predictions


@pytest.fixture
def sample_dir():
    return pathlib.Path(__file__).resolve().parent.parent / "sample_files"


@pytest.fixture
def init_dataframes(sample_dir, tmp_path):
    maps = MapImages(f"{sample_dir}/mapreader_text.png")
    maps.add_metadata(f"{sample_dir}/mapreader_text_metadata.csv")
    maps.patchify_all(patch_size=800, path_save=tmp_path, overlap=0.1)
    parent_df, patch_df = maps.convert_images()
    assert set(patch_df.index) == {PATCH_A, PATCH_B, PATCH_C}
    return parent_df, patch_df


@pytest.fixture
def runner(init_dataframes):
    parent_df, patch_df = init_dataframes
    return FakeDetRecRunner(patch_df, parent_df, predictions=canned_predictions())


@pytest.fixture
def runner_run_all(runner):
    runner.run_all()
    return runner


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _texts(preds):
    return sorted(p.text for p in preds)


# --- loading dataframes ---


def test_load_df_georeferenced(runner):
    assert runner.georeferenced
    assert {"dlat", "dlon"} <= set(runner.parent_df.columns)


def test_load_df_adds_coord_increments(init_dataframes):
    parent_df, patch_df = init_dataframes
    parent_df = parent_df.drop(columns=["dlat", "dlon"])
    runner = FakeDetRecRunner(patch_df, parent_df)
    assert runner.georeferenced
    assert {"dlat", "dlon"} <= set(runner.parent_df.columns)


@pytest.mark.parametrize("ext, sep", [("csv", ","), ("tsv", "\t")])
def test_load_df_from_csv(init_dataframes, tmp_path, ext, sep):
    parent_df, patch_df = init_dataframes
    parent_df.to_csv(tmp_path / f"parent_df.{ext}", sep=sep)
    patch_df.to_csv(tmp_path / f"patch_df.{ext}", sep=sep)
    runner = FakeDetRecRunner(
        tmp_path / f"patch_df.{ext}",
        str(tmp_path / f"parent_df.{ext}"),
        delimiter=sep,
    )
    assert runner.georeferenced
    assert isinstance(runner.parent_df.iloc[0]["coordinates"], tuple)
    assert isinstance(runner.patch_df.iloc[0]["pixel_bounds"], tuple)


def test_load_df_from_geojson(init_dataframes, tmp_path):
    parent_df, patch_df = init_dataframes
    gpd.GeoDataFrame(parent_df, geometry="geometry", crs="EPSG:4326").to_file(
        tmp_path / "parent_df.geojson", driver="GeoJSON", engine="pyogrio"
    )
    gpd.GeoDataFrame(patch_df, geometry="geometry", crs="EPSG:4326").to_file(
        tmp_path / "patch_df.geojson", driver="GeoJSON", engine="pyogrio"
    )
    runner = FakeDetRecRunner(
        tmp_path / "patch_df.geojson", tmp_path / "parent_df.geojson"
    )
    assert runner.georeferenced
    assert PATCH_A in runner.patch_df.index


def test_load_df_without_parent_df(init_dataframes):
    _, patch_df = init_dataframes
    runner = FakeDetRecRunner(patch_df, None)
    assert runner.parent_df.empty
    assert runner.georeferenced is False


@pytest.mark.parametrize(
    "patch_df, parent_df",
    [
        ("patch_df.xlsx", None),
        (123, None),
        ("use_fixture", "parent_df.xlsx"),
        ("use_fixture", 123),
    ],
)
def test_load_df_errors(init_dataframes, patch_df, parent_df):
    real_parent_df, real_patch_df = init_dataframes
    if patch_df == "use_fixture":
        patch_df = real_patch_df
    with pytest.raises(ValueError, match="must be a path to a CSV/TSV/etc or geojson"):
        FakeDetRecRunner(patch_df, parent_df)


def test_check_georeferencing_without_coordinates(init_dataframes):
    parent_df, patch_df = init_dataframes
    runner = FakeDetRecRunner(patch_df, parent_df.drop(columns=["coordinates"]))
    assert runner.georeferenced is False


# --- running the (fake) model ---


def test_run_all(runner):
    out = runner.run_all()
    assert set(out) == {PATCH_A, PATCH_B, PATCH_C}
    # _deduplicate drops the smaller, overlapping box in each patch
    assert _texts(out[PATCH_A]) == ["Glasgow", "MAP", "READER"]
    assert _texts(out[PATCH_B]) == ["Clyde", "Glasgow"]
    assert out[PATCH_C] == []
    assert all(isinstance(p, PatchPrediction) for p in out[PATCH_A])


def test_run_all_dataframe(runner):
    out = runner.run_all(return_dataframe=True)
    assert isinstance(out, pd.DataFrame)
    assert len(out) == 5
    assert {"image_id", "pixel_geometry", "score", "text"} <= set(out.columns)


def test_run_all_no_dedup_with_high_min_ioa(runner):
    out = runner.run_all(min_ioa=1.0)
    assert len(out[PATCH_A]) == 4
    assert len(out[PATCH_B]) == 3


def test_run_on_images(runner):
    path = runner.patch_df.loc[PATCH_A, "image_path"]
    out = runner.run_on_images(path)
    assert list(out) == [PATCH_A]
    out = runner.run_on_images([pathlib.Path(path)], return_dataframe=True)
    assert set(out["image_id"]) == {PATCH_A}


def test_run_on_image(runner):
    path = runner.patch_df.loc[PATCH_B, "image_path"]
    outputs = runner.run_on_image(path, return_outputs=True)
    assert outputs["image_id"] == PATCH_B
    assert outputs["img_path"] == path
    assert outputs["shape"][2] == 3  # converted to RGB

    out = runner.run_on_image(path)
    assert _texts(out[PATCH_B]) == ["Clyde", "Glasgow"]
    out = runner.run_on_image(path, return_dataframe=True)
    assert isinstance(out, pd.DataFrame)


def test_dict_to_dataframe_empty():
    out = DetRecRunner._dict_to_dataframe({})
    assert out.empty
    assert "image_id" in out.columns


def test_dict_to_dataframe_multiple_crs_error():
    def geo(crs):
        return GeoPrediction(
            pixel_geometry=box(0, 0, 1, 1),
            pixel_line=None,
            score=0.9,
            patch_id="p",
            geometry=box(0, 0, 1, 1),
            line=None,
            crs=crs,
        )

    with pytest.raises(ValueError, match="Multiple crs"):
        DetRecRunner._dict_to_dataframe(
            {"a": [geo("EPSG:4326")], "b": [geo("EPSG:3857")]}
        )


# --- converting predictions ---


def test_convert_to_parent_pixel_bounds(runner_run_all):
    runner = runner_run_all
    out = runner.convert_to_parent_pixel_bounds()
    assert list(out) == [PARENT_ID]
    preds = out[PARENT_ID]
    assert all(isinstance(p, ParentPrediction) for p in preds)
    assert _texts(preds) == ["Clyde", "Glasgow", "Glasgow", "MAP", "READER"]

    # PATCH_B starts at x=720, so its boxes move right by 720
    clyde = next(p for p in preds if p.text == "Clyde")
    assert clyde.patch_id == PATCH_B
    assert clyde.pixel_geometry.bounds == (1020.0, 0.0, 1120.0, 40.0)
    assert clyde.pixel_line.coords[0] == (1020.0, 20.0)


def test_convert_to_parent_pixel_bounds_deduplicate(runner_run_all):
    runner = runner_run_all
    out = runner.convert_to_parent_pixel_bounds(deduplicate=True)
    preds = out[PARENT_ID]
    # one of the two "Glasgow" predictions in the patch overlap is dropped
    assert _texts(preds) == ["Clyde", "Glasgow", "MAP", "READER"]

    out = runner.convert_to_parent_pixel_bounds(
        deduplicate=True, min_ioa=1.0, return_dataframe=True
    )
    assert isinstance(out, pd.DataFrame)
    assert (out["text"] == "Glasgow").sum() == 2


def test_convert_to_coords(runner_run_all):
    runner = runner_run_all
    # runs convert_to_parent_pixel_bounds first if needed
    out = runner.convert_to_coords()
    assert list(out) == [PARENT_ID]
    preds = out[PARENT_ID]
    assert len(preds) == 5
    assert all(isinstance(p, GeoPrediction) for p in preds)
    assert {p.crs for p in preds} == {"EPSG:4326"}

    minx, miny, maxx, maxy = runner.parent_df.loc[PARENT_ID, "coordinates"]
    for p in preds:
        gx0, gy0, gx1, gy1 = p.geometry.bounds
        assert minx <= gx0 < gx1 <= maxx
        assert miny <= gy0 < gy1 <= maxy

    clyde = next(p for p in preds if p.text == "Clyde")
    dlon = runner.parent_df.loc[PARENT_ID, "dlon"]
    assert clyde.geometry.bounds[0] == pytest.approx(minx + 1020 * dlon)
    assert isinstance(clyde.line, LineString)


def test_convert_to_coords_dataframe(runner_run_all):
    runner = runner_run_all
    runner.convert_to_parent_pixel_bounds(deduplicate=True)
    out = runner.convert_to_coords(return_dataframe=True)
    assert isinstance(out, gpd.GeoDataFrame)
    assert out.crs.to_string() == "EPSG:4326"
    assert len(out) == 4


def test_convert_to_coords_not_georeferenced(init_dataframes):
    parent_df, patch_df = init_dataframes
    runner = FakeDetRecRunner(
        patch_df,
        parent_df.drop(columns=["coordinates"]),
        predictions=canned_predictions(),
    )
    runner.run_all()
    with pytest.raises(ValueError, match="Cannot convert to coordinates"):
        runner.convert_to_coords()


def test_conversions_without_lines(init_dataframes, tmp_path):
    """Detection-only models give no centre line (``pixel_line=None``)."""
    parent_df, patch_df = init_dataframes
    predictions = {PATCH_B: [_pred(300, 0, 400, 40, "Clyde", line=False)]}
    runner = FakeDetRecRunner(patch_df, parent_df, predictions=predictions)
    runner.run_all()
    parent = runner.convert_to_parent_pixel_bounds()[PARENT_ID]
    assert parent[0].pixel_line is None
    assert parent[0].pixel_geometry.bounds == (1020.0, 0.0, 1120.0, 40.0)
    geo = runner.convert_to_coords()[PARENT_ID]
    assert geo[0].line is None
    runner.parent_df["iiif_image_id"] = "https://example.com/iiif/2/mapreader_text"
    runner.to_iiif_annotations(tmp_path / "annotations.json")
    with open(tmp_path / "annotations.json") as f:
        assert json.load(f)[0]["body"]["line"] is None


# --- saving predictions ---


@pytest.mark.parametrize("centroid", [False, True])
def test_to_geojson(runner_run_all, tmp_path, centroid):
    runner = runner_run_all
    runner.convert_to_coords()
    runner.to_geojson(tmp_path / "text.geojson", centroid=centroid)
    gdf = gpd.read_file(tmp_path / "text.geojson", engine="pyogrio")
    assert len(gdf) == 5
    assert set(gdf["image_id"]) == {PARENT_ID}
    if centroid:
        assert (gdf.geometry.geom_type == "Point").all()
        assert "polygon" in gdf.columns
    else:
        assert (gdf.geometry.geom_type == "Polygon").all()


def test_to_geojson_no_geo_predictions(runner_run_all, tmp_path):
    with pytest.raises(ValueError, match="No georeferenced predictions"):
        runner_run_all.to_geojson(tmp_path / "text.geojson")


def test_save_to_geojson_deprecated(runner_run_all, tmp_path):
    runner = runner_run_all
    runner.convert_to_coords()
    runner.save_to_geojson(tmp_path / "text.geojson")
    assert (tmp_path / "text.geojson").exists()


@pytest.mark.parametrize("centroid", [False, True])
def test_to_csv(runner_run_all, tmp_path, centroid):
    runner = runner_run_all
    out_dir = tmp_path / "out"

    runner.to_csv(out_dir, centroid=centroid)
    assert sorted(p.name for p in out_dir.iterdir()) == ["patch_predictions.csv"]

    runner.convert_to_parent_pixel_bounds()
    runner.to_csv(out_dir, centroid=centroid)
    assert (out_dir / "parent_predictions.csv").exists()

    runner.convert_to_coords()
    runner.to_csv(out_dir, centroid=centroid)
    geo = pd.read_csv(out_dir / "geo_predictions.csv", index_col=0)
    assert len(geo) == 5
    if centroid:
        assert geo["geometry"].str.startswith("POINT").all()
        assert geo["polygon"].str.startswith("POLYGON").all()
        patch = pd.read_csv(out_dir / "patch_predictions.csv", index_col=0)
        assert patch["pixel_geometry"].str.startswith("POINT").all()


def test_to_csv_no_predictions(runner, tmp_path):
    with pytest.raises(ValueError, match="No patch predictions found"):
        runner.to_csv(tmp_path)


def test_to_iiif_annotations(runner_run_all, tmp_path):
    runner = runner_run_all
    runner.convert_to_parent_pixel_bounds()
    runner.parent_df["iiif_image_id"] = "https://example.com/iiif/2/mapreader_text"
    runner.to_iiif_annotations(tmp_path / "annotations.json")
    with open(tmp_path / "annotations.json") as f:
        annotations = json.load(f)
    assert len(annotations) == 5
    bodies = [a["body"] for a in annotations]
    assert sorted(b["value"] for b in bodies) == [
        "Clyde",
        "Glasgow",
        "Glasgow",
        "MAP",
        "READER",
    ]
    assert all(len(b["line"]) == 2 for b in bodies)


def test_to_iiif_annotations_errors(runner_run_all, tmp_path):
    runner = runner_run_all
    runner.parent_predictions = {}
    with pytest.raises(ValueError, match="No parent predictions found"):
        runner.to_iiif_annotations(tmp_path / "annotations.json")
    runner.convert_to_parent_pixel_bounds()
    with pytest.raises(ValueError, match="iiif_image_id"):
        runner.to_iiif_annotations(tmp_path / "annotations.json")


# --- loading predictions ---


def test_load_patch_predictions_dataframe(runner_run_all, runner):
    preds = runner_run_all.run_all(return_dataframe=True)
    runner.patch_predictions = {}
    runner.load_patch_predictions(preds)
    assert set(runner.patch_predictions) == {PATCH_A, PATCH_B}
    assert _texts(runner.patch_predictions[PATCH_A]) == ["Glasgow", "MAP", "READER"]
    # parent predictions are rebuilt, geo predictions are reset
    assert len(runner.parent_predictions[PARENT_ID]) == 5
    assert runner.geo_predictions == {}


@pytest.mark.parametrize("centroid", [False, True])
def test_load_patch_predictions_csv(runner_run_all, tmp_path, centroid):
    runner = runner_run_all
    runner.to_csv(tmp_path, centroid=centroid)
    runner.patch_predictions = {}
    runner.load_patch_predictions(tmp_path / "patch_predictions.csv")
    preds = runner.patch_predictions[PATCH_A]
    assert _texts(preds) == ["Glasgow", "MAP", "READER"]
    assert all(isinstance(p.pixel_geometry, Polygon) for p in preds)
    assert all(isinstance(p.pixel_line, LineString) for p in preds)


def test_load_patch_predictions_csv_without_lines(runner_run_all, tmp_path):
    runner = runner_run_all
    df = runner.run_all(return_dataframe=True).drop(columns=["pixel_line"])
    df.to_csv(tmp_path / "preds.csv")
    runner.load_patch_predictions(str(tmp_path / "preds.csv"))
    assert all(
        p.pixel_line is None
        for preds in runner.patch_predictions.values()
        for p in preds
    )
    assert len(runner.parent_predictions[PARENT_ID]) == 5


def test_load_patch_predictions_error(runner):
    with pytest.raises(ValueError, match="must be a pandas DataFrame or path to a CSV"):
        runner.load_patch_predictions("preds.geojson")


def test_load_geo_predictions(runner_run_all, tmp_path):
    runner = runner_run_all
    expected = runner.convert_to_coords()
    runner.to_geojson(tmp_path / "text.geojson")

    runner.patch_predictions = {}
    runner.parent_predictions = {}
    runner.geo_predictions = {}
    runner.load_geo_predictions(tmp_path / "text.geojson")

    assert list(runner.geo_predictions) == [PARENT_ID]
    geo = runner.geo_predictions[PARENT_ID]
    assert all(isinstance(p, GeoPrediction) for p in geo)
    assert _texts(geo) == _texts(expected[PARENT_ID])
    assert all(
        isinstance(p, ParentPrediction) for p in runner.parent_predictions[PARENT_ID]
    )

    # patch predictions are rebuilt in patch pixel coordinates
    clyde = next(p for p in runner.patch_predictions[PATCH_B] if p.text == "Clyde")
    assert clyde.pixel_geometry.bounds == (300.0, 0.0, 400.0, 40.0)
    assert clyde.pixel_line.coords[0] == (300.0, 20.0)


def test_load_geo_predictions_without_lines(runner_run_all, tmp_path):
    runner = runner_run_all
    runner.convert_to_coords()
    runner.to_geojson(tmp_path / "text.geojson")
    preds = load_from_geojson(tmp_path / "text.geojson")
    preds.drop(columns=["line", "pixel_line"]).to_file(
        tmp_path / "noline.geojson", driver="GeoJSON", engine="pyogrio"
    )
    runner.load_geo_predictions(tmp_path / "noline.geojson")
    geo = runner.geo_predictions[PARENT_ID]
    assert all(p.line is None and p.pixel_line is None for p in geo)
    assert all(
        p.pixel_line is None
        for preds in runner.patch_predictions.values()
        for p in preds
    )


def test_load_geo_predictions_error(runner):
    with pytest.raises(ValueError, match="must be a path to a geojson file"):
        runner.load_geo_predictions("preds.csv")


# --- searching ---


def test_search_predictions(runner_run_all):
    runner = runner_run_all
    runner.convert_to_parent_pixel_bounds()
    out = runner.search_predictions("glasgow")
    assert len(out[PARENT_ID]) == 2
    assert runner.search_predictions("glasgow", ignore_case=False) == {}
    out = runner.search_predictions("^(MAP|READER)$", return_dataframe=True)
    assert sorted(out["text"]) == ["MAP", "READER"]


def test_search_predictions_no_parent_predictions(runner):
    with pytest.raises(ValueError, match="No parent predictions found"):
        runner.search_predictions("map")


@pytest.mark.parametrize("centroid", [False, True])
def test_search_results_to_geojson(runner_run_all, tmp_path, centroid):
    runner = runner_run_all
    runner.convert_to_parent_pixel_bounds()
    runner.search_predictions("Clyde|MAP")
    runner.search_results_to_geojson(tmp_path / "search.geojson", centroid=centroid)
    gdf = gpd.read_file(tmp_path / "search.geojson", engine="pyogrio")
    assert len(gdf) == 2
    assert set(gdf["image_id"]) == {PARENT_ID}
    geom_type = "Point" if centroid else "Polygon"
    assert (gdf.geometry.geom_type == geom_type).all()


def test_search_results_to_geojson_errors(runner_run_all, tmp_path, init_dataframes):
    runner = runner_run_all
    with pytest.raises(ValueError, match="No results to save"):
        runner.search_results_to_geojson(tmp_path / "search.geojson")

    parent_df, _ = init_dataframes
    runner.convert_to_parent_pixel_bounds()
    runner.search_predictions("MAP")
    runner.parent_df = parent_df.drop(columns=["coordinates"])
    with pytest.raises(ValueError, match="Cannot convert to coordinates"):
        runner.search_results_to_geojson(tmp_path / "search.geojson")


def test_save_search_results_to_geojson_deprecated(runner_run_all, tmp_path):
    runner = runner_run_all
    runner.convert_to_parent_pixel_bounds()
    runner.search_predictions("MAP")
    runner.save_search_results_to_geojson(tmp_path / "search.geojson")
    assert (tmp_path / "search.geojson").exists()


# --- plotting (only checks that these run) ---

ignore_agg_show = pytest.mark.filterwarnings(
    "ignore:FigureCanvasAgg is non-interactive:UserWarning"
)


@ignore_agg_show
def test_show_predictions(runner_run_all):
    runner = runner_run_all
    runner.show_predictions(PATCH_A, border_color="g", text_color="k")
    ax = plt.gcf().axes[0]
    assert ax.get_title() == PATCH_A
    assert len(ax.patches) == 3

    runner.convert_to_parent_pixel_bounds()
    runner.show_predictions(PARENT_ID)
    assert len(plt.gcf().axes[0].patches) == 5


@ignore_agg_show
def test_show_predictions_score_and_grayscale(runner_run_all, tmp_path):
    runner = runner_run_all
    gray_path = tmp_path / "gray.png"
    Image.open(runner.patch_df.loc[PATCH_A, "image_path"]).convert("L").save(gray_path)
    runner.patch_df.loc[PATCH_A, "image_path"] = str(gray_path)
    runner.patch_predictions[PATCH_A] = [_pred(10, 5, 100, 35, None, score=0.42)]
    runner.show_predictions(PATCH_A)
    ax = plt.gcf().axes[0]
    assert [t.get_text() for t in ax.texts] == ["0.42"]


def test_show_predictions_unknown_id(runner_run_all):
    with pytest.raises(ValueError, match="not found in patch or parent predictions"):
        runner_run_all.show_predictions("not-an-id.png")


@ignore_agg_show
def test_show_search_results(runner_run_all, tmp_path):
    runner = runner_run_all
    runner.convert_to_parent_pixel_bounds()
    runner.search_predictions("Glasgow")
    runner.show_search_results(PARENT_ID)
    ax = plt.gcf().axes[0]
    assert len(ax.patches) == 2
    assert [t.get_text() for t in ax.texts] == ["Glasgow", "Glasgow"]

    gray_path = tmp_path / "gray.png"
    Image.open(runner.parent_df.loc[PARENT_ID, "image_path"]).convert("L").save(
        gray_path
    )
    runner.parent_df.loc[PARENT_ID, "image_path"] = str(gray_path)
    runner.show_search_results(PARENT_ID)


def test_show_search_results_unknown_id(runner_run_all):
    with pytest.raises(ValueError, match="not found in parent predictions"):
        runner_run_all.show_search_results("not-an-id.png")


@pytest.mark.parametrize("xyz_url", [None, "https://example.com/{z}/{x}/{y}.png"])
def test_explore_predictions(runner_run_all, xyz_url):
    pytest.importorskip("folium")
    runner = runner_run_all
    runner.convert_to_coords()
    m = runner.explore_predictions(
        PARENT_ID, xyz_url=xyz_url, style_kwargs={"fillOpacity": 0.5}
    )
    assert m.__class__.__name__ == "Map"
    m = runner.explore_predictions(PARENT_ID, xyz_url=xyz_url)
    assert m.__class__.__name__ == "Map"


def test_explore_predictions_errors(runner_run_all, init_dataframes):
    runner = runner_run_all
    with pytest.raises(ValueError, match="not found in geo predictions"):
        runner.explore_predictions(PARENT_ID)
    parent_df, _ = init_dataframes
    runner.parent_df = parent_df.drop(columns=["coordinates"])
    with pytest.raises(ValueError, match="only works for georeferenced results"):
        runner.explore_predictions(PARENT_ID)


@pytest.mark.parametrize("xyz_url", [None, "https://example.com/{z}/{x}/{y}.png"])
def test_explore_search_results(runner_run_all, xyz_url):
    pytest.importorskip("folium")
    runner = runner_run_all
    runner.convert_to_coords()
    runner.search_predictions("Clyde|MAP")
    m = runner.explore_search_results(PARENT_ID, xyz_url=xyz_url)
    assert m.__class__.__name__ == "Map"


def test_explore_search_results_errors(runner_run_all, init_dataframes):
    runner = runner_run_all
    with pytest.raises(ValueError, match="not found in geo predictions"):
        runner.explore_search_results(PARENT_ID)
    parent_df, _ = init_dataframes
    runner.parent_df = parent_df.drop(columns=["coordinates"])
    with pytest.raises(ValueError, match="only works for georeferenced results"):
        runner.explore_search_results(PARENT_ID)


# --- DetRecRunner post-processing of raw model outputs ---


class _FakeTensor:
    def __init__(self, array):
        self._array = np.asarray(array)

    def numpy(self):
        return self._array

    def tolist(self):
        return self._array.tolist()


class _FakeInstances:
    """Stands in for ``detectron2.structures.Instances``."""

    def __init__(self, ctrl_points, scores, recs, bd):
        self.ctrl_points = _FakeTensor(ctrl_points)
        self.scores = _FakeTensor(scores)
        self.recs = recs
        self.bd = bd

    def to(self, device):
        return self


class FakeRawOutputRunner(FakeDetRecRunner):
    """Uses the real ``DetRecRunner._get_patch_predictions`` on fake model outputs."""

    voc_size = 37
    _get_patch_predictions = DetRecRunner._get_patch_predictions

    def _ctc_decode_recognition(self, rec):
        return "".join(rec)


def _boundary(minx, miny, maxx, maxy):
    # each row is (x_top, y_top, x_bottom, y_bottom), from left to right
    xs = np.linspace(minx, maxx, 4)
    return np.column_stack([xs, np.full(4, miny), xs, np.full(4, maxy)])


def test_get_patch_predictions_from_raw_outputs(init_dataframes):
    parent_df, patch_df = init_dataframes
    runner = FakeRawOutputRunner(patch_df, parent_df)
    # two squares that touch at a corner buffer to a MultiPolygon,
    # which is replaced by its convex hull
    touching = np.array(
        [[400, 0, 400, 10], [410, 0, 410, 10], [410, 10, 410, 20], [420, 10, 420, 20]],
        dtype=float,
    )
    outputs = {
        "image_id": PATCH_A,
        "instances": _FakeInstances(
            ctrl_points=[[10, 20, 100, 20], [200, 20, 300, 20], [400, 5, 420, 15]],
            scores=[0.912, 0.5, 0.7],
            recs=["map", "reader", "x"],
            bd=[_boundary(10, 5, 100, 35), _boundary(200, 5, 300, 35), touching],
        ),
    }
    out = runner._get_patch_predictions(outputs)
    preds = out[PATCH_A]
    assert [p.text for p in preds] == ["MAP", "READER", "X"]
    assert preds[0].score == "0.91"
    assert preds[0].pixel_geometry.bounds == (10.0, 5.0, 100.0, 35.0)
    assert list(preds[0].pixel_line.coords) == [(10.0, 20.0), (100.0, 20.0)]
    assert isinstance(preds[2].pixel_geometry, Polygon)
    hull = Polygon([(400, 0), (410, 0), (420, 10), (420, 20), (410, 20), (400, 10)])
    assert preds[2].pixel_geometry.equals(hull)

    out = runner._get_patch_predictions(outputs, return_dataframe=True)
    assert isinstance(out, pd.DataFrame)
    assert isinstance(out.loc[0, "pixel_line"], LineString)
    assert not isinstance(out.loc[0, "pixel_geometry"], Point)
