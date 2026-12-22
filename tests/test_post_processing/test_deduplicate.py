from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.affinity import rotate
from shapely.geometry import Point, box

from mapreader import deduplicate_patches


def make_patches(parent_id, x0=0, y0=0, width=1000, height=1000, patch_size=100):
    """Create patches in the same way as ``patchify_all``, with smaller patches at the edges."""
    patches = {}
    for x in range(0, width, patch_size):
        for y in range(0, height, patch_size):
            max_x, max_y = min(x + patch_size, width), min(y + patch_size, height)
            patches[f"patch-{x}-{y}-{max_x}-{max_y}-#{parent_id}#.png"] = {
                "parent_id": parent_id,
                "predicted_label": "no",
                "geometry": box(x0 + x, y0 + y, x0 + max_x, y0 + max_y),
            }
    df = pd.DataFrame.from_dict(patches, orient="index")
    df.index.name = "image_id"
    return gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:27700")


@pytest.fixture
def patch_df():
    """Two maps of the same place."""
    return pd.concat([make_patches("map_1.png"), make_patches("map_2.png")])


@pytest.fixture
def parent_df():
    df = pd.DataFrame(
        {"published_date": [1890, 1910]}, index=["map_1.png", "map_2.png"]
    )
    df.index.name = "image_id"
    return df


def test_no_overlap():
    patch_df = pd.concat(
        [
            make_patches("map_1.png", width=1030, height=1010),
            make_patches("map_2.png", x0=1030),
        ]
    )
    assert len(deduplicate_patches(patch_df, keep="first")) == len(patch_df)


@pytest.mark.parametrize(
    "keep, expected",
    [("newest", "map_2.png"), ("oldest", "map_1.png"), ("first", "map_1.png")],
)
def test_keep(patch_df, parent_df, keep, expected):
    df = deduplicate_patches(patch_df, parent_df, keep=keep)
    assert isinstance(df, gpd.GeoDataFrame)
    assert df.crs == patch_df.crs
    assert len(df) == 100
    assert df["parent_id"].unique() == [expected]
    # input should be unchanged
    assert len(patch_df) == 200


@pytest.mark.parametrize("x0, y0", [(50, 50), (37, 81), (99, 1)])
def test_offset_maps(parent_df, x0, y0):
    patch_df = pd.concat(
        [
            make_patches("map_1.png", width=5000, height=5000),
            make_patches("map_2.png", x0=x0, y0=y0, width=5000, height=5000),
        ]
    )
    df = deduplicate_patches(patch_df, parent_df)
    assert (df["parent_id"] == "map_2.png").sum() == 2500
    assert df.area.sum() == pytest.approx(patch_df.union_all().area, rel=0.02)


def test_rotated_maps(parent_df):
    map_1 = make_patches("map_1.png", width=5000, height=5000)
    map_2 = make_patches("map_2.png", width=5000, height=5000)
    map_2["geometry"] = [rotate(x, 30, origin=(2500, 2500)) for x in map_2.geometry]
    patch_df = pd.concat([map_1, map_2])
    df = deduplicate_patches(patch_df, parent_df)
    assert (df["parent_id"] == "map_2.png").sum() == 2500
    assert df.area.sum() == pytest.approx(patch_df.union_all().area, rel=0.02)


def test_only_kept_patches_remove_others():
    # map_1 covers the centre of map_2, which covers the centre of map_3
    patch_df = pd.concat(
        [
            make_patches("map_1.png", width=100, height=100),
            make_patches("map_2.png", x0=40, width=100, height=100),
            make_patches("map_3.png", x0=80, width=100, height=100),
        ]
    )
    df = deduplicate_patches(patch_df, keep="first")
    assert df["parent_id"].tolist() == ["map_1.png", "map_3.png"]


@pytest.mark.parametrize("shift, expected", [(10, 100), (60, 110)])
def test_square_cuts(shift, expected):
    # last column of patches is moved back to fit within the parent image
    edge = make_patches("map_1.png", x0=900 + shift, width=100)
    edge.index = "edge-" + edge.index
    patch_df = pd.concat([make_patches("map_1.png"), edge])
    df = deduplicate_patches(patch_df, keep="first")
    assert len(df) == expected
    assert make_patches("map_1.png").index.isin(df.index).all()


def test_dates_in_patch_df(patch_df):
    patch_df["year"] = np.where(patch_df["parent_id"] == "map_1.png", "1910", "1890")
    df = deduplicate_patches(patch_df, date_col="year")
    assert df["parent_id"].unique() == ["map_1.png"]


@pytest.mark.parametrize("keep", ["newest", "oldest"])
def test_missing_date(patch_df, parent_df, keep, capsys):
    parent_df["published_date"] = pd.array([None, 1910], dtype="Int64")
    df = deduplicate_patches(patch_df, parent_df, keep=keep)
    assert df["parent_id"].unique() == ["map_2.png"]
    assert "1 parent images have no date" in capsys.readouterr().out


def test_same_date(patch_df, parent_df):
    parent_df["published_date"] = 1890
    df = deduplicate_patches(patch_df, parent_df)
    assert df["parent_id"].unique() == ["map_1.png"]


def test_parent_df_name_col(patch_df, parent_df):
    # e.g. metadata.csv saved when downloading maps
    parent_df = parent_df.rename_axis("name").reset_index()
    df = deduplicate_patches(patch_df, parent_df)
    assert df["parent_id"].unique() == ["map_2.png"]


@pytest.mark.parametrize("suffix", ["csv", "tsv", "geojson"])
def test_load_from_file(patch_df, parent_df, tmp_path, suffix):
    patch_df = patch_df.to_crs("EPSG:4326")
    patch_file = tmp_path / f"patch_df.{suffix}"
    delimiter = "\t" if suffix == "tsv" else ","
    if suffix == "geojson":
        patch_df.to_file(patch_file, driver="GeoJSON", engine="pyogrio")
    else:
        patch_df.to_csv(patch_file, sep=delimiter)
    parent_df.to_csv(tmp_path / "parent_df.csv", sep=delimiter)

    df = deduplicate_patches(
        patch_file, str(tmp_path / "parent_df.csv"), delimiter=delimiter
    )
    assert len(df) == 100
    assert df["parent_id"].unique() == ["map_2.png"]
    assert df.index.name == "image_id"


def test_errors(patch_df, parent_df):
    with pytest.raises(ValueError, match="``keep`` must be one of"):
        deduplicate_patches(patch_df, parent_df, keep="fake")
    with pytest.raises(ValueError, match="``patch_df`` must be a path"):
        deduplicate_patches(["fake"])
    with pytest.raises(ValueError, match="must be georeferenced"):
        deduplicate_patches(pd.DataFrame(patch_df.drop(columns="geometry")))
    with pytest.raises(ValueError, match="must contain a 'parent_id' column"):
        deduplicate_patches(patch_df.drop(columns="parent_id"))
    with pytest.raises(ValueError, match="missing a 'parent_id'"):
        deduplicate_patches(patch_df.assign(parent_id=None))
    with pytest.raises(ValueError, match="must be polygons"):
        deduplicate_patches(patch_df.set_geometry([Point(0, 0)] * len(patch_df)))


def test_date_errors(patch_df, parent_df):
    with pytest.raises(ValueError, match="not found in ``patch_df``"):
        deduplicate_patches(patch_df)
    with pytest.raises(ValueError, match="not found in ``parent_df``"):
        deduplicate_patches(patch_df, parent_df, date_col="fake")
    with pytest.raises(ValueError, match="repeated image IDs"):
        deduplicate_patches(patch_df, pd.concat([parent_df, parent_df]))
    with pytest.raises(ValueError, match="No dates found"):
        deduplicate_patches(patch_df, parent_df.assign(published_date="fake"))
