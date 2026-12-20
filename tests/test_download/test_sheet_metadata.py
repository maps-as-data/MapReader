from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import LineString, box

from mapreader import (
    SheetDownloader,
    create_grid_sheet_metadata,
    create_sheet_metadata,
    validate_sheet_metadata,
)

DOWNLOAD_URL = (
    "https://mapseries-tilesets.s3.amazonaws.com/1inch_2nd_ed/{z}/{x}/{y}.png"
)


@pytest.fixture
def sample_dir():
    return Path(__file__).resolve().parent.parent / "sample_files"


@pytest.fixture
def sheets():
    """Three sheet outlines in British National Grid, as a library index might provide."""
    return gpd.GeoDataFrame(
        {
            "SHEET_NO": ["12", "13/NE", "14"],
            "LINK": ["https://example.org/12", "https://example.org/13", None],
            "DATE": ["1896-05-01", 1902, "unknown"],
            "COUNTY": ["Fife", "Fife", "Angus"],
            "id": [101, 102, 103],
        },
        geometry=[
            box(300000, 700000, 310000, 710000),
            box(310000, 700000, 320000, 710000),
            box(320000, 700000, 330000, 710000),
        ],
        crs="EPSG:27700",
    )


def test_create_sheet_metadata(sheets):
    md = create_sheet_metadata(
        sheets, name_col="SHEET_NO", url_col="LINK", date_col="DATE"
    )
    assert md.crs.to_string() == "EPSG:4326"
    assert md["id"].tolist() == ["sheet.1", "sheet.2", "sheet.3"]
    assert md["IMAGE"].tolist() == ["12", "13_NE", "14"]  # "/" not safe in file names
    assert md["IMAGEURL"].tolist()[:2] == [
        "https://example.org/12",
        "https://example.org/13",
    ]
    assert pd.isna(md["IMAGEURL"].iloc[2])
    assert md["published_date"].tolist()[:2] == [1896, 1902]
    assert pd.isna(md["published_date"].iloc[2])
    # other columns kept, clashing "id" renamed
    assert md["COUNTY"].tolist() == ["Fife", "Fife", "Angus"]
    assert md["source_id"].tolist() == [101, 102, 103]
    assert validate_sheet_metadata(md) == []


def test_create_sheet_metadata_defaults(sheets):
    md = create_sheet_metadata(sheets, keep_columns=False, id_prefix="os")
    assert md["IMAGE"].tolist() == ["os_1", "os_2", "os_3"]
    assert md["id"].tolist() == ["os.1", "os.2", "os.3"]
    assert set(md.columns) == {"id", "IMAGE", "geometry"}


def test_create_sheet_metadata_keep_list(sheets):
    md = create_sheet_metadata(sheets, keep_columns=["COUNTY"])
    assert set(md.columns) == {"id", "IMAGE", "COUNTY", "geometry"}


def test_create_sheet_metadata_from_file(sheets, tmp_path):
    src = tmp_path / "index.gpkg"
    sheets.to_file(src, engine="pyogrio")
    out = tmp_path / "metadata.json"
    create_sheet_metadata(
        str(src), output_path=str(out), name_col="SHEET_NO", date_col="DATE"
    )

    sd = SheetDownloader(str(out), DOWNLOAD_URL)
    assert len(sd) == 3
    assert sd.crs == "EPSG:4326"
    sd.extract_wfs_id_nos()
    assert sd.metadata["wfs_id_no"].tolist() == [1, 2, 3]
    sd.extract_published_dates()  # uses published_date, no WFS_TITLE needed
    assert sd.metadata["published_date"].tolist()[:2] == [1896, 1902]
    sd.get_grid_bb()
    sd.query_map_sheets_by_string("Angus", columns="COUNTY")
    assert sd.found_queries["IMAGE"].tolist() == ["14"]
    sd.print_found_queries()  # no IMAGEURL field


def test_create_sheet_metadata_overwrite(sheets, tmp_path):
    out = tmp_path / "metadata.json"
    create_sheet_metadata(sheets, output_path=str(out))
    with pytest.raises(FileExistsError):
        create_sheet_metadata(sheets, output_path=str(out))
    md = create_sheet_metadata(sheets.iloc[:2], output_path=str(out), overwrite=True)
    assert len(gpd.read_file(out)) == len(md) == 2


def test_create_sheet_metadata_no_crs(sheets):
    no_crs = sheets.set_crs(None, allow_override=True)
    with pytest.raises(ValueError, match="no CRS"):
        create_sheet_metadata(no_crs)
    md = create_sheet_metadata(no_crs, crs="EPSG:27700")
    assert md.geometry.equals(create_sheet_metadata(sheets).geometry)


def test_create_sheet_metadata_errors(sheets):
    with pytest.raises(ValueError, match="not found"):
        create_sheet_metadata(sheets, name_col="FAKE")
    with pytest.raises(ValueError, match="not found"):
        create_sheet_metadata(sheets, keep_columns=["FAKE"])
    with pytest.raises(ValueError, match="No years"):
        create_sheet_metadata(sheets, date_col="COUNTY")
    with pytest.raises(ValueError, match="file path or a GeoDataFrame"):
        create_sheet_metadata(10)

    lines = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 1)])], crs="EPSG:4326")
    with pytest.raises(ValueError, match="Polygons or MultiPolygons"):
        create_sheet_metadata(lines)

    missing_name = sheets.copy()
    missing_name.loc[0, "SHEET_NO"] = None
    with pytest.raises(ValueError, match="no value"):
        create_sheet_metadata(missing_name, name_col="SHEET_NO")


def test_create_sheet_metadata_drops_empty_geometry(sheets):
    sheets.loc[1, "geometry"] = None
    md = create_sheet_metadata(sheets, name_col="SHEET_NO")
    assert md["IMAGE"].tolist() == ["12", "14"]


def test_create_sheet_metadata_duplicate_names(sheets, capsys):
    md = create_sheet_metadata(sheets, name_col="COUNTY")
    assert md["IMAGE"].tolist() == ["Fife", "Fife", "Angus"]
    assert "more than one sheet" in capsys.readouterr().out


def test_create_grid_sheet_metadata():
    md = create_grid_sheet_metadata((-3.3, 55.9, -3.1, 56.0), cell_size=0.1)
    assert len(md) == 2
    assert md["IMAGE"].tolist() == ["sheet_r0_c0", "sheet_r0_c1"]
    assert md.total_bounds.round(6).tolist() == [-3.3, 55.9, -3.1, 56.0]

    md = create_grid_sheet_metadata((0, 0, 1, 0.5), cell_size=(0.4, 0.3))
    assert len(md) == 6  # 3 columns x 2 rows, edge cells clipped
    assert md.total_bounds.round(6).tolist() == [0, 0, 1, 0.5]
    assert md.iloc[0].geometry.bounds[3] == pytest.approx(0.5)  # row 0 at top


def test_create_grid_sheet_metadata_projected():
    md = create_grid_sheet_metadata(
        (300000, 700000, 320000, 710000), cell_size=10000, crs="EPSG:27700"
    )
    assert len(md) == 2
    assert md.crs.to_string() == "EPSG:4326"


def test_create_grid_sheet_metadata_errors():
    with pytest.raises(ValueError, match="min < max"):
        create_grid_sheet_metadata((1, 0, 0, 1), 0.1)
    with pytest.raises(ValueError, match="positive"):
        create_grid_sheet_metadata((0, 0, 1, 1), 0)


def test_validate_sheet_metadata(sample_dir):
    assert validate_sheet_metadata(f"{sample_dir}/test_json.json") == []
    problems = validate_sheet_metadata(f"{sample_dir}/test_json_epsg3857.json")
    assert len(problems) == 1 and "EPSG:3857" in problems[0]

    md = gpd.read_file(f"{sample_dir}/test_json.json").drop(columns="IMAGE")
    assert any("IMAGE" in p for p in validate_sheet_metadata(md))
    assert validate_sheet_metadata(md.iloc[:0]) == [
        "The metadata contains no map sheets."
    ]


def test_sheet_downloader_warns_on_bad_metadata(sample_dir, capsys):
    SheetDownloader(f"{sample_dir}/test_json_epsg3857.json", DOWNLOAD_URL)
    assert "[WARNING] The CRS is EPSG:3857" in capsys.readouterr().out


def test_extract_published_dates_no_source(sheets, tmp_path):
    out = tmp_path / "metadata.json"
    create_sheet_metadata(sheets, output_path=str(out))
    sd = SheetDownloader(str(out), DOWNLOAD_URL)
    with pytest.raises(ValueError, match="date_col"):
        sd.extract_published_dates()
