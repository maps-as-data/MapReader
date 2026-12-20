"""Helpers to create and check the metadata file used by ``SheetDownloader``.

``SheetDownloader`` needs a GeoJSON file describing the map sheets in a
tile layer. These helpers build that file from data you may already have
(e.g. a shapefile or GeoJSON of sheet outlines) or from a regular grid, and
check an existing file for problems.
"""

from __future__ import annotations

import os
import re

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

# field names read by SheetDownloader
ID_COL = "id"
NAME_COL = "IMAGE"
URL_COL = "IMAGEURL"
DATE_COL = "published_date"

_UNSAFE_CHARS = re.compile(r'[\\/:*?"<>|\s]+')
_POLYGON_TYPES = {"Polygon", "MultiPolygon"}


def validate_sheet_metadata(metadata: str | gpd.GeoDataFrame) -> list[str]:
    """
    Check a sheet metadata file (or GeoDataFrame) for problems that would
    stop ``SheetDownloader`` from querying or downloading map sheets.

    Parameters
    ----------
    metadata : str or geopandas.GeoDataFrame
        Path to a metadata file (e.g. ``metadata.json``) or a GeoDataFrame
        already loaded from one.

    Returns
    -------
    list of str
        A description of each problem found. An empty list means the
        metadata can be used with ``SheetDownloader``.
    """
    if isinstance(metadata, str):
        metadata = gpd.read_file(metadata, engine="pyogrio")
    if not isinstance(metadata, gpd.GeoDataFrame):
        raise ValueError(
            "[ERROR] Please pass ``metadata`` as a file path or a GeoDataFrame."
        )

    problems = []

    if len(metadata) == 0:
        return ["The metadata contains no map sheets."]

    if metadata.crs is None:
        problems.append("No CRS is defined. It must be EPSG:4326 (WGS84).")
    elif metadata.crs.to_string() != "EPSG:4326":
        problems.append(
            f"The CRS is {metadata.crs.to_string()}. It must be EPSG:4326 (WGS84)."
        )

    missing_geom = metadata.geometry.isna() | metadata.geometry.is_empty
    if missing_geom.any():
        problems.append(f"{missing_geom.sum()} map sheet(s) have no geometry.")
    geom_types = set(metadata.geometry[~missing_geom].geom_type)
    if not geom_types.issubset(_POLYGON_TYPES):
        problems.append(
            f"Geometries must be Polygons or MultiPolygons, found: {sorted(geom_types - _POLYGON_TYPES)}."
        )

    if NAME_COL not in metadata.columns:
        problems.append(
            f"No ``{NAME_COL}`` field. It is used to name the downloaded map sheets."
        )
    else:
        n_missing = metadata[NAME_COL].isna().sum()
        if n_missing:
            problems.append(f"{n_missing} map sheet(s) have no ``{NAME_COL}``.")

    return problems


def create_sheet_metadata(
    source: str | gpd.GeoDataFrame,
    output_path: str | None = None,
    name_col: str | None = None,
    url_col: str | None = None,
    date_col: str | None = None,
    crs: str | None = None,
    keep_columns: bool | list[str] = True,
    id_prefix: str = "sheet",
    overwrite: bool = False,
) -> gpd.GeoDataFrame:
    """
    Create a metadata file for ``SheetDownloader`` from a file (or
    GeoDataFrame) of map sheet outlines.

    The source can be any vector file GeoPandas can read (e.g. GeoJSON,
    shapefile, GeoPackage), with one polygon per map sheet. The result is
    reprojected to EPSG:4326 and given the fields ``SheetDownloader`` reads:

    - ``id``: a sheet number, used by the ``*_by_wfs_ids`` methods.
    - ``IMAGE``: a name, used to name the downloaded map sheet.
    - ``IMAGEURL``: a link to the sheet (if ``url_col`` is given).
    - ``published_date``: the publication year (if ``date_col`` is given).

    Parameters
    ----------
    source : str or geopandas.GeoDataFrame
        Path to the file of map sheet outlines, or a GeoDataFrame.
    output_path : str, optional
        Where to save the metadata as GeoJSON (e.g. ``"metadata.json"``).
        If ``None``, nothing is saved.
    name_col : str, optional
        Column with a name for each sheet (e.g. a sheet number or image ID).
        If ``None``, sheets are named ``<id_prefix>_1``, ``<id_prefix>_2``, etc.
        Characters that are not safe in file names are replaced with ``_``.
        Names should be unique; if several sheets share a name (e.g. one
        image covering several sheet outlines), their downloads are saved
        with ``_1``, ``_2``, etc. added.
    url_col : str, optional
        Column with a link to each sheet (e.g. a catalogue record).
    date_col : str, optional
        Column with each sheet's publication date. A year is taken from
        numbers (``1896``), dates or text containing a four-digit year
        (``"1896-05-01"``, ``"Published 1896"``).
    crs : str, optional
        The CRS of ``source``, used only if ``source`` does not define one
        (e.g. ``"EPSG:27700"``).
    keep_columns : bool or list of str, optional
        Whether to keep the other columns of ``source`` (``True``), drop them
        (``False``), or keep only the ones listed. By default ``True``.
    id_prefix : str, optional
        Prefix used for the ``id`` field (and for names if ``name_col`` is
        ``None``), by default ``"sheet"``.
    overwrite : bool, optional
        Whether to overwrite ``output_path`` if it exists, by default ``False``.

    Returns
    -------
    geopandas.GeoDataFrame
        The metadata.

    Examples
    --------
    >>> from mapreader import create_sheet_metadata, SheetDownloader
    >>> create_sheet_metadata(
    ...     "sheet_index.shp",
    ...     output_path="metadata.json",
    ...     name_col="SHEET_NO",
    ...     url_col="CATALOGUE",
    ...     date_col="YEAR",
    ... )
    >>> my_ts = SheetDownloader("metadata.json", "https://example.org/{z}/{x}/{y}.png")
    """
    if output_path is not None and os.path.exists(output_path) and not overwrite:
        raise FileExistsError(
            f"[ERROR] {output_path} already exists. Set ``overwrite=True`` to replace it."
        )

    if isinstance(source, str):
        gdf = gpd.read_file(source, engine="pyogrio")
    elif isinstance(source, gpd.GeoDataFrame):
        gdf = source.copy()
    else:
        raise ValueError(
            "[ERROR] Please pass ``source`` as a file path or a GeoDataFrame."
        )

    for arg, col in {
        "name_col": name_col,
        "url_col": url_col,
        "date_col": date_col,
    }.items():
        if col is not None and col not in gdf.columns:
            raise ValueError(f"[ERROR] ``{arg}`` column '{col}' not found in source.")

    # crs
    if gdf.crs is None:
        if crs is None:
            raise ValueError(
                "[ERROR] The source has no CRS. Please pass the CRS of your coordinates as ``crs`` (e.g. ``crs='EPSG:27700'``)."
            )
        gdf = gdf.set_crs(crs)

    # geometry
    missing_geom = gdf.geometry.isna() | gdf.geometry.is_empty
    if missing_geom.any():
        print(f"[INFO] Dropping {missing_geom.sum()} sheet(s) with no geometry.")
        gdf = gdf[~missing_geom]
    if len(gdf) == 0:
        raise ValueError("[ERROR] The source contains no map sheets.")
    geom_types = set(gdf.geom_type)
    if not geom_types.issubset(_POLYGON_TYPES):
        raise ValueError(
            f"[ERROR] Map sheets must be Polygons or MultiPolygons, found: {sorted(geom_types - _POLYGON_TYPES)}."
        )
    gdf = gdf.to_crs("EPSG:4326").reset_index(drop=True)

    # build output fields
    out = pd.DataFrame(index=gdf.index)
    out[ID_COL] = [f"{id_prefix}.{i}" for i in range(1, len(gdf) + 1)]
    out[NAME_COL] = _make_names(gdf, name_col, id_prefix)
    if url_col is not None:
        out[URL_COL] = gdf[url_col].astype("string")
    if date_col is not None:
        out[DATE_COL] = pd.array([_to_year(x) for x in gdf[date_col]], dtype="Int64")
        n_missing = out[DATE_COL].isna().sum()
        if n_missing == len(out):
            raise ValueError(
                f"[ERROR] No years found in '{date_col}'. Please check your ``date_col``."
            )
        if n_missing:
            print(f"[INFO] {n_missing} sheet(s) have no publication year.")

    # other columns
    geom_name = gdf.geometry.name
    others = [c for c in gdf.columns if c != geom_name]
    if keep_columns is True:
        keep = others
    elif keep_columns is False:
        keep = []
    else:
        missing = [c for c in keep_columns if c not in others]
        if missing:
            raise ValueError(f"[ERROR] Columns not found in source: {missing}.")
        keep = list(keep_columns)
    for col in keep:
        if col in out.columns:
            if col in (name_col, url_col, date_col):
                continue  # already copied into the output field
            print(f"[INFO] Renaming source column '{col}' to 'source_{col}'.")
            out[f"source_{col}"] = gdf[col]
        else:
            out[col] = gdf[col]

    metadata = gpd.GeoDataFrame(out, geometry=gdf.geometry.values, crs="EPSG:4326")

    problems = validate_sheet_metadata(metadata)
    if problems:
        raise ValueError("[ERROR] " + " ".join(problems))

    if output_path is not None:
        if os.path.exists(output_path):
            os.remove(output_path)  # GeoJSON driver cannot overwrite in place
        metadata.to_file(output_path, driver="GeoJSON", engine="pyogrio")
        print(f"[INFO] Saved metadata for {len(metadata)} map sheets to {output_path}.")

    return metadata


def create_grid_sheet_metadata(
    bounds: tuple[float, float, float, float],
    cell_size: float | tuple[float, float],
    output_path: str | None = None,
    crs: str = "EPSG:4326",
    id_prefix: str = "sheet",
    overwrite: bool = False,
) -> gpd.GeoDataFrame:
    """
    Create a metadata file for ``SheetDownloader`` by splitting an area into
    a regular grid of "sheets".

    Use this when a tile layer has no sheet index: each grid cell is treated
    as one map sheet.

    Parameters
    ----------
    bounds : tuple of float
        The area to cover as ``(min_x, min_y, max_x, max_y)``, in the units of
        ``crs`` (for EPSG:4326, ``(min_lon, min_lat, max_lon, max_lat)``).
    cell_size : float or tuple of float
        Size of each cell in the units of ``crs``, either one value for square
        cells or ``(width, height)``. Cells on the right and bottom edges are
        cut to fit ``bounds``.
    output_path : str, optional
        Where to save the metadata as GeoJSON. If ``None``, nothing is saved.
    crs : str, optional
        The CRS of ``bounds`` and ``cell_size``, by default ``"EPSG:4326"``.
        Use a projected CRS (e.g. ``"EPSG:27700"``) to make cells in metres.
    id_prefix : str, optional
        Prefix for sheet names, by default ``"sheet"``. Sheets are named
        ``<id_prefix>_r<row>_c<col>``, counting rows from the top.
    overwrite : bool, optional
        Whether to overwrite ``output_path`` if it exists, by default ``False``.

    Returns
    -------
    geopandas.GeoDataFrame
        The metadata.

    Examples
    --------
    >>> from mapreader import create_grid_sheet_metadata
    >>> create_grid_sheet_metadata(
    ...     bounds=(-3.3, 55.9, -3.1, 56.0),
    ...     cell_size=0.05,
    ...     output_path="metadata.json",
    ... )
    """
    min_x, min_y, max_x, max_y = bounds
    if min_x >= max_x or min_y >= max_y:
        raise ValueError(
            "[ERROR] ``bounds`` must be (min_x, min_y, max_x, max_y) with min < max."
        )
    if isinstance(cell_size, (int, float)):
        width = height = cell_size
    else:
        width, height = cell_size
    if width <= 0 or height <= 0:
        raise ValueError("[ERROR] ``cell_size`` must be positive.")

    # count cells with a tolerance so float error doesn't add a sliver row/column
    n_cols = int(np.ceil((max_x - min_x) / width - 1e-9))
    n_rows = int(np.ceil((max_y - min_y) / height - 1e-9))
    xs = min_x + width * np.arange(n_cols)
    ys = max_y - height * np.arange(n_rows)
    n_cells = len(xs) * len(ys)
    if n_cells > 10_000:
        print(f"[WARNING] Creating {n_cells} grid cells.")

    names, cells = [], []
    for row, top in enumerate(ys):
        for col, left in enumerate(xs):
            right = min(left + width, max_x)
            bottom = max(top - height, min_y)
            names.append(f"{id_prefix}_r{row}_c{col}")
            cells.append(box(left, bottom, right, top))

    grid = gpd.GeoDataFrame({"name": names}, geometry=cells, crs=crs)
    return create_sheet_metadata(
        grid,
        output_path=output_path,
        name_col="name",
        keep_columns=False,
        id_prefix=id_prefix,
        overwrite=overwrite,
    )


def _make_names(gdf: gpd.GeoDataFrame, name_col: str | None, id_prefix: str) -> list:
    if name_col is None:
        return [f"{id_prefix}_{i}" for i in range(1, len(gdf) + 1)]

    names = gdf[name_col]
    if names.isna().any():
        raise ValueError(
            f"[ERROR] {names.isna().sum()} sheet(s) have no value in '{name_col}'."
        )
    names = names.astype(str).str.strip()
    safe = names.str.replace(_UNSAFE_CHARS, "_", regex=True)
    if (safe != names).any():
        print(
            f"[INFO] Replaced characters that are not safe in file names in {(safe != names).sum()} name(s)."
        )
    dupes = safe[safe.duplicated(keep=False)].unique()
    if len(dupes):
        print(
            f"[INFO] Some names in '{name_col}' are used by more than one sheet: {_preview(dupes)}. "
            "Downloads of these sheets will have _1, _2, etc. added to their file names."
        )
    return safe.tolist()


def _to_year(x) -> int | None:
    if x is None or (not isinstance(x, str) and pd.isna(x)):
        return None
    if isinstance(x, (pd.Timestamp, np.datetime64)) or hasattr(x, "year"):
        return pd.Timestamp(x).year
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return int(x) if float(x).is_integer() else None
    years = re.findall(r"(?<!\d)(\d{4})(?!\d)", str(x))
    return int(years[0]) if years else None


def _preview(values, n: int = 5) -> str:
    values = [str(v) for v in values]
    more = f" (and {len(values) - n} more)" if len(values) > n else ""
    return ", ".join(values[:n]) + more
