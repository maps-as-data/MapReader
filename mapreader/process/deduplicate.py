#!/usr/bin/env python
from __future__ import annotations

import pathlib
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from mapreader.utils.load_frames import get_load_function


def deduplicate_patches(
    patch_df: gpd.GeoDataFrame | str | pathlib.Path,
    parent_df: pd.DataFrame | gpd.GeoDataFrame | str | pathlib.Path | None = None,
    keep: str = "newest",
    date_col: str = "published_date",
    delimiter: str = ",",
) -> gpd.GeoDataFrame:
    """Remove patches which cover the same ground as another patch, so that each place is only counted once.

    A patch is removed if its centre falls on a patch from a preferred parent image.

    Parameters
    ----------
    patch_df : gpd.GeoDataFrame | str | pathlib.Path
        The georeferenced patches (usually with predictions), or the path to a CSV/TSV/etc, Excel or JSON/GeoJSON file containing them.
    parent_df : pd.DataFrame | gpd.GeoDataFrame | str | pathlib.Path | None, optional
        The parent images, or the path to a file containing them. Used to look up the date of each parent image.
        Not needed if ``date_col`` is a column in ``patch_df`` or if ``keep="first"``. By default None.
    keep : str, optional
        Which parent image to prefer where parent images overlap.
        Options are "newest", "oldest" or "first" (i.e. the parent image which appears first in ``patch_df``), by default "newest".
    date_col : str, optional
        The column containing the year each parent image was published, by default "published_date".
    delimiter : str, optional
        The delimiter used in the CSV file(s), by default ",".

    Returns
    -------
    gpd.GeoDataFrame
        A copy of ``patch_df`` without the repeated patches.

    Notes
    -----
    Parent images with the same date are preferred in the order they appear in ``patch_df``.
    Parent images without a date are only used where there is no dated alternative.

    Within a parent image, patches can overlap if they were created using ``square_cuts=True``. In this case, the patch which appears first in ``patch_df`` is kept.

    Patches which only partly overlap are both kept if neither centre falls on the other patch.
    """
    if keep not in ["newest", "oldest", "first"]:
        raise ValueError(
            '[ERROR] ``keep`` must be one of "newest", "oldest" or "first".'
        )

    patch_df = _load_df(patch_df, "patch_df", delimiter)
    if not isinstance(patch_df, gpd.GeoDataFrame):
        raise ValueError(
            "[ERROR] ``patch_df`` must be georeferenced (i.e. have a geometry column)."
        )
    if "parent_id" not in patch_df.columns:
        raise ValueError("[ERROR] ``patch_df`` must contain a 'parent_id' column.")
    if patch_df["parent_id"].isna().any():
        raise ValueError("[ERROR] Some patches are missing a 'parent_id'.")
    if not patch_df.geom_type.dropna().isin(["Polygon", "MultiPolygon"]).all():
        raise ValueError("[ERROR] The geometries in ``patch_df`` must be polygons.")

    if keep == "first":
        dates = np.zeros(len(patch_df))
    else:
        dates = _get_dates(patch_df, parent_df, date_col, delimiter)
        if keep == "oldest":
            dates = -dates

    # order patches from most to least preferred, missing dates are sorted last
    parent_order = pd.factorize(patch_df["parent_id"])[0]
    order = np.lexsort((np.arange(len(patch_df)), parent_order, -dates))
    rank = np.empty(len(patch_df), dtype=int)
    rank[order] = np.arange(len(patch_df))

    # find which patches the centre of each patch falls on
    centres = shapely.centroid(patch_df.geometry.values)
    centre_ids, patch_ids = patch_df.sindex.query(centres, predicate="intersects")
    is_preferred = rank[patch_ids] < rank[centre_ids]
    centre_ids, patch_ids = centre_ids[is_preferred], patch_ids[is_preferred]

    # work from most to least preferred, so that only patches which are kept can remove others
    to_keep = np.ones(len(patch_df), dtype=bool)
    for i in np.argsort(rank[centre_ids]):
        if to_keep[patch_ids[i]]:
            to_keep[centre_ids[i]] = False

    print(f"[INFO] Removed {(~to_keep).sum()} of {len(patch_df)} patches.")
    return patch_df[to_keep].copy()


def _load_df(df, name: str, delimiter: str) -> pd.DataFrame | gpd.GeoDataFrame:
    """Load a DataFrame/GeoDataFrame if a file path is passed."""
    if isinstance(df, (str, pathlib.Path)):
        print(f'[INFO] Reading "{df}"')
        load_func = get_load_function(df)
        if re.search(r"\..?sv$", str(df)):
            return load_func(df, delimiter=delimiter)
        return load_func(df)

    if not isinstance(df, pd.DataFrame):
        raise ValueError(
            f"[ERROR] ``{name}`` must be a path to a CSV/TSV/etc, Excel or JSON/GeoJSON file, a pandas DataFrame or a geopandas GeoDataFrame."
        )
    return df


def _get_dates(
    patch_df: gpd.GeoDataFrame,
    parent_df: pd.DataFrame | gpd.GeoDataFrame | str | pathlib.Path | None,
    date_col: str,
    delimiter: str,
) -> np.ndarray:
    """Get the date of the parent image of each patch, as numbers."""
    if parent_df is not None:
        parent_df = _load_df(parent_df, "parent_df", delimiter)
        if date_col not in parent_df.columns:
            raise ValueError(f"[ERROR] '{date_col}' not found in ``parent_df``.")

        if parent_df.index.name != "image_id":
            for col in ["image_id", "name"]:
                if col in parent_df.columns:
                    parent_df = parent_df.set_index(col)
                    break
        if parent_df.index.has_duplicates:
            raise ValueError("[ERROR] ``parent_df`` contains repeated image IDs.")
        dates = patch_df["parent_id"].map(parent_df[date_col])
    elif date_col in patch_df.columns:
        dates = patch_df[date_col]
    else:
        raise ValueError(
            f"[ERROR] '{date_col}' not found in ``patch_df``. Pass ``parent_df`` to look up dates, or use ``keep=\"first\"`` to ignore them."
        )

    dates = pd.to_numeric(dates, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    n_missing = patch_df["parent_id"][np.isnan(dates)].nunique()
    if len(dates) and np.isnan(dates).all():
        raise ValueError(
            f"[ERROR] No dates found in '{date_col}'. Dates should be years, e.g. 1898."
        )
    if n_missing:
        print(
            f"[WARNING] {n_missing} parent images have no date, so will only be used where there is no dated alternative."
        )
    return dates
