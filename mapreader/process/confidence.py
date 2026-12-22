#!/usr/bin/env python
from __future__ import annotations

import pathlib
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mapreader.utils.load_frames import get_load_function


def summarise_confidence(
    patch_df: pd.DataFrame | str | pathlib.Path,
    labels: str | list | None = None,
    min_conf: float = 0.8,
    min_patches: int = 50,
    delimiter: str = ",",
) -> pd.DataFrame:
    """Summarise the confidence of the predictions on each parent image, to help decide which ones to check.

    Parameters
    ----------
    patch_df : pd.DataFrame | str | pathlib.Path
        The patches and their predictions, or the path to a CSV/TSV/etc, Excel or JSON/GeoJSON file containing them.
    labels : str | list | None, optional
        The predicted label(s) to include. If None, all patches are included. By default None.
    min_conf : float, optional
        Patches with confidence scores below this value are counted as uncertain, by default 0.8.
    min_patches : int, optional
        Parent images with fewer patches than this (after selecting ``labels``) are left out, as their shares are unreliable. By default 50.
    delimiter : str, optional
        The delimiter used in the CSV file, by default ",".

    Returns
    -------
    pd.DataFrame
        One row per parent image, starting with those with the highest share of uncertain patches.
        Columns are "n_patches", "n_uncertain", "share_uncertain" and "mean_conf".

    Notes
    -----
    High confidence does not mean that a prediction is correct. To measure accuracy, you will need labelled test patches.
    """
    patch_df = _get_predictions(patch_df, ["parent_id", "conf"], labels, delimiter)

    grouped = (
        patch_df.assign(uncertain=patch_df["conf"] < min_conf)
        .groupby("parent_id")
        .agg(
            n_patches=("conf", "size"),
            n_uncertain=("uncertain", "sum"),
            share_uncertain=("uncertain", "mean"),
            mean_conf=("conf", "mean"),
        )
    )

    too_few = grouped["n_patches"] < min_patches
    if too_few.any():
        print(
            f"[INFO] Leaving out {too_few.sum()} of {len(grouped)} parent images with fewer than {min_patches} patches."
        )
    return grouped[~too_few].sort_values(
        ["share_uncertain", "n_patches"], ascending=False, kind="stable"
    )


def plot_confidence(
    patch_df: pd.DataFrame | str | pathlib.Path,
    labels: str | list | None = None,
    min_conf: float | None = None,
    delimiter: str = ",",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot the share of patches at each level of confidence.

    Parameters
    ----------
    patch_df : pd.DataFrame | str | pathlib.Path
        The patches and their predictions, or the path to a CSV/TSV/etc, Excel or JSON/GeoJSON file containing them.
    labels : str | list | None, optional
        The predicted label(s) to include. If None, all patches are included. By default None.
    min_conf : float | None, optional
        If passed, mark this value and show the share of patches below it, by default None.
    delimiter : str, optional
        The delimiter used in the CSV file, by default ",".
    ax : plt.Axes | None, optional
        The axes to plot on. If None, a new figure is created. By default None.

    Returns
    -------
    plt.Axes
        The axes containing the plot.
    """
    patch_df = _get_predictions(patch_df, ["conf"], labels, delimiter)
    conf = patch_df["conf"].to_numpy(dtype=float)

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    # start at the bin containing the lowest confidence
    first_bin = min(int(conf.min() * 20), 19)
    ax.hist(
        conf,
        bins=np.arange(first_bin, 21) / 20,
        weights=np.full(len(conf), 100 / len(conf)),
        color="#2a78d6",
        edgecolor="white",
    )
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Share of patches (%)")
    ax.set_xlim(first_bin / 20, 1)
    ax.spines[["top", "right"]].set_visible(False)

    if labels is None:
        title = "All patches"
    else:
        title = ", ".join([labels] if isinstance(labels, str) else map(str, labels))
    title = f"{title} (n = {len(conf):,})"
    if min_conf is not None:
        ax.axvline(min_conf, color="black", linestyle="--", linewidth=1)
        title = f"{title}\n{(conf < min_conf).mean():.1%} below {min_conf}"
    ax.set_title(title, loc="left")
    return ax


def _get_predictions(
    patch_df: pd.DataFrame | str | pathlib.Path,
    required_columns: list,
    labels: str | list | None,
    delimiter: str,
) -> pd.DataFrame:
    """Load the predictions if needed, check them, and select the chosen labels."""
    if isinstance(patch_df, (str, pathlib.Path)):
        print(f'[INFO] Reading "{patch_df}"')
        load_func = get_load_function(patch_df)
        if re.search(r"\..?sv$", str(patch_df)):
            patch_df = load_func(patch_df, delimiter=delimiter)
        else:
            patch_df = load_func(patch_df)

    if not isinstance(patch_df, pd.DataFrame):
        raise ValueError(
            "[ERROR] ``patch_df`` must be a path to a CSV/TSV/etc, Excel or JSON/GeoJSON file, a pandas DataFrame or a geopandas GeoDataFrame."
        )

    if labels is not None:
        required_columns = [*required_columns, "predicted_label"]
    if not all([col in patch_df.columns for col in required_columns]):
        raise ValueError(
            f"[ERROR] Your dataframe must contain the following columns: {required_columns}."
        )

    if labels is not None:
        labels = [labels] if isinstance(labels, str) else list(labels)
        missing = [x for x in labels if x not in patch_df["predicted_label"].unique()]
        if missing:
            raise ValueError(f"[ERROR] No patches are predicted as {missing}.")
        patch_df = patch_df[patch_df["predicted_label"].isin(labels)]

    if len(patch_df) == 0:
        raise ValueError("[ERROR] ``patch_df`` contains no patches.")
    if patch_df["conf"].isna().any():
        raise ValueError("[ERROR] Some patches are missing a confidence score.")
    return patch_df
