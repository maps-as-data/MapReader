from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import pathlib
import random
import re
import string
from ast import literal_eval
from datetime import datetime, timezone

import anywidget
import numpy as np
import pandas as pd
import traitlets
from IPython.display import display
from PIL import Image

from .augur import (
    Augur,
    calibration_table,
    colour_features,
    grid_neighbours,
    resnet18_features,
)

# Okabe-Ito palette (distinguishable with the common kinds of colour blindness),
# ordered so that the first labels contrast best on map paper
COLOURS = [
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
    "#D55E00",
    "#F0E442",
    "#000000",
    "#999999",
]
PROVENANCE_COLS = [
    "source",
    "suggested_label",
    "confidence",
    "model_version",
    "annotated_at",
]
STATIC = pathlib.Path(__file__).parent / "static"


class _GromaView(anywidget.AnyWidget):
    """The browser side of ``Groma``: state shared with ``static/groma.js``."""

    _esm = STATIC / "groma.js"
    _css = STATIC / "groma.css"

    labels = traitlets.List(traitlets.Unicode()).tag(sync=True)
    colours = traitlets.List(traitlets.Unicode()).tag(sync=True)
    mode = traitlets.Unicode("suggest").tag(sync=True)
    threshold = traitlets.Float(0.9).tag(sync=True)
    parent_ids = traitlets.List(traitlets.Unicode()).tag(sync=True)
    parent_id = traitlets.Unicode("").tag(sync=True)

    _overview = traitlets.Unicode("").tag(sync=True)
    _parent_size = traitlets.List(traitlets.Float(), [0, 0]).tag(sync=True)
    _cells = traitlets.List().tag(sync=True)
    _cell_labels = traitlets.List(traitlets.Int()).tag(sync=True)
    _cell_sources = traitlets.List(traitlets.Unicode()).tag(sync=True)
    _cell_suggestions = traitlets.List().tag(sync=True)
    _focus = traitlets.Int(-1).tag(sync=True)
    _focus_image = traitlets.Unicode("").tag(sync=True)
    _focus_info = traitlets.Dict().tag(sync=True)
    _query = traitlets.Int(-1).tag(sync=True)
    _stats = traitlets.Dict().tag(sync=True)


class Groma:
    """
    A map-first annotator: shows whole parent images with their patch grid,
    lets you label many patches at once and suggests labels for the rest
    ("augur"), which can then be approved in bulk.

    Parameters
    ----------
    patch_df : str, pathlib.Path or pandas.DataFrame
        Patch DataFrame (as returned by ``MapImages.convert_images()``) or a
        path to a CSV/geojson file of it. Needs ``image_path``, ``parent_id``
        and ``pixel_bounds`` columns.
    parent_df : str, pathlib.Path, pandas.DataFrame or None, optional
        Parent DataFrame or a path to a CSV/geojson file of it. Used to show
        the parent images; if None (or a parent image cannot be found), the
        parent is pieced together from its patches. By default None.
    labels : list, optional
        The labels to annotate with (at most 9), by default None.
    annotations_dir : str, optional
        Directory in which to save the annotations, by default "./annotations".
    task_name : str, optional
        Name of the annotation task, by default "task".
    username : str or None, optional
        Username, used in the annotations file name. If None, a random string
        is used. By default None.
    mode : str, optional
        "suggest" to show suggestions and allow approving them, or "blind" to
        hide them (e.g. for evaluation data), by default "suggest".
    features : str, numpy.ndarray or None, optional
        Features used to make suggestions: "colour", "resnet18", an array of
        shape (number of patches, number of features) in the order of
        ``patch_df``, or None for no suggestions. By default "colour".
    threshold : float, optional
        Confidence at or above which suggestions can be accepted in bulk, by
        default 0.9.
    smoothing : float, optional
        Weight given to neighbouring patches when making suggestions, by
        default 0.3.
    retrain_every : int or None, optional
        Number of new human labels after which suggestions are updated. If
        None, suggestions are only updated by calling ``retrain()``. By
        default 10.
    train_on_accepted : bool, optional
        Whether accepted suggestions are also used to make new suggestions, by
        default False.
    auto_save : bool, optional
        Whether to save annotations after every change, by default True.
    overview_size : int, optional
        Maximum width/height (in pixels) of the parent image shown, by default
        2048.
    patch_paths_col : str, optional
        Name of the column with the patch image paths, by default "image_path".
    label_col : str, optional
        Name of the column in which labels are stored, by default "label".

    Raises
    ------
    ValueError
        If ``patch_df`` is missing required columns, ``labels`` has more than
        9 entries or ``mode`` is not "suggest" or "blind".
    """

    def __init__(
        self,
        patch_df: str | pathlib.Path | pd.DataFrame,
        parent_df: str | pathlib.Path | pd.DataFrame | None = None,
        labels: list | None = None,
        annotations_dir: str = "./annotations",
        task_name: str = "task",
        username: str | None = None,
        mode: str = "suggest",
        features: str | np.ndarray | None = "colour",
        threshold: float = 0.9,
        smoothing: float = 0.3,
        retrain_every: int | None = 10,
        train_on_accepted: bool = False,
        auto_save: bool = True,
        overview_size: int = 2048,
        patch_paths_col: str = "image_path",
        label_col: str = "label",
    ):
        if labels is None:
            labels = []
        if not isinstance(labels, list):
            raise ValueError("[ERROR] ``labels`` must be a list.")
        labels = sorted(set(labels), key=labels.index)
        if not 0 < len(labels) <= 9:
            raise ValueError("[ERROR] ``labels`` must have between 1 and 9 labels.")
        if mode not in ["suggest", "blind"]:
            raise ValueError('[ERROR] ``mode`` must be "suggest" or "blind".')

        self._view = _GromaView()

        patch_df = self._load_df(patch_df, "patch_df")
        for col in [patch_paths_col, "parent_id", "pixel_bounds"]:
            if col not in patch_df.columns:
                raise ValueError(
                    f"[ERROR] Your patch DataFrame does not have the column: {col}."
                )
        if parent_df is not None:
            parent_df = self._load_df(parent_df, "parent_df")

        patch_df["pixel_bounds"] = patch_df["pixel_bounds"].apply(
            lambda x: tuple(literal_eval(x)) if isinstance(x, str) else tuple(x)
        )
        if label_col not in patch_df.columns:
            patch_df[label_col] = None
        for col in PROVENANCE_COLS:
            patch_df[col] = None

        self.patch_df = patch_df
        self.parent_df = parent_df
        self.patch_paths_col = patch_paths_col
        self.label_col = label_col
        self.task_name = task_name
        self.retrain_every = retrain_every
        self.train_on_accepted = train_on_accepted
        self.auto_save = auto_save
        self.overview_size = overview_size

        if not username:
            username = "".join(
                [random.choice(string.ascii_letters + string.digits) for n in range(30)]
            )
        self.username = username
        self.annotations_dir = annotations_dir
        annotations_file = task_name.replace(" ", "_") + f"_#{username}#.csv"
        self.annotations_file = os.path.join(annotations_dir, annotations_file)

        self._y = np.full(len(patch_df), -1, dtype=int)
        self._undo = []
        self._new_labels = 0
        self._overviews = {}
        self._rows = np.array([], dtype=int)

        if os.path.exists(self.annotations_file):
            print("[INFO] Loading existing patch annotations.")
            self._load_annotations(labels)

        self.augur = None
        if features is not None:
            self.augur = Augur(
                self._get_features(features),
                labels,
                neighbours=grid_neighbours(patch_df),
                smoothing=smoothing,
            )

        parent_ids = [str(x) for x in pd.unique(patch_df["parent_id"])]
        with self._view.hold_sync():
            self._view.labels = labels
            self._view.colours = COLOURS[: len(labels)]
            self._view.mode = mode
            self._view.threshold = threshold
            self._view.parent_ids = parent_ids

        self._view.on_msg(self._on_custom_msg)
        self._view.observe(self._on_threshold, names="threshold")
        self._view.observe(self._on_mode, names="mode")
        self.retrain()
        self._show_parent(parent_ids[0])

    def __len__(self):
        return len(self.patch_df)

    def _repr_mimebundle_(self, **kwargs):
        bundle = self._view._repr_mimebundle_(**kwargs)
        data, metadata = bundle if isinstance(bundle, tuple) else (bundle, {})
        data[
            "text/plain"
        ] = f"Groma: {self._view._stats.get('labelled', 0)} of {len(self)} patches labelled"
        return data, metadata

    @property
    def labels(self) -> list:
        """The labels to annotate with."""
        return list(self._view.labels)

    @property
    def parent_id(self) -> str:
        """The ID of the parent image shown."""
        return self._view.parent_id

    @property
    def mode(self) -> str:
        """ "suggest" to show suggestions, or "blind" to hide them."""
        return self._view.mode

    @mode.setter
    def mode(self, mode: str) -> None:
        if mode not in ["suggest", "blind"]:
            raise ValueError('[ERROR] ``mode`` must be "suggest" or "blind".')
        self._view.mode = mode

    @property
    def threshold(self) -> float:
        """Confidence at or above which suggestions can be accepted in bulk."""
        return self._view.threshold

    @threshold.setter
    def threshold(self, threshold: float) -> None:
        self._view.threshold = threshold

    @staticmethod
    def _load_df(df: str | pathlib.Path | pd.DataFrame, name: str) -> pd.DataFrame:
        if isinstance(df, (str, pathlib.Path)):
            if re.search(r"\..?sv$", str(df)):
                df = pd.read_csv(df, index_col=0)
            elif re.search(r"\..*?json$", str(df)):
                import geopandas as gpd

                df = gpd.read_file(df)
            else:
                raise ValueError(
                    f"[ERROR] ``{name}`` must be a path to a CSV/TSV/etc or geojson file or a pandas DataFrame."
                )
        elif not isinstance(df, pd.DataFrame):
            raise ValueError(
                f"[ERROR] ``{name}`` must be a path to a CSV/TSV/etc or geojson file or a pandas DataFrame."
            )
        df = df.copy()
        if "image_id" in df.columns and df.index.name != "image_id":
            df.set_index("image_id", drop=True, inplace=True)
        return df

    def _load_annotations(self, labels: list) -> None:
        """Loads existing annotations (and their provenance) from file."""
        existing = pd.read_csv(self.annotations_file, index_col=0)
        existing = existing[existing.index.isin(self.patch_df.index)]

        unknown = set(existing[self.label_col]) - set(labels)
        if unknown:
            print(
                f"[WARNING] Skipping annotations with labels not in ``labels``: {sorted(unknown)}."
            )
            existing = existing[existing[self.label_col].isin(labels)]

        self.patch_df.loc[existing.index, self.label_col] = existing[self.label_col]
        for col in PROVENANCE_COLS:
            if col in existing.columns:
                self.patch_df.loc[existing.index, col] = existing[col].where(
                    existing[col].notna(), None
                )
        positions = self.patch_df.index.get_indexer(existing.index)
        self._y[positions] = [labels.index(x) for x in existing[self.label_col]]

    def _get_features(self, features: str | np.ndarray) -> np.ndarray:
        """Returns per-patch features, loading them from cache if possible."""
        if isinstance(features, np.ndarray):
            if len(features) != len(self.patch_df):
                raise ValueError(
                    "[ERROR] ``features`` must have one row per patch in ``patch_df``."
                )
            return features
        if features not in ["colour", "resnet18"]:
            raise ValueError(
                '[ERROR] ``features`` must be "colour", "resnet18", an array or None.'
            )

        paths = self.patch_df[self.patch_paths_col].to_list()
        key = hashlib.md5(json.dumps([features] + paths).encode()).hexdigest()[:12]
        cache = os.path.join(self.annotations_dir, f".features_{features}_{key}.npy")
        if os.path.exists(cache):
            return np.load(cache)

        print(f"[INFO] Computing {features} features for {len(paths)} patches.")
        if features == "colour":
            array = colour_features(paths)
        else:
            array = resnet18_features(paths)
        os.makedirs(self.annotations_dir, exist_ok=True)
        np.save(cache, array)
        return array

    def _get_overview(self, parent_id: str) -> tuple[str, list[float]]:
        """Returns a downscaled image of the parent (as a data URL) and its size."""
        if parent_id in self._overviews:
            return self._overviews[parent_id]

        rows = self.patch_df[self.patch_df["parent_id"].astype(str) == parent_id]
        bounds = np.array(rows["pixel_bounds"].to_list())
        size = (int(bounds[:, 2].max()), int(bounds[:, 3].max()))

        img = None
        if self.parent_df is not None and "image_path" in self.parent_df.columns:
            parent_index = self.parent_df.index.astype(str)
            if parent_id in parent_index:
                path = self.parent_df.loc[parent_index == parent_id, "image_path"]
                if os.path.exists(path.iloc[0]):
                    img = Image.open(path.iloc[0]).convert("RGB")
                    size = img.size

        scale = min(1, self.overview_size / max(size))
        small = (max(1, round(size[0] * scale)), max(1, round(size[1] * scale)))
        if img is None:
            # piece the parent together from its patches
            img = Image.new("RGB", small, "white")
            for path, (x0, y0, x1, y1) in zip(
                rows[self.patch_paths_col], rows["pixel_bounds"]
            ):
                box = [round(v * scale) for v in (x0, y0, x1, y1)]
                patch = Image.open(path).convert("RGB")
                patch = patch.resize((max(1, box[2] - box[0]), max(1, box[3] - box[1])))
                img.paste(patch, box[:2])
        else:
            img = img.resize(small)

        self._overviews[parent_id] = (self._to_data_url(img, "JPEG"), list(size))
        return self._overviews[parent_id]

    @staticmethod
    def _to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
        buffer = io.BytesIO()
        img.save(buffer, format=fmt, quality=85)
        mime = "jpeg" if fmt == "JPEG" else "png"
        return (
            f"data:image/{mime};base64," + base64.b64encode(buffer.getvalue()).decode()
        )

    def _show_parent(self, parent_id: str) -> None:
        """Shows a parent image and its patches in the widget."""
        mask = (self.patch_df["parent_id"].astype(str) == parent_id).to_numpy()
        rows = np.flatnonzero(mask)
        bounds = self.patch_df["pixel_bounds"].iloc[rows]
        order = np.lexsort(([b[0] for b in bounds], [b[1] for b in bounds]))
        self._rows = rows[order]

        overview, size = self._get_overview(parent_id)
        with self._view.hold_sync():
            self._view.parent_id = parent_id
            self._view._overview = overview
            self._view._parent_size = size
            self._view._cells = [
                [float(v) for v in self.patch_df["pixel_bounds"].iloc[row]]
                for row in self._rows
            ]
            self._view._focus = -1
            self._view._focus_image = ""
            self._view._focus_info = {}
            self._view._query = -1
            self._push_cells()
            self._push_suggestions()

    def _push_cells(self) -> None:
        """Sends the labels and their sources for the current parent."""
        sources = self.patch_df["source"].iloc[self._rows]
        with self._view.hold_sync():
            self._view._cell_labels = [int(v) for v in self._y[self._rows]]
            self._view._cell_sources = [
                s if isinstance(s, str) else "" for s in sources
            ]
            self._push_stats()

    def _push_suggestions(self) -> None:
        """Sends the suggestions for the current parent (none in blind mode)."""
        suggestions = self.augur.suggest() if self.augur is not None else None
        with self._view.hold_sync():
            if suggestions is None or self.mode == "blind":
                self._view._cell_suggestions = [[-1, 0.0]] * len(self._rows)
            else:
                label_idx, confidence = suggestions
                self._view._cell_suggestions = [
                    [int(label_idx[row]), round(float(confidence[row]), 3)]
                    for row in self._rows
                ]
            self._push_stats()

    def _push_stats(self) -> None:
        sources = self.patch_df["source"]
        unlabelled = self._y < 0
        suggestions = self.augur.suggest() if self.augur is not None else None
        acceptable = 0
        if suggestions is not None and self.mode == "suggest":
            acceptable = int((unlabelled & (suggestions[1] >= self.threshold)).sum())
        self._view._stats = {
            "total": len(self._y),
            "labelled": int((~unlabelled).sum()),
            "human": int(sources.isin(["human", "human_blind"]).sum()),
            "accepted": int((sources == "accepted").sum()),
            "per_label": [int((self._y == i).sum()) for i in range(len(self.labels))],
            "acceptable": acceptable,
            "model_version": self.augur.version if self.augur is not None else 0,
        }

    def _on_threshold(self, change):
        if self._rows.size:
            self._push_stats()

    def _on_mode(self, change):
        if self._rows.size:
            self._push_suggestions()

    def _on_custom_msg(self, _, content: dict, buffers) -> None:
        """Handles messages sent from the browser."""
        kind = content.get("kind")
        cells = [c for c in content.get("cells", []) if 0 <= c < len(self._rows)]
        rows = self._rows[cells] if cells else np.array([], dtype=int)

        if kind == "label":
            self._set_labels(rows, int(content["label"]))
        elif kind == "clear":
            self._set_labels(rows, -1)
        elif kind == "accept":
            self._accept_rows(rows)
        elif kind == "undo":
            self.undo()
        elif kind == "focus":
            self._set_focus(int(content.get("cell", -1)))
        elif kind == "next":
            self.next()
        elif kind == "parent":
            self._show_parent(str(content["id"]))
        elif kind == "mode":
            self.mode = content["mode"]

    def _set_labels(
        self, rows: np.ndarray, label: int | np.ndarray, accepted: bool = False
    ) -> None:
        """Labels (or, with ``label=-1``, clears) patches and records provenance."""
        if len(rows) == 0:
            return
        ids = self.patch_df.index[rows]
        cols = [self.label_col] + PROVENANCE_COLS
        self._undo.append(
            (rows, self._y[rows].copy(), self.patch_df.loc[ids, cols].copy())
        )

        label = np.broadcast_to(np.asarray(label, dtype=int), rows.shape)
        if (label < 0).all():
            self.patch_df.loc[ids, cols] = None
        else:
            suggestions = self.augur.suggest() if self.augur is not None else None
            if accepted:
                source = "accepted"
            else:
                source = "human_blind" if self.mode == "blind" else "human"
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self.patch_df.loc[ids, self.label_col] = [self.labels[k] for k in label]
            self.patch_df.loc[ids, "source"] = source
            self.patch_df.loc[ids, "annotated_at"] = now
            if suggestions is not None:
                self.patch_df.loc[ids, "suggested_label"] = [
                    self.labels[k] for k in suggestions[0][rows]
                ]
                self.patch_df.loc[ids, "confidence"] = np.round(suggestions[1][rows], 3)
                self.patch_df.loc[ids, "model_version"] = self.augur.version
            if not accepted:
                self._new_labels += len(rows)
        self._y[rows] = label

        if self.auto_save:
            self._auto_save()
        if self.retrain_every is not None and self._new_labels >= self.retrain_every:
            self.retrain()
        self._push_cells()

    def _accept_rows(self, rows: np.ndarray) -> int:
        """Accepts suggestions at or above the threshold for unlabelled patches."""
        suggestions = self.augur.suggest() if self.augur is not None else None
        if suggestions is None or self.mode == "blind" or len(rows) == 0:
            return 0
        label_idx, confidence = suggestions
        rows = rows[(self._y[rows] < 0) & (confidence[rows] >= self.threshold)]
        self._set_labels(rows, label_idx[rows], accepted=True)
        return len(rows)

    def _set_focus(self, cell: int) -> None:
        """Shows a patch at full resolution in the side panel."""
        if not 0 <= cell < len(self._rows):
            self._view._focus = -1
            return
        row = self._rows[cell]
        patch = self.patch_df.iloc[row]
        img = Image.open(patch[self.patch_paths_col]).convert("RGB")
        scale = 256 / max(img.size)
        resample = Image.NEAREST if scale > 1 else Image.LANCZOS
        img = img.resize(
            (max(1, round(img.size[0] * scale)), max(1, round(img.size[1] * scale))),
            resample,
        )
        suggestions = self.augur.suggest() if self.augur is not None else None
        source = patch["source"] if isinstance(patch["source"], str) else ""
        info = {"id": str(patch.name), "source": source}
        if suggestions is not None and self.mode == "suggest":
            info["suggested"] = self.labels[suggestions[0][row]]
            info["confidence"] = round(float(suggestions[1][row]), 3)
        with self._view.hold_sync():
            self._view._focus = cell
            self._view._focus_image = self._to_data_url(img)
            self._view._focus_info = info

    def _auto_save(self) -> None:
        os.makedirs(self.annotations_dir, exist_ok=True)
        self.get_labelled_data(sort=True).to_csv(self.annotations_file)

    def annotate(self) -> None:
        """Displays the annotator."""
        display(self._view)

    def retrain(self) -> bool:
        """
        Updates the suggestions using the labels made so far.

        Returns
        -------
        bool
            Whether suggestions could be made (at least two labels need two
            examples each).
        """
        self._new_labels = 0
        if self.augur is None:
            return False
        train_mask = self._y >= 0
        if not self.train_on_accepted:
            train_mask &= (self.patch_df["source"] != "accepted").to_numpy()
        fitted = self.augur.fit(self._y, train_mask)
        if self._rows.size:
            self._push_suggestions()
        return fitted

    def set_suggestions(self, probs: np.ndarray | pd.DataFrame) -> None:
        """
        Uses predictions from another model (e.g. a trained
        ``ClassifierContainer``) as suggestions. Automatic retraining is
        turned off so they are not replaced.

        Parameters
        ----------
        probs : numpy.ndarray or pandas.DataFrame
            Probabilities of shape (number of patches, number of labels), either
            in the order of ``patch_df`` or as a DataFrame indexed by image ID
            with one column per label.
        """
        if isinstance(probs, pd.DataFrame):
            probs = probs.reindex(index=self.patch_df.index, columns=self.labels)
            probs = probs.fillna(0).to_numpy()
        probs = np.asarray(probs, dtype=float)
        if probs.shape != (len(self.patch_df), len(self.labels)):
            raise ValueError(
                "[ERROR] ``probs`` must have one row per patch and one column per label."
            )
        if self.augur is None:
            self.augur = Augur(np.zeros((len(probs), 1)), self.labels)
        self.augur.probs = probs
        self.augur.version += 1
        self.retrain_every = None
        print("[INFO] Using the given suggestions; automatic retraining is off.")
        self._push_suggestions()

    def accept(self, threshold: float | None = None) -> int:
        """
        Accepts all suggestions at or above the threshold for unlabelled patches
        (on all parent images).

        Parameters
        ----------
        threshold : float or None, optional
            Confidence threshold. If None, ``threshold`` is used. By default
            None.

        Returns
        -------
        int
            Number of suggestions accepted.
        """
        if threshold is not None:
            self.threshold = threshold
        return self._accept_rows(np.arange(len(self.patch_df)))

    def next(self) -> None:
        """
        Focuses the next patch to label: in "suggest" mode the unlabelled patch
        with the least certain suggestion, in "blind" mode (or before any
        suggestions can be made) a random unlabelled patch.
        """
        unlabelled = np.flatnonzero(self._y < 0)
        if len(unlabelled) == 0:
            print("[INFO] All patches are labelled.")
            return
        here = np.intersect1d(unlabelled, self._rows)
        candidates = here if len(here) else unlabelled

        row = None
        if self.mode == "suggest" and self.augur is not None:
            row = self.augur.query(candidates)
        if row is None:
            row = int(np.random.choice(candidates))

        parent_id = str(self.patch_df["parent_id"].iloc[row])
        if parent_id != self.parent_id:
            self._show_parent(parent_id)
        cell = int(np.flatnonzero(self._rows == row)[0])
        self._set_focus(cell)
        self._view._query = cell

    def undo(self) -> None:
        """
        Undoes the last change and brings the changed patches back into view:
        the first is focused and, if there were several, all are selected again.
        """
        if not self._undo:
            return
        rows, y, previous = self._undo.pop()
        self.patch_df.loc[previous.index, previous.columns] = previous
        self._y[rows] = y
        if self.auto_save:
            self._auto_save()

        parent_id = str(self.patch_df["parent_id"].iloc[rows[0]])
        if parent_id != self.parent_id:
            self._show_parent(parent_id)
        self._push_cells()

        cells = [int(c) for c in np.flatnonzero(np.isin(self._rows, rows))]
        self._set_focus(cells[0])
        self._view.send({"kind": "undone", "cells": cells})

    def get_labelled_data(
        self,
        sort: bool = True,
        index_labels: bool = False,
        include_paths: bool = True,
        provenance: bool = True,
    ) -> pd.DataFrame:
        """
        Returns the annotations made so far.

        Parameters
        ----------
        sort : bool, optional
            Whether to sort by parent and position, by default True.
        index_labels : bool, optional
            Whether to return label indices instead of labels, by default False.
        include_paths : bool, optional
            Whether to include the patch image paths, by default True.
        provenance : bool, optional
            Whether to include how each label was made (``source``,
            ``suggested_label``, ``confidence``, ``model_version`` and
            ``annotated_at``), by default True.

        Returns
        -------
        pandas.DataFrame
            The labelled patches, indexed by image ID.
        """
        labelled = self.patch_df[self._y >= 0].copy()
        if sort:
            bounds = labelled["pixel_bounds"]
            labelled = labelled.assign(
                _x=[b[0] for b in bounds], _y=[b[1] for b in bounds]
            ).sort_values(by=["parent_id", "_x", "_y"])
        if index_labels:
            labelled[self.label_col] = labelled[self.label_col].apply(
                lambda x: self.labels.index(x)
            )

        cols = [self.label_col]
        if include_paths:
            cols.append(self.patch_paths_col)
        cols += ["parent_id", "pixel_bounds"]
        if provenance:
            cols += PROVENANCE_COLS
        return labelled[cols]

    def calibration(self, bins: list[float] | None = None) -> pd.DataFrame:
        """
        Reports how often human labels agreed with the suggestions made at the
        time, per confidence bin. In "blind" mode the suggestions are hidden
        but still recorded, which makes this an unbiased check.

        Parameters
        ----------
        bins : list of float or None, optional
            Confidence bin edges, by default [0, 0.5, 0.7, 0.8, 0.9, 0.95, 1].

        Returns
        -------
        pandas.DataFrame
            Number of labels and share in agreement per confidence bin.
        """
        return calibration_table(
            self.get_labelled_data(), bins=bins, label_col=self.label_col
        )
