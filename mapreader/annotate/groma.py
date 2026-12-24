from __future__ import annotations

import base64
import glob
import hashlib
import io
import json
import os
import pathlib
import random
import re
import string
import time
from ast import literal_eval
from datetime import datetime, timezone

import anywidget
import numpy as np
import pandas as pd
import traitlets
from IPython.display import display
from pandas.errors import EmptyDataError, ParserError
from PIL import Image

from .agreement import agreement_table
from .augur import (
    Augur,
    calibration_table,
    colour_features,
    grid_neighbours,
    resnet18_features,
)
from .iiif import IIIFImage, image_services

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
    "threshold",
    "annotated_at",
]
NOTE_COLS = ["flag", "note"]
# columns of annotation and notes files that are read back as text
TEXT_COLS = ["suggested_label", "source", "annotated_at", "flag", "note"]
REVIEW_FILTERS = ["all", "human", "accepted", "unsure", "notes", "disagree"]
REVIEW_PAGE = 48
SETTINGS_DEFAULTS = {
    "colours": {},
    "label_opacity": 0.38,
    "suggestion_opacity": 0.15,
    "grid": True,
    "background": "paper",
    "theme": "light",
    "text_size": "medium",
    "height": 640,
    "seen_intro": False,
}
SETTINGS_CHOICES = {
    "background": ["paper", "grey", "dark"],
    "theme": ["light", "dark"],
    "text_size": ["small", "medium", "large"],
}
CONTEXT_LINKS = {
    "NLS georeferenced maps": "https://maps.nls.uk/geo/explore/#zoom={zoom}&lat={lat}&lon={lon}",
    "OpenStreetMap": "https://www.openstreetmap.org/#map={zoom}/{lat}/{lon}",
}
SHEET_FIELDS = [
    "name",
    "title",
    "published_date",
    "survey_date",
    "date",
    "year",
    "edition",
    "publisher",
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
    _tiles = traitlets.Dict().tag(sync=True)
    _parent_size = traitlets.List(traitlets.Float(), [0, 0]).tag(sync=True)
    _cells = traitlets.List().tag(sync=True)
    _cell_labels = traitlets.List(traitlets.Int()).tag(sync=True)
    _cell_sources = traitlets.List(traitlets.Unicode()).tag(sync=True)
    _cell_suggestions = traitlets.List().tag(sync=True)
    _cell_flags = traitlets.List(traitlets.Int()).tag(sync=True)
    _cell_notes = traitlets.List(traitlets.Int()).tag(sync=True)
    _codebook = traitlets.List().tag(sync=True)
    _review = traitlets.Dict().tag(sync=True)
    settings = traitlets.Dict().tag(sync=True)
    _settings_path = traitlets.Unicode("").tag(sync=True)
    _sheet = traitlets.Dict().tag(sync=True)
    _focus = traitlets.Int(-1).tag(sync=True)
    _focus_image = traitlets.Unicode("").tag(sync=True)
    _focus_info = traitlets.Dict().tag(sync=True)
    _query = traitlets.Int(-1).tag(sync=True)
    _stats = traitlets.Dict().tag(sync=True)


def _read_annotations(path: str, label_col: str) -> pd.DataFrame:
    """
    Reads an annotations or notes file with labels and other text kept as
    written: pandas would otherwise read e.g. "1" as a number and "None" or
    "NA" as missing.
    """
    return pd.read_csv(
        path,
        index_col=0,
        dtype={col: str for col in [label_col] + TEXT_COLS},
        keep_default_na=False,
        na_values=[""],
    )


def _write_csv(df: pd.DataFrame, path: str) -> None:
    """Writes a CSV file in one step, so that it is never left half written."""
    tmp = f"{path}.{os.getpid()}.tmp"
    df.to_csv(tmp)
    os.replace(tmp, path)


def _write_json(data, path: str) -> None:
    """Writes a JSON file in one step, so that it is never left half written."""
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _is_url(path) -> bool:
    return isinstance(path, str) and path.startswith(("http://", "https://"))


def _safe_id(text: str) -> str:
    """An ID usable in file names: the last part of e.g. a IIIF service URL."""
    text = re.sub(r"%2F", "/", text, flags=re.IGNORECASE).split("?")[0].rstrip("/")
    tail = text.split("/")[-1]
    return re.sub(r"[^A-Za-z0-9._-]+", "_", tail).strip("_") or "map"


class Report(str):
    """Markdown text that is shown formatted in a notebook."""

    def _repr_markdown_(self) -> str:
        return str(self)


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
        parent is pieced together from its patches. A parent with an
        ``iiif_service`` (the URL of a IIIF Image API service) is read from
        that server in tiles, sharp at any zoom; its patches' ``pixel_bounds``
        are then in pixels of the IIIF image. By default None.
    labels : list, optional
        The labels to annotate with (at most 9), by default None.
    codebook : dict, str, pathlib.Path or None, optional
        Definitions of the labels, shown while annotating: a dictionary (or a
        path to a JSON/YAML file of one) mapping each label to a description,
        or to a dictionary with a ``"description"`` and a list of
        ``"examples"`` (patch IDs). Examples pinned while annotating are saved
        in ``annotations_dir`` and loaded again next time. By default None.
    colours : list or None, optional
        One colour (e.g. ``"#0072B2"``) per label. If None, colours chosen in
        the settings are used, and otherwise a palette that works with colour
        blindness. By default None.
    settings : dict or None, optional
        Display settings, overriding those saved from the settings panel (in
        ``~/.config/mapreader/groma.json``): ``label_opacity``,
        ``suggestion_opacity``, ``grid``, ``background`` ("paper", "grey" or
        "dark"), ``theme`` ("light" or "dark"), ``text_size`` ("small",
        "medium" or "large") and ``height`` (pixels). By default None.
    context_links : dict or None, optional
        Links to show the focused patch elsewhere, e.g. in other editions: names
        mapped to URL templates with ``{lat}``, ``{lon}`` and ``{zoom}``. Used
        when patch or parent coordinates (EPSG:4326) are known. If None, links
        to the NLS georeferenced maps viewer and OpenStreetMap are shown. By
        default None.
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

    #: Hand-checked suggestions needed before bulk accept stops warning.
    min_checked = 20
    #: seconds after which a IIIF image that could not be read is tried again
    iiif_retry = 60

    def __init__(
        self,
        patch_df: str | pathlib.Path | pd.DataFrame,
        parent_df: str | pathlib.Path | pd.DataFrame | None = None,
        labels: list | None = None,
        codebook: dict | str | pathlib.Path | None = None,
        colours: list | None = None,
        settings: dict | None = None,
        context_links: dict | None = None,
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
            raise ValueError(
                '[ERROR] ``labels`` must have between 1 and 9 labels, e.g. ``labels=["railspace", "no"]``.'
            )
        if mode not in ["suggest", "blind"]:
            raise ValueError('[ERROR] ``mode`` must be "suggest" or "blind".')

        self._view = _GromaView()

        patch_df = self._load_df(patch_df, "patch_df")
        repeated = patch_df.index[patch_df.index.duplicated()]
        if len(repeated):
            raise ValueError(
                f"[ERROR] {len(repeated)} image IDs appear more than once in your patch "
                f"DataFrame, e.g. {repeated[0]}. Each patch needs its own ID."
            )
        for col in [patch_paths_col, "parent_id", "pixel_bounds"]:
            if col not in patch_df.columns:
                raise ValueError(
                    f"[ERROR] Your patch DataFrame does not have the column: {col}. "
                    "Make it with ``MapImages.convert_images()`` after patchifying your maps, "
                    "or let ``Groma.from_folder()`` do all of this for you."
                )
        missing = [
            path
            for path in patch_df[patch_paths_col]
            if not _is_url(path) and not os.path.exists(str(path))
        ]
        if missing:
            raise FileNotFoundError(
                f"[ERROR] {len(missing)} of {len(patch_df)} patch images cannot be found, "
                f"e.g. {missing[0]}. If the files were moved, update the ``{patch_paths_col}`` "
                "column (or run Groma from the folder the paths are relative to)."
            )
        if parent_df is not None:
            parent_df = self._load_df(parent_df, "parent_df")

        patch_df["pixel_bounds"] = patch_df["pixel_bounds"].apply(
            lambda x: tuple(literal_eval(x)) if isinstance(x, str) else tuple(x)
        )
        if label_col not in patch_df.columns:
            patch_df[label_col] = None
        for col in PROVENANCE_COLS + NOTE_COLS:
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
        self.context_links = CONTEXT_LINKS if context_links is None else context_links

        if not username:
            print(
                "[WARNING] No ``username`` given, so your annotations are saved under a "
                "random name and will not be loaded again next time. Pass e.g. "
                '``username="your_name"`` to carry on where you stop.'
            )
            username = "".join(
                [random.choice(string.ascii_letters + string.digits) for n in range(30)]
            )
        self.username = username
        self.annotations_dir = annotations_dir
        annotations_file = task_name.replace(" ", "_") + f"_#{username}#.csv"
        self.annotations_file = os.path.join(annotations_dir, annotations_file)
        self.notes_file = self.annotations_file[: -len(".csv")] + "_notes.csv"
        self.codebook_file = os.path.join(
            annotations_dir, task_name.replace(" ", "_") + "_codebook.json"
        )
        self.blind_sample_file = os.path.join(
            annotations_dir, task_name.replace(" ", "_") + "_blind_sample.csv"
        )

        self._y = np.full(len(patch_df), -1, dtype=int)
        self._undo = []
        self._new_labels = 0
        self._overviews = {}
        self._iiif = {}
        self._rows = np.array([], dtype=int)
        self._thumbs = {}
        self._review_state = None
        self._review_rows = np.array([], dtype=int)
        # patches changed in this session: only their rows are written to files
        self._touched = set()
        # files read or written, with the size and time they had: {path: (key, df)}
        self._files = {}
        self._warned = set()
        # patches whose suggestions have been shown (in this session)
        self._suggestion_shown = np.zeros(len(patch_df), dtype=bool)
        self._iiif_failed = {}

        if os.path.exists(self.annotations_file):
            print("[INFO] Loading existing patch annotations.")
            self._load_annotations(labels)
        if os.path.exists(self.notes_file):
            self._load_notes()

        self.features = (
            features if isinstance(features, (str, type(None))) else "custom"
        )
        self.smoothing = smoothing
        self._blind_sample = None
        if os.path.exists(self.blind_sample_file):
            self._load_blind_sample()
        self.augur = None
        if features is not None:
            self.augur = Augur(
                self._get_features(features),
                labels,
                neighbours=grid_neighbours(patch_df),
                smoothing=smoothing,
            )

        merged = {**SETTINGS_DEFAULTS, **self._read_settings(), **(settings or {})}
        merged = self._check_settings(merged)
        if colours is None:
            colours = [
                merged["colours"].get(label, COLOURS[i])
                for i, label in enumerate(labels)
            ]
        elif len(colours) != len(labels):
            raise ValueError("[ERROR] ``colours`` must have one colour per label.")
        self.codebook = self._load_codebook(codebook, labels)

        parent_ids = [str(x) for x in pd.unique(patch_df["parent_id"])]
        with self._view.hold_sync():
            self._view.labels = labels
            self._view.colours = list(colours)
            self._view.settings = merged
            self._view._settings_path = self._settings_label()
            self._view.mode = mode
            self._view.threshold = threshold
            self._view.parent_ids = parent_ids

        self._view.on_msg(self._on_custom_msg)
        self._view.observe(self._on_threshold, names="threshold")
        self._view.observe(self._on_mode, names="mode")
        self._view.observe(self._on_settings, names="settings")
        self.retrain()
        self._push_codebook()
        self._show_parent(parent_ids[0])

    @classmethod
    def from_folder(
        cls,
        path: str | pathlib.Path,
        labels: list,
        patch_size: int = 100,
        metadata: str | pathlib.Path | pd.DataFrame | None = None,
        patches_dir: str | pathlib.Path | None = None,
        **kwargs,
    ) -> Groma:
        """
        Loads maps from a folder, cuts them into patches and opens Groma on them:
        the quickest way to start annotating.

        Parameters
        ----------
        path : str or pathlib.Path
            Folder of map images, or a path with wildcards (e.g.
            ``"maps/*.tif"``).
        labels : list
            The labels to annotate with (at most 9).
        patch_size : int, optional
            Size of the patches in pixels, by default 100.
        metadata : str, pathlib.Path, pandas.DataFrame or None, optional
            Metadata for the maps (e.g. ``name``, ``url``, ``published_date``,
            ``coordinates``), as for ``MapImages.add_metadata()``. By default
            None.
        patches_dir : str, pathlib.Path or None, optional
            Where to save the patches. If None, ``./patches_<patch_size>``. By
            default None.
        **kwargs
            Other arguments for ``Groma`` (e.g. ``username``, ``task_name``,
            ``codebook``).

        Returns
        -------
        Groma
            The annotator. Show it by putting it on the last line of a cell.
        """
        from ..load.loader import loader

        try:
            maps = loader(str(path))
        except ValueError:
            maps = None
        if maps is None or not maps.list_parents():
            raise FileNotFoundError(
                f"[ERROR] No map images found at {path}. Give a folder of images, "
                'or a path with wildcards such as "maps/*.tif".'
            )
        if metadata is not None:
            maps.add_metadata(metadata)
        if patches_dir is None:
            patches_dir = f"./patches_{patch_size}"
        maps.patchify_all(patch_size=patch_size, path_save=str(patches_dir))
        parent_df, patch_df = maps.convert_images()
        return cls(patch_df=patch_df, parent_df=parent_df, labels=labels, **kwargs)

    @classmethod
    def from_iiif(
        cls,
        urls: str | list[str],
        labels: list,
        patch_size: int = 100,
        metadata: str | pathlib.Path | pd.DataFrame | None = None,
        **kwargs,
    ) -> Groma:
        """
        Opens Groma on maps served by IIIF, without downloading them first: the
        maps are shown from the server's tiles and cut into patches that are
        regions of the remote images.

        Parameters
        ----------
        urls : str or list of str
            IIIF Image API service URLs (with or without ``/info.json``), or
            IIIF Presentation manifests (each of whose images is used).
        labels : list
            The labels to annotate with (at most 9).
        patch_size : int, optional
            Size of the patches in pixels of the full images, by default 100.
            Patches at the right and bottom edges are cut short, as by
            ``MapImages.patchify_all()``.
        metadata : str, pathlib.Path, pandas.DataFrame or None, optional
            Metadata for the maps (e.g. ``name``, ``url``, ``published_date``,
            ``coordinates``): indexed by parent ID, or with an ``iiif_service``
            column to match on. By default None.
        **kwargs
            Other arguments for ``Groma`` (e.g. ``username``, ``task_name``,
            ``codebook``).

        Returns
        -------
        Groma
            The annotator. Show it by putting it on the last line of a cell.

        Notes
        -----
        Patch images are read from the server when needed and cached on disk
        (see ``IIIFImage``); requests are throttled. The ``image_path`` of each
        patch is its IIIF region URL.
        """
        if isinstance(urls, str):
            urls = [urls]
        if patch_size < 1:
            raise ValueError("[ERROR] ``patch_size`` must be at least 1.")
        services = []
        for url in urls:
            for service, label in image_services(url):
                if service not in [s for s, _ in services]:
                    services.append((service, label))

        parents, patches, used = [], [], set()
        for service, label in services:
            image = IIIFImage(service)
            parent_id = _safe_id(service)
            n = 2
            while parent_id in used:
                parent_id = f"{_safe_id(service)}_{n}"
                n += 1
            used.add(parent_id)
            parents.append(
                {
                    "image_id": parent_id,
                    "iiif_service": image.id,
                    "name": label or parent_id,
                    "width": image.width,
                    "height": image.height,
                }
            )
            for x in range(0, image.width, patch_size):
                for y in range(0, image.height, patch_size):
                    bounds = (
                        x,
                        y,
                        min(x + patch_size, image.width),
                        min(y + patch_size, image.height),
                    )
                    patches.append(
                        {
                            "image_id": f"patch-{bounds[0]}-{bounds[1]}-{bounds[2]}-{bounds[3]}-#{parent_id}#.png",
                            "image_path": image.region_url(
                                bounds[0],
                                bounds[1],
                                bounds[2] - bounds[0],
                                bounds[3] - bounds[1],
                            ),
                            "parent_id": parent_id,
                            "pixel_bounds": bounds,
                        }
                    )
        parent_df = pd.DataFrame(parents).set_index("image_id")
        patch_df = pd.DataFrame(patches).set_index("image_id")
        print(
            f"[INFO] {len(parent_df)} maps from IIIF, cut into {len(patch_df)} patches "
            f"of {patch_size} px."
        )

        if metadata is not None:
            metadata = cls._load_df(metadata, "metadata")
            if "iiif_service" in metadata.columns:
                metadata = metadata.copy()
                metadata["iiif_service"] = metadata["iiif_service"].map(
                    lambda u: str(u).removesuffix("/info.json").rstrip("/")
                )
                merged = parent_df.reset_index().merge(
                    metadata, on="iiif_service", how="left", suffixes=("", "_metadata")
                )
                parent_df = merged.set_index("image_id")
            else:
                parent_df = parent_df.join(metadata, rsuffix="_metadata")
            if "name_metadata" in parent_df.columns:
                parent_df["name"] = parent_df["name_metadata"].fillna(parent_df["name"])
                parent_df = parent_df.drop(columns="name_metadata")

        return cls(patch_df=patch_df, parent_df=parent_df, labels=labels, **kwargs)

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

    @property
    def settings(self) -> dict:
        """Display settings (see the ``settings`` parameter)."""
        return dict(self._view.settings)

    @settings.setter
    def settings(self, settings: dict) -> None:
        self._view.settings = self._check_settings({**self._view.settings, **settings})

    @staticmethod
    def _settings_file() -> str:
        config = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
        return os.path.join(config, "mapreader", "groma.json")

    @classmethod
    def _settings_label(cls) -> str:
        """The settings file path as shown in the settings panel."""
        path = cls._settings_file()
        home = os.path.expanduser("~")
        if path.startswith(home + os.sep):
            return "~" + path[len(home) :]
        return path

    def _read_settings(self) -> dict:
        try:
            with open(self._settings_file()) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    @staticmethod
    def _check_settings(settings: dict) -> dict:
        unknown = set(settings) - set(SETTINGS_DEFAULTS)
        if unknown:
            print(f"[WARNING] Ignoring unknown settings: {sorted(unknown)}.")
        checked = {k: v for k, v in settings.items() if k in SETTINGS_DEFAULTS}
        for key, choices in SETTINGS_CHOICES.items():
            if checked[key] not in choices:
                raise ValueError(
                    f"[ERROR] The ``{key}`` setting must be one of {choices}."
                )
        return checked

    def _on_settings(self, change) -> None:
        """Saves settings changed in the settings panel and applies label colours."""
        settings = change["new"]
        os.makedirs(os.path.dirname(self._settings_file()), exist_ok=True)
        _write_json(settings, self._settings_file())
        colours = [
            settings["colours"].get(label, self._view.colours[i])
            for i, label in enumerate(self.labels)
        ]
        if colours != list(self._view.colours):
            self._view.colours = colours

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
        existing = self._read_own_file(self.annotations_file)
        if existing is None or self.label_col not in existing.columns:
            return
        existing = existing[
            existing.index.isin(self.patch_df.index) & existing[self.label_col].notna()
        ]

        # labels are read as text; match them to ``labels`` (which may be numbers)
        by_text = {str(label): label for label in labels}
        unknown = set(existing[self.label_col]) - set(by_text)
        if unknown:
            print(
                f"[WARNING] Skipping annotations with labels not in ``labels``: {sorted(unknown)}."
            )
            existing = existing[existing[self.label_col].isin(list(by_text))]
        existing[self.label_col] = existing[self.label_col].map(by_text)

        self.patch_df.loc[existing.index, self.label_col] = existing[self.label_col]
        for col in PROVENANCE_COLS:
            if col in existing.columns:
                self.patch_df.loc[existing.index, col] = existing[col].where(
                    existing[col].notna(), None
                )
        positions = self.patch_df.index.get_indexer(existing.index)
        self._y[positions] = [labels.index(x) for x in existing[self.label_col]]

    def _load_notes(self) -> None:
        """Loads existing notes and "unsure" flags from file."""
        existing = self._read_own_file(self.notes_file)
        if existing is None:
            return
        existing = existing[existing.index.isin(self.patch_df.index)]
        for col in NOTE_COLS:
            if col in existing.columns:
                self.patch_df.loc[existing.index, col] = existing[col].where(
                    existing[col].notna(), None
                )

    def _save_notes(self) -> None:
        has_notes = self.patch_df[NOTE_COLS].notna().any(axis=1)
        self._save_rows(
            self.notes_file, self.patch_df.loc[has_notes, ["parent_id"] + NOTE_COLS]
        )

    def _read_own_file(self, path: str) -> pd.DataFrame | None:
        """Reads one of this annotator's files when Groma starts (None if empty)."""
        try:
            return _read_annotations(path, self.label_col)
        except EmptyDataError:
            return None
        except (ParserError, UnicodeDecodeError, ValueError) as err:
            raise ValueError(
                f"[ERROR] {path} cannot be read ({err}). Repair it or move it "
                "elsewhere, then open Groma again."
            ) from err

    @staticmethod
    def _file_key(path: str) -> tuple | None:
        try:
            stat = os.stat(path)
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size

    def _rows_on_disk(self, path: str) -> pd.DataFrame | None:
        """
        The rows of one of this annotator's files as it is now, or None if it
        is missing or empty. A file that cannot be read is moved aside (with
        a warning) so that nothing in it is lost.
        """
        key = self._file_key(path)
        if key is None:
            return None
        if path in self._files and self._files[path][0] == key:
            return self._files[path][1]
        try:
            rows = _read_annotations(path, self.label_col)
        except EmptyDataError:
            return None
        except (ParserError, UnicodeDecodeError, ValueError) as err:
            aside = f"{path}.unreadable"
            os.replace(path, aside)
            print(f"[WARNING] {path} could not be read ({err}); moved it to {aside}.")
            return None
        return rows

    def _save_rows(self, path: str, rows: pd.DataFrame) -> None:
        """
        Saves the rows of the patches changed in this session to one of this
        annotator's files, keeping all other rows in it as they are: those of
        patches not loaded now (e.g. other maps) and those saved meanwhile by
        another session of the same annotator.
        """
        os.makedirs(self.annotations_dir, exist_ok=True)
        on_disk = self._rows_on_disk(path)
        if on_disk is not None:
            kept = on_disk[~on_disk.index.isin(self._touched)]
            mine = rows[rows.index.isin(self._touched)]
            if kept.empty:
                rows = mine
            elif not mine.empty:
                rows = pd.concat([kept, mine])
            else:
                rows = kept
        _write_csv(rows, path)
        self._files[path] = (self._file_key(path), rows)

    def _load_codebook(
        self, codebook: dict | str | pathlib.Path | None, labels: list
    ) -> dict:
        """Returns the codebook as {label: {"description": ..., "examples": [...]}}."""
        if isinstance(codebook, (str, pathlib.Path)):
            with open(codebook) as f:
                if re.search(r"\.ya?ml$", str(codebook)):
                    import yaml

                    codebook = yaml.safe_load(f)
                else:
                    codebook = json.load(f)
        if codebook is None:
            codebook = {}
        if not isinstance(codebook, dict):
            raise ValueError(
                "[ERROR] ``codebook`` must be a dictionary or a path to a JSON/YAML file."
            )
        unknown = set(codebook) - set(labels)
        if unknown:
            print(
                f"[WARNING] The codebook has entries for labels not in ``labels``: {sorted(unknown)}."
            )

        saved = {}
        if os.path.exists(self.codebook_file):
            with open(self.codebook_file) as f:
                saved = json.load(f)

        entries = {}
        for label in labels:
            entry = codebook.get(label, saved.get(label, {}))
            if isinstance(entry, str):
                entry = {"description": entry}
            examples = list(entry.get("examples", []))
            for example in saved.get(label, {}).get("examples", []):
                if example not in examples:
                    examples.append(example)
            entries[label] = {
                "description": entry.get("description", ""),
                "examples": [x for x in examples if x in self.patch_df.index],
            }
        return entries

    def _save_codebook(self) -> None:
        os.makedirs(self.annotations_dir, exist_ok=True)
        _write_json(self.codebook, self.codebook_file)

    def _patch_image(self, row: int) -> Image.Image:
        """Returns a patch at full size, from its file or its IIIF image."""
        patch = self.patch_df.iloc[row]
        path = patch[self.patch_paths_col]
        if _is_url(path):
            iiif = self._iiif_image(str(patch["parent_id"]))
            if iiif is None:
                raise FileNotFoundError(
                    f"[ERROR] Patch {patch.name} is a IIIF region, but its parent has "
                    "no ``iiif_service`` that can be read."
                )
            x0, y0, x1, y1 = (int(v) for v in patch["pixel_bounds"])
            return iiif.read(x0, y0, x1 - x0, y1 - y0)
        return Image.open(path).convert("RGB")

    def _thumb(self, row: int, size: int = 64) -> str:
        """Returns a small image of a patch as a data URL."""
        if (row, size) not in self._thumbs:
            img = self._patch_image(row).resize((size, size))
            self._thumbs[(row, size)] = self._to_data_url(img, "JPEG")
        return self._thumbs[(row, size)]

    def _push_codebook(self) -> None:
        self._view._codebook = [
            {
                "description": self.codebook[label]["description"],
                "examples": [
                    {
                        "id": str(x),
                        "thumb": self._thumb(self.patch_df.index.get_loc(x), 56),
                    }
                    for x in self.codebook[label]["examples"]
                ],
            }
            for label in self.labels
        ]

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
        images = self._feature_images(paths, size=32 if features == "colour" else 112)
        if features == "colour":
            array = colour_features(images)
        else:
            array = resnet18_features(images)
        os.makedirs(self.annotations_dir, exist_ok=True)
        np.save(cache, array)
        return array

    def _feature_images(self, paths: list, size: int) -> list:
        """
        Paths of local patches, and images of IIIF patches read from tiles a
        parent at a time (at least ``size`` pixels), in the order of ``paths``.
        """
        remote = [i for i, path in enumerate(paths) if _is_url(path)]
        if not remote:
            return paths
        images = list(paths)
        parent_ids = self.patch_df["parent_id"].astype(str).to_numpy()
        for parent_id in pd.unique(parent_ids[remote]):
            rows = [i for i in remote if parent_ids[i] == parent_id]
            iiif = self._iiif_image(parent_id)
            if iiif is None:
                raise FileNotFoundError(
                    f"[ERROR] The patches of {parent_id} are IIIF regions, but it has "
                    "no ``iiif_service`` that can be read."
                )
            bounds = [
                tuple(int(v) for v in self.patch_df["pixel_bounds"].iloc[i])
                for i in rows
            ]
            for i, img in zip(rows, iiif.patches(bounds, size=size)):
                images[i] = img
        return images

    def _get_overview(self, parent_id: str) -> tuple[str, list[float]]:
        """Returns a downscaled image of the parent (as a data URL) and its size."""
        if parent_id in self._overviews:
            return self._overviews[parent_id]

        rows = self.patch_df[self.patch_df["parent_id"].astype(str) == parent_id]
        bounds = np.array(rows["pixel_bounds"].to_list())
        size = (int(bounds[:, 2].max()), int(bounds[:, 3].max()))

        img = None
        iiif = self._iiif_image(parent_id)
        if iiif is not None:
            img = iiif.overview(self.overview_size)
            size = iiif.size
        elif self.parent_df is not None and "image_path" in self.parent_df.columns:
            parent_index = self.parent_df.index.astype(str)
            if parent_id in parent_index:
                path = self.parent_df.loc[parent_index == parent_id, "image_path"]
                if os.path.exists(path.iloc[0]):
                    img = Image.open(path.iloc[0])
                    size = img.size
                    # JPEGs can be decoded at a fraction of their size
                    img.draft("RGB", (self.overview_size, self.overview_size))
                    img = img.convert("RGB")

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

    def _iiif_image(self, parent_id: str) -> IIIFImage | None:
        """Returns the IIIF image of a parent, if it has an ``iiif_service``."""
        failed = self._iiif_failed.get(parent_id)
        if parent_id in self._iiif and (
            failed is None or time.monotonic() - failed < self.iiif_retry
        ):
            return self._iiif[parent_id]
        parent = self._parent_row(parent_id)
        service = None if parent is None else parent.get("iiif_service")
        iiif = None
        if isinstance(service, str) and service.startswith("http"):
            try:
                iiif = IIIFImage(service)
                self._iiif_failed.pop(parent_id, None)
            except Exception as err:
                if failed is None:
                    print(
                        f"[WARNING] Could not read the IIIF image of {parent_id} ({err}); "
                        "showing it without tiles for now (Groma tries again later)."
                    )
                self._iiif_failed[parent_id] = time.monotonic()
        self._iiif[parent_id] = iiif
        return iiif

    def _tile_info(self, parent_id: str) -> dict:
        """What the view needs to draw a parent's IIIF tiles (empty if none)."""
        iiif = self._iiif_image(parent_id)
        if iiif is None:
            return {}
        return {
            "id": iiif.id,
            "version": iiif.version,
            "width": iiif.width,
            "height": iiif.height,
            "tile_width": iiif._piece_width,
            "tile_height": iiif._piece_height,
            "scales": iiif.scale_factors,
        }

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
            self._view._sheet = self._sheet_info(parent_id)
            self._view._overview = overview
            self._view._tiles = self._tile_info(parent_id)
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
            notes = self.patch_df[NOTE_COLS].iloc[self._rows]
            self._view._cell_flags = [int(x == "unsure") for x in notes["flag"]]
            self._view._cell_notes = [
                int(isinstance(x, str) and x != "") for x in notes["note"]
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
                self._suggestion_shown[self._rows] = True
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
            "unsure": int((self.patch_df["flag"] == "unsure").sum()),
            "per_label": [int((self._y == i).sum()) for i in range(len(self.labels))],
            "acceptable": acceptable,
            "model_version": self.augur.version if self.augur is not None else 0,
        }
        if self._blind_sample is not None:
            done = int((self._y[self._blind_sample] >= 0).sum())
            self._view._stats = {
                **self._view._stats,
                "blind_sample": [done, len(self._blind_sample)],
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
        if "rows" in content:
            # from the review sheet, which spans all parent images
            rows = np.array(
                [r for r in content["rows"] if 0 <= r < len(self.patch_df)], dtype=int
            )
        else:
            cells = [c for c in content.get("cells", []) if 0 <= c < len(self._rows)]
            rows = self._rows[cells] if cells else np.array([], dtype=int)

        if kind == "label":
            if not 0 <= int(content.get("label", -1)) < len(self.labels):
                return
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
        elif kind == "flag":
            self._toggle_unsure(rows)
        elif kind == "note":
            self._set_note(int(content["cell"]), content.get("text", ""))
        elif kind == "example":
            self._toggle_example(int(content["cell"]))
        elif kind == "goto":
            self.goto(content["id"])
        elif kind == "review":
            self.review(
                label=content.get("label"),
                show=content.get("show", "all"),
                page=int(content.get("page", 0)),
            )
        elif kind == "close_review":
            self._review_state = None
            self._view._review = {}

    def _set_labels(
        self, rows: np.ndarray, label: int | np.ndarray, accepted: bool = False
    ) -> None:
        """Labels (or, with ``label=-1``, clears) patches and records provenance."""
        if len(rows) == 0:
            return
        ids = self.patch_df.index[rows]
        cols = [self.label_col] + PROVENANCE_COLS
        self._remember(rows)

        label = np.broadcast_to(np.asarray(label, dtype=int), rows.shape)
        if (label < 0).all():
            self.patch_df.loc[ids, cols] = None
        else:
            suggestions = self.augur.suggest() if self.augur is not None else None
            if accepted:
                source = "accepted"
            elif self.mode == "blind":
                # "human" if the suggestion was shown before, even if hidden now
                source = np.where(
                    self._suggestion_shown[rows], "human", "human_blind"
                ).tolist()
            else:
                source = "human"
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
            if accepted:
                self.patch_df.loc[ids, "threshold"] = self.threshold
            else:
                self._new_labels += len(rows)
        self._y[rows] = label
        self._after_change()

    def _remember(self, rows: np.ndarray) -> None:
        """Saves the state of patches so that the next change can be undone."""
        cols = [self.label_col] + PROVENANCE_COLS + ["flag"]
        ids = self.patch_df.index[rows]
        self._touched.update(ids)
        self._undo.append(
            (rows, self._y[rows].copy(), self.patch_df.loc[ids, cols].copy())
        )

    def _toggle_unsure(self, rows: np.ndarray) -> None:
        """Flags patches as "unsure" (or, if all are flagged, removes the flag)."""
        if len(rows) == 0:
            return
        self._remember(rows)
        ids = self.patch_df.index[rows]
        flagged = (self.patch_df.loc[ids, "flag"] == "unsure").all()
        self.patch_df.loc[ids, "flag"] = None if flagged else "unsure"
        self._save_notes()
        self._after_change()

    def _set_note(self, cell: int, text: str) -> None:
        """Sets the note of a patch (an empty text removes it)."""
        if not 0 <= cell < len(self._rows):
            return
        row = self._rows[cell]
        self._touched.add(self.patch_df.index[row])
        self.patch_df.loc[self.patch_df.index[row], "note"] = text.strip() or None
        self._save_notes()
        if self.auto_save and self._y[row] >= 0:
            self._auto_save()
        self._push_cells()
        self._refresh_review()
        if self._view._focus == cell:
            self._set_focus(cell)

    def _toggle_example(self, cell: int) -> None:
        """Pins a labelled patch as a codebook example of its label (or unpins it)."""
        if not 0 <= cell < len(self._rows):
            return
        row = self._rows[cell]
        if self._y[row] < 0:
            self._toast("Label this patch first, then pin it as an example.")
            return
        image_id = self.patch_df.index[row]
        label = self.labels[self._y[row]]
        examples = self.codebook[label]["examples"]
        if image_id in examples:
            examples.remove(image_id)
            self._toast(f"Removed from the examples of {label}.")
        else:
            examples.append(image_id)
            self._toast(f"Pinned as an example of {label}.")
        self._save_codebook()
        self._push_codebook()

    def _toast(self, text: str) -> None:
        """Shows a short message in the widget."""
        self._view.send({"kind": "toast", "text": text})

    def _after_change(self) -> None:
        """Saves and updates the view after labels or flags changed."""
        if self.auto_save:
            self._auto_save()
        if self.retrain_every is not None and self._new_labels >= self.retrain_every:
            self.retrain()
        self._push_cells()
        self._refresh_review()

    def _accept_rows(self, rows: np.ndarray) -> int:
        """Accepts suggestions at or above the threshold for unlabelled patches."""
        suggestions = self.augur.suggest() if self.augur is not None else None
        if suggestions is None or self.mode == "blind" or len(rows) == 0:
            return 0
        label_idx, confidence = suggestions
        rows = rows[(self._y[rows] < 0) & (confidence[rows] >= self.threshold)]
        if len(rows):
            warning = self._calibration_warning(self.threshold)
            if warning is not None:
                print(f"[WARNING] {warning}")
                self._toast(warning)
        self._set_labels(rows, label_idx[rows], accepted=True)
        return len(rows)

    def _calibration_warning(self, threshold: float) -> str | None:
        """
        Checks whether suggestions at or above the threshold have been shown to
        be reliable by hand labels made while they were suggested, and returns a
        warning if not (too few checked, or agreement below the threshold).
        """
        data = self.get_labelled_data()
        checked = data[
            (data["source"] != "accepted")
            & data["suggested_label"].notna()
            & (data["confidence"].astype(float) >= threshold)
        ]
        if len(checked) < self.min_checked:
            return (
                f"Only {len(checked)} suggestions at or above {threshold:.0%} "
                "confidence have been checked against hand labels, so it is not "
                "known yet how reliable they are. Label more patches by hand "
                "first, or see calibration()."
            )
        agreement = float(
            (checked[self.label_col] == checked["suggested_label"]).mean()
        )
        if agreement < threshold:
            return (
                f"Hand labels agreed with only {agreement:.0%} of the "
                f"{len(checked)} suggestions checked at or above {threshold:.0%} "
                "confidence, so accepted labels may be less reliable than the "
                "threshold suggests. See calibration()."
            )
        return None

    def _parent_row(self, parent_id: str) -> pd.Series | None:
        if self.parent_df is None:
            return None
        match = self.parent_df[self.parent_df.index.astype(str) == parent_id]
        return None if match.empty else match.iloc[0]

    def _sheet_info(self, parent_id: str) -> dict:
        """Returns what is known about a parent image, for the side panel."""
        info = {"id": parent_id, "fields": [], "url": ""}
        parent = self._parent_row(parent_id)
        if parent is None:
            return info
        for field in SHEET_FIELDS:
            value = parent.get(field)
            if value is not None and not (isinstance(value, float) and np.isnan(value)):
                if str(value) != parent_id:
                    info["fields"].append([field.replace("_", " "), str(value)])
        url = parent.get("url")
        if isinstance(url, str) and url.startswith("http"):
            info["url"] = url
        return info

    @staticmethod
    def _bounds(value) -> tuple | None:
        if isinstance(value, str):
            try:
                value = literal_eval(value)
            except (ValueError, SyntaxError):
                return None
        if isinstance(value, (tuple, list)) and len(value) == 4:
            return tuple(float(v) for v in value)
        return None

    @staticmethod
    def _to_lonlat(x: float, y: float, crs) -> tuple[float, float] | None:
        if not isinstance(crs, str) or crs.upper() in ["EPSG:4326", "WGS84", "CRS84"]:
            return (x, y) if -180 <= x <= 180 and -90 <= y <= 90 else None
        from pyproj import Transformer

        transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        return transformer.transform(x, y)

    def _location(self, row: int) -> tuple[float, float] | None:
        """Returns the (lat, lon) of a patch's centre, if it can be worked out."""
        patch = self.patch_df.iloc[row]
        bounds = self._bounds(patch.get("coordinates"))
        if bounds is not None:
            lonlat = self._to_lonlat(
                (bounds[0] + bounds[2]) / 2,
                (bounds[1] + bounds[3]) / 2,
                patch.get("crs"),
            )
        else:
            # interpolate within the parent's bounds (north up)
            parent = self._parent_row(str(patch["parent_id"]))
            bounds = None if parent is None else self._bounds(parent.get("coordinates"))
            if bounds is None:
                return None
            width, height = self._get_overview(str(patch["parent_id"]))[1]
            x0, y0, x1, y1 = patch["pixel_bounds"]
            fx, fy = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height
            lonlat = self._to_lonlat(
                bounds[0] + fx * (bounds[2] - bounds[0]),
                bounds[3] - fy * (bounds[3] - bounds[1]),
                parent.get("crs"),
            )
        if lonlat is None:
            return None
        return lonlat[1], lonlat[0]

    def _set_focus(self, cell: int) -> None:
        """Shows a patch at full resolution in the side panel."""
        if not 0 <= cell < len(self._rows):
            self._view._focus = -1
            return
        row = self._rows[cell]
        patch = self.patch_df.iloc[row]
        img = self._patch_image(row)
        scale = 256 / max(img.size)
        resample = Image.NEAREST if scale > 1 else Image.LANCZOS
        img = img.resize(
            (max(1, round(img.size[0] * scale)), max(1, round(img.size[1] * scale))),
            resample,
        )
        suggestions = self.augur.suggest() if self.augur is not None else None
        source = patch["source"] if isinstance(patch["source"], str) else ""
        info = {
            "id": str(patch.name),
            "source": source,
            "unsure": patch["flag"] == "unsure",
            "note": patch["note"] if isinstance(patch["note"], str) else "",
        }
        location = self._location(row)
        if location is not None:
            lat, lon = (round(v, 6) for v in location)
            info["lat"], info["lon"] = lat, lon
            info["links"] = [
                [name, template.format(lat=lat, lon=lon, zoom=17)]
                for name, template in self.context_links.items()
            ]
        if suggestions is not None and self.mode == "suggest":
            info["suggested"] = self.labels[suggestions[0][row]]
            info["confidence"] = round(float(suggestions[1][row]), 3)
        with self._view.hold_sync():
            self._view._focus = cell
            self._view._focus_image = self._to_data_url(img)
            self._view._focus_info = info

    def _auto_save(self) -> None:
        self._save_rows(self.annotations_file, self.get_labelled_data(sort=True))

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
        self.features = "external"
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

        Notes
        -----
        Suggestions are accepted either way, but a warning is shown when fewer
        than ``min_checked`` suggestions at or above the threshold have been
        checked against hand labels, or when hand labels agreed with them less
        often than the threshold implies (see ``calibration``).
        """
        if threshold is not None:
            self.threshold = threshold
        return self._accept_rows(np.arange(len(self.patch_df)))

    def next(self) -> None:
        """
        Focuses the next patch to label: in "suggest" mode the unlabelled patch
        with the least certain suggestion, in "blind" mode the next patch of the
        blind sample (see ``sample_blind``) or else a random unlabelled patch,
        and before any suggestions can be made a random unlabelled patch.
        Patches marked unsure are skipped.
        """
        unsure = (self.patch_df["flag"] == "unsure").to_numpy()
        if self._blind_sample is not None and self.mode == "blind":
            todo = [r for r in self._blind_sample if self._y[r] < 0 and not unsure[r]]
            if not todo:
                print("[INFO] The blind sample is done.")
                self._toast("The blind sample is done.")
                return
            self._reveal(np.array([todo[0]]))
            self._view._query = int(np.flatnonzero(self._rows == todo[0])[0])
            return
        unlabelled = np.flatnonzero((self._y < 0) & ~unsure)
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
        self._save_notes()
        self._reveal(rows)
        self._refresh_review()

    def _reveal(self, rows: np.ndarray) -> None:
        """Shows patches: focuses the first and, if there are several, selects all."""
        parent_id = str(self.patch_df["parent_id"].iloc[rows[0]])
        if parent_id != self.parent_id:
            self._show_parent(parent_id)
        self._push_cells()
        cells = [int(c) for c in np.flatnonzero(np.isin(self._rows, rows))]
        self._set_focus(cells[0])
        self._view.send({"kind": "reveal", "cells": cells})

    def goto(self, image_id: str) -> None:
        """
        Shows and focuses a patch.

        Parameters
        ----------
        image_id : str
            ID of the patch.
        """
        if image_id not in self.patch_df.index:
            raise ValueError(f"[ERROR] No patch with ID {image_id}.")
        self._reveal(np.array([self.patch_df.index.get_loc(image_id)]))

    def _review_query(self, label: int | None, show: str) -> np.ndarray:
        """Returns the rows shown in the review sheet, in order."""
        df = self.patch_df
        mask = np.ones(len(df), dtype=bool)
        if label is not None and label >= 0:
            mask &= self._y == label
        if show == "disagree":
            mask &= df.index.isin(self.disagreements().index)
        elif show == "unsure":
            mask &= (df["flag"] == "unsure").to_numpy()
        elif show == "notes":
            mask &= df["note"].notna().to_numpy()
        else:
            mask &= self._y >= 0
            if show == "human":
                mask &= df["source"].isin(["human", "human_blind"]).to_numpy()
            elif show == "accepted":
                mask &= (df["source"] == "accepted").to_numpy()
        rows = np.flatnonzero(mask)

        if show == "accepted":
            # least confident first: those are the likeliest mistakes
            confidence = pd.to_numeric(df["confidence"].iloc[rows], errors="coerce")
            return rows[np.argsort(confidence.fillna(0).to_numpy(), kind="stable")]
        bounds = df["pixel_bounds"].iloc[rows]
        order = np.lexsort(
            (
                [b[0] for b in bounds],
                [b[1] for b in bounds],
                df["parent_id"].iloc[rows].astype(str).to_numpy(),
            )
        )
        return rows[order]

    def _load_blind_sample(self) -> None:
        ids = pd.read_csv(self.blind_sample_file, index_col=0).index
        ids = ids[ids.isin(self.patch_df.index)]
        self._blind_sample = self.patch_df.index.get_indexer(ids)

    def sample_blind(self, n: int = 200, seed: int = 0, resample: bool = False) -> list:
        """
        Sets aside a random sample of patches to label blind (with suggestions
        hidden), e.g. as evaluation data, and switches to "blind" mode: ``next``
        then goes through the sample.

        The sample is spread over the parent images in proportion to their
        number of patches and only drawn from patches you have not labelled yet.
        It is saved in ``annotations_dir`` and shared by everyone annotating
        this task, so that all annotators label the same patches (which also
        lets their agreement be measured).

        Parameters
        ----------
        n : int, optional
            Number of patches, by default 200.
        seed : int, optional
            Random seed, by default 0.
        resample : bool, optional
            Whether to draw a new sample even if one was saved for this task, by
            default False.

        Returns
        -------
        list
            The IDs of the patches in the sample, in the order they are shown.
        """
        if self._blind_sample is not None and not resample:
            print(
                f"[INFO] Using the blind sample saved for this task ({len(self._blind_sample)} patches)."
                " Pass ``resample=True`` to draw a new one."
            )
        else:
            candidates = np.flatnonzero(self._y < 0)
            if n > len(candidates):
                raise ValueError(
                    f"[ERROR] Only {len(candidates)} patches are unlabelled, so ``n`` cannot be {n}."
                )
            rng = np.random.default_rng(seed)
            parents = self.patch_df["parent_id"].astype(str).to_numpy()[candidates]
            groups = {p: candidates[parents == p] for p in sorted(set(parents))}
            # proportional allocation, largest remainders first
            exact = {p: n * len(rows) / len(candidates) for p, rows in groups.items()}
            quota = {p: int(x) for p, x in exact.items()}
            for p in sorted(exact, key=lambda p: exact[p] - quota[p], reverse=True)[
                : n - sum(quota.values())
            ]:
                quota[p] += 1
            sample = np.concatenate(
                [
                    rng.choice(rows, size=quota[p], replace=False)
                    for p, rows in groups.items()
                ]
            )
            self._blind_sample = rng.permutation(sample)
            os.makedirs(self.annotations_dir, exist_ok=True)
            _write_csv(
                pd.DataFrame(
                    {"parent_id": self.patch_df["parent_id"].iloc[self._blind_sample]},
                    index=self.patch_df.index[self._blind_sample],
                ),
                self.blind_sample_file,
            )
            print(f"[INFO] Drew a blind sample of {n} patches.")
            seen = int(self._suggestion_shown[self._blind_sample].sum())
            if seen:
                print(
                    f"[WARNING] Suggestions for {seen} of these patches have been shown "
                    'already, so their labels will be recorded as "human", not '
                    '"human_blind". For a fully blind sample, draw it before '
                    "labelling with suggestions."
                )
        self.mode = "blind"
        self._push_stats()
        return list(self.patch_df.index[self._blind_sample])

    def review(
        self, label: str | int | None = None, show: str = "all", page: int = 0
    ) -> None:
        """
        Opens the review sheet: a grid of labelled (or flagged) patches to check
        and correct.

        Parameters
        ----------
        label : str, int or None, optional
            Only show patches with this label (name or index). If None, show all
            labels. By default None.
        show : str, optional
            "all" (all labelled patches), "human" (labelled by hand),
            "accepted" (accepted suggestions, least confident first), "unsure",
            "notes" or "disagree" (patches other annotators labelled
            differently), by default "all".
        page : int, optional
            Page to show (48 patches per page), by default 0.
        """
        if show not in REVIEW_FILTERS:
            raise ValueError(f"[ERROR] ``show`` must be one of {REVIEW_FILTERS}.")
        if isinstance(label, str):
            if label not in self.labels:
                raise ValueError(f"[ERROR] {label} is not in ``labels``.")
            label = self.labels.index(label)
        rows = self._review_query(label, show)
        pages = max(1, -(-len(rows) // REVIEW_PAGE))
        page = min(max(page, 0), pages - 1)
        self._review_state = {
            "label": -1 if label is None else int(label),
            "show": show,
            "page": page,
            "pages": pages,
            "total": int(len(rows)),
        }
        self._review_rows = rows[page * REVIEW_PAGE : (page + 1) * REVIEW_PAGE]
        self._refresh_review()

    def _refresh_review(self) -> None:
        """Updates the patches on the review page (they stay until it is changed)."""
        if self._review_state is None:
            return
        df = self.patch_df
        others = {}
        if self._review_state["show"] == "disagree":
            table = self.disagreements().drop(columns=[self.username], errors="ignore")
            others = {
                image_id: " \u00b7 ".join(
                    f"{name}: {label}" for name, label in row.dropna().items()
                )
                for image_id, row in table.iterrows()
            }
        items = []
        for row in self._review_rows:
            confidence = df["confidence"].iloc[row]
            note = df["note"].iloc[row]
            items.append(
                {
                    "row": int(row),
                    "id": str(df.index[row]),
                    "thumb": self._thumb(row, 96),
                    "label": int(self._y[row]),
                    "source": (
                        df["source"].iloc[row]
                        if isinstance(df["source"].iloc[row], str)
                        else ""
                    ),
                    "confidence": None if pd.isna(confidence) else float(confidence),
                    "unsure": df["flag"].iloc[row] == "unsure",
                    "note": note if isinstance(note, str) else "",
                    "others": others.get(df.index[row], ""),
                }
            )
        self._view._review = {**self._review_state, "items": items}

    def get_notes(self) -> pd.DataFrame:
        """
        Returns all patches with a note or an "unsure" flag, labelled or not.

        Returns
        -------
        pandas.DataFrame
            ``label``, ``parent_id``, ``flag`` and ``note`` per patch, indexed by
            image ID.
        """
        has_notes = self.patch_df[NOTE_COLS].notna().any(axis=1)
        return self.patch_df.loc[has_notes, [self.label_col, "parent_id"] + NOTE_COLS]

    def get_labelled_data(
        self,
        sort: bool = True,
        index_labels: bool = False,
        include_paths: bool = True,
        provenance: bool = True,
        notes: bool = True,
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
        notes : bool, optional
            Whether to include the ``flag`` ("unsure") and ``note`` of each
            patch, by default True.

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
        if notes:
            cols += NOTE_COLS
        return labelled[cols]

    def export(
        self,
        patches_dir: str | pathlib.Path | None = None,
        annotations_file: str | pathlib.Path | None = None,
        overwrite: bool = False,
    ) -> str:
        """
        Saves the labelled patches that are IIIF regions as image files and
        writes an annotations file pointing at them, ready for
        ``AnnotationsLoader``. Patches that are already files keep their paths.

        Parameters
        ----------
        patches_dir : str, pathlib.Path or None, optional
            Folder for the patch images. If None, a folder next to the
            annotations file (``<task>_#<username>#_patches``). By default None.
        annotations_file : str, pathlib.Path or None, optional
            The annotations file to write. If None,
            ``<task>_#<username>#_export.csv`` in ``annotations_dir``. By
            default None.
        overwrite : bool, optional
            Whether to save patch images again that were already exported, by
            default False (so an interrupted export can be resumed).

        Returns
        -------
        str
            The path of the annotations file.

        Notes
        -----
        Patches are saved at full size as PNG, named by their image ID.
        Patches at the right and bottom edges of a map are padded to the full
        patch size (anchored top left), as ``MapImages.patchify_all()`` does.
        Accepted suggestions are exported too, with their ``source``;
        ``AnnotationsLoader.load()`` leaves them out unless
        ``include_accepted=True``. The IIIF region of each exported patch is
        kept in the ``iiif_region`` column.
        """
        base = self.annotations_file[: -len(".csv")]
        patches_dir = pathlib.Path(patches_dir or base + "_patches")
        annotations_file = str(annotations_file or base + "_export.csv")

        data = self.get_labelled_data()
        remote = [
            i for i, path in enumerate(data[self.patch_paths_col]) if _is_url(path)
        ]
        data["iiif_region"] = None
        if remote:
            patches_dir.mkdir(parents=True, exist_ok=True)
            print(f"[INFO] Saving {len(remote)} patches from IIIF to {patches_dir}.")
        sizes = {}
        for n, i in enumerate(remote, 1):
            image_id = data.index[i]
            parent_id = str(data["parent_id"].iloc[i])
            if parent_id not in sizes:
                sizes[parent_id] = self._patch_size(parent_id)
            path = patches_dir / image_id
            if overwrite or not path.exists():
                iiif = self._iiif_image(parent_id)
                if iiif is None:
                    raise FileNotFoundError(
                        f"[ERROR] Patch {image_id} is a IIIF region, but its parent "
                        "has no ``iiif_service`` that can be read."
                    )
                x0, y0, x1, y1 = (int(v) for v in data["pixel_bounds"].iloc[i])
                img = iiif.read(x0, y0, x1 - x0, y1 - y0)
                width, height = sizes[parent_id]
                if img.size != (width, height) and (
                    x1 == iiif.width or y1 == iiif.height
                ):
                    # pad with black, anchored top left, without scaling
                    canvas = Image.new(
                        "RGB", (max(width, img.width), max(height, img.height))
                    )
                    canvas.paste(img, (0, 0))
                    img = canvas
                tmp = path.with_name(path.name + ".tmp")
                img.save(tmp, format="PNG")
                tmp.replace(path)
            data.iloc[i, data.columns.get_loc("iiif_region")] = data[
                self.patch_paths_col
            ].iloc[i]
            data.iloc[i, data.columns.get_loc(self.patch_paths_col)] = str(
                path.resolve()
            )
            if n % 500 == 0:
                print(f"[INFO] {n} of {len(remote)} saved.")

        os.makedirs(os.path.dirname(os.path.abspath(annotations_file)), exist_ok=True)
        data.to_csv(annotations_file)
        print(f"[INFO] Wrote {len(data)} annotations to {annotations_file}.")
        return annotations_file

    def _patch_size(self, parent_id: str) -> tuple[int, int]:
        """The usual (largest) patch width and height of a parent."""
        bounds = self.patch_df.loc[
            self.patch_df["parent_id"].astype(str) == parent_id, "pixel_bounds"
        ]
        return (
            max(int(b[2]) - int(b[0]) for b in bounds),
            max(int(b[3]) - int(b[1]) for b in bounds),
        )

    def _annotators(self, include_accepted: bool = False) -> pd.DataFrame:
        """
        Returns everyone's labels for this task (one column per annotator), read
        from the annotation files in ``annotations_dir``.
        """
        prefix = self.task_name.replace(" ", "_") + "_#"
        columns = {}
        for path in sorted(
            glob.glob(os.path.join(self.annotations_dir, prefix + "*#.csv"))
        ):
            name = os.path.basename(path)[len(prefix) : -len("#.csv")]
            if name == self.username:
                continue
            other = self._colleague_file(path)
            if other is None:
                continue
            if "source" in other.columns and not include_accepted:
                # files from the old Annotator have no source: all by hand
                other = other[other["source"] != "accepted"]
            columns[name] = other[self.label_col]

        mine = self.get_labelled_data()
        if not include_accepted:
            mine = mine[mine["source"] != "accepted"]
        # others' labels are read as text
        columns[self.username] = mine[self.label_col].astype(str)
        table = pd.DataFrame(columns)
        return table[table.index.isin(self.patch_df.index)]

    def _colleague_file(self, path: str) -> pd.DataFrame | None:
        """
        Reads another annotator's file (again only if it changed), or warns
        once and returns None if it cannot be used.
        """
        key = self._file_key(path)
        if key is None:
            return None
        if path in self._files and self._files[path][0] == key:
            return self._files[path][1]
        other, problem = None, None
        try:
            other = _read_annotations(path, self.label_col)
            if self.label_col not in other.columns:
                problem = f"it has no ``{self.label_col}`` column"
        except EmptyDataError:
            problem = "it is empty"
        except (ParserError, UnicodeDecodeError, ValueError) as err:
            problem = str(err)
        if problem is not None:
            other = None
            if (path, key) not in self._warned:
                self._warned.add((path, key))
                print(f"[WARNING] Leaving out {path}: {problem}.")
        self._files[path] = (key, other)
        return other

    def agreement(self, include_accepted: bool = False) -> pd.DataFrame:
        """
        Reports how well annotators agree, using everyone's annotation files for
        this task in ``annotations_dir`` (files named
        ``<task_name>_#<username>#.csv``).

        Parameters
        ----------
        include_accepted : bool, optional
            Whether to count accepted suggestions. They make agreement look
            higher than it is, so by default False.

        Returns
        -------
        pandas.DataFrame
            One row per pair of annotators and one for all of them: number of
            patches labelled by both (or at least two), share agreed on,
            Cohen's kappa and Krippendorff's alpha.
        """
        table = self._annotators(include_accepted)
        if table.shape[1] < 2:
            print(
                f"[INFO] No other annotators' files for this task in {self.annotations_dir}."
            )
        return agreement_table(table)

    def disagreements(self, include_accepted: bool = False) -> pd.DataFrame:
        """
        Returns the patches that annotators labelled differently.

        Parameters
        ----------
        include_accepted : bool, optional
            Whether to count accepted suggestions, by default False.

        Returns
        -------
        pandas.DataFrame
            One row per patch and one column per annotator.
        """
        table = self._annotators(include_accepted)
        shared = table[table.notna().sum(axis=1) >= 2]
        return shared[shared.apply(lambda row: row.dropna().nunique() > 1, axis=1)]

    def report(self, path: str | pathlib.Path | None = None) -> Report:
        """
        Summarises how the annotations were made, for the methods section of a
        paper: who labelled what and when, how many labels were made by hand,
        blind or accepted from suggestions (and at which thresholds), how the
        suggestions were made, how often people agreed with them, and how well
        annotators agree with each other.

        Parameters
        ----------
        path : str, pathlib.Path or None, optional
            If given, the report is also saved there (as Markdown). By default
            None.

        Returns
        -------
        Report
            The report as Markdown text (shown formatted in a notebook).
        """
        from importlib.metadata import PackageNotFoundError, version

        try:
            mr_version = version("mapreader")
        except PackageNotFoundError:
            mr_version = "unknown"

        data = self.get_labelled_data()
        src = data["source"]
        n_human = int(src.isin(["human", "human_blind"]).sum())
        n_blind = int((src == "human_blind").sum())
        n_accepted = int((src == "accepted").sum())
        dates = pd.to_datetime(data["annotated_at"], errors="coerce").dropna()
        thresholds = sorted(
            pd.to_numeric(data.loc[src == "accepted", "threshold"], errors="coerce")
            .dropna()
            .unique()
        )
        table = self._annotators()
        annotators = list(table.columns)

        def pct(a, b):
            return f"{100 * a / b:.1f}%" if b else "n/a"

        def count(n, word, plural=None):
            return f"{n} {word if n == 1 else plural or word + 's'}"

        lines = [
            f"# Annotation report: {self.task_name}",
            "",
            f"Generated {datetime.now(timezone.utc):%Y-%m-%d} with Groma (MapReader {mr_version}).",
            "",
            "## Summary",
            "",
        ]
        text = (
            f"{len(data)} of {count(len(self), 'patch', 'patches')} "
            f"({pct(len(data), len(self))}) from "
            f"{count(self.patch_df['parent_id'].nunique(), 'parent image')} "
            f"were labelled by {self.username}"
        )
        if not dates.empty:
            first, last = f"{dates.min():%Y-%m-%d}", f"{dates.max():%Y-%m-%d}"
            text += f" on {first}" if first == last else f" between {first} and {last}"
        text += (
            f", using the labels {', '.join(self.labels)}. "
            f"{count(n_human, 'label was', 'labels were')} made by hand"
        )
        if n_blind:
            text += f" ({n_blind} of them blind, with suggestions hidden)"
        if n_accepted:
            text += (
                f" and {count(n_accepted, 'was a suggestion', 'were suggestions')} accepted in bulk at a confidence of "
                f"at least {', '.join(f'{t:.2f}' for t in thresholds)}"
            )
        text += "."
        if self.augur is not None and self.features == "external":
            text += " Suggestions came from predictions of another model."
        elif self.augur is not None:
            text += (
                f" Suggestions came from a logistic regression on {self.features} "
                f"features of each patch, blended with its neighbours "
                f"(weight {self.smoothing}), retrained "
                + (
                    f"after every {self.retrain_every} new labels"
                    if self.retrain_every
                    else "on request"
                )
                + "; accepted suggestions were "
                + ("" if self.train_on_accepted else "not ")
                + "used to train the suggestions."
            )
        n_unsure = int((self.patch_df["flag"] == "unsure").sum())
        n_notes = int(self.patch_df["note"].notna().sum())
        if n_unsure or n_notes:
            text += (
                f" {count(n_unsure, 'patch was', 'patches were')} marked unsure and "
                f"{count(n_notes, 'has a note', 'have notes')}."
            )
        if self._blind_sample is not None:
            done = int((self._y[self._blind_sample] >= 0).sum())
            text += (
                f" A random sample of {len(self._blind_sample)} patches, stratified by "
                f"parent image, was set aside for blind labelling ({done} done)."
            )
        lines += [text, ""]

        lines += [
            "## Labels",
            "",
            "| label | by hand | of which blind | accepted | total | definition |",
            "|---|---|---|---|---|---|",
        ]
        for label in self.labels:
            rows = data[data[self.label_col] == label]
            lines.append(
                f"| {label} | {int(rows['source'].isin(['human', 'human_blind']).sum())} "
                f"| {int((rows['source'] == 'human_blind').sum())} "
                f"| {int((rows['source'] == 'accepted').sum())} | {len(rows)} "
                f"| {self.codebook[label]['description']} |"
            )
        lines.append("")
        if (data["source"] == "accepted").any():
            lines += [
                "Accepted suggestions are left out when the annotations are loaded "
                "for training with ``AnnotationsLoader``, unless "
                "``include_accepted=True`` is passed.",
                "",
            ]

        calibration = self.calibration()
        if calibration["n"].sum():
            lines += [
                "## Agreement with suggestions",
                "",
                "How often hand labels agreed with the suggestion recorded when they "
                "were made (for blind labels the suggestion was hidden).",
                "",
                "| suggestion confidence | labels | agreed |",
                "|---|---|---|",
            ]
            for interval, row in calibration.iterrows():
                if row["n"]:
                    lines.append(
                        f"| {interval} | {int(row['n'])} | {100 * row['agreement']:.0f}% |"
                    )
            lines.append("")

        if len(annotators) > 1:
            agreement = agreement_table(table)
            lines += [
                "## Agreement between annotators",
                "",
                f"Annotators: {', '.join(annotators)}. Hand labels only.",
                "",
                "| annotators | patches | agreed | Cohen's kappa | Krippendorff's alpha |",
                "|---|---|---|---|---|",
            ]
            for name, row in agreement.iterrows():
                kappa = (
                    "" if pd.isna(row["cohen_kappa"]) else f"{row['cohen_kappa']:.2f}"
                )
                alpha = (
                    ""
                    if pd.isna(row["krippendorff_alpha"])
                    else f"{row['krippendorff_alpha']:.2f}"
                )
                agreed = (
                    ""
                    if pd.isna(row["agreement"])
                    else f"{100 * row['agreement']:.0f}%"
                )
                lines.append(
                    f"| {name} | {int(row['patches'])} | {agreed} | {kappa} | {alpha} |"
                )
            lines.append("")

        report = Report("\n".join(lines))
        if path is not None:
            pathlib.Path(path).write_text(report)
        return report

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
