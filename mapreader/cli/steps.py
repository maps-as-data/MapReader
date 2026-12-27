"""The pipeline's steps, as plain functions.

The command-line interface in ``cli.py`` only parses options and calls these, so
everything here can also be used from Python or a notebook.
"""

from __future__ import annotations

import contextlib
import csv
import glob
import os
import pathlib
import shutil
from typing import TYPE_CHECKING

from mapreader.cli.project import Project

if TYPE_CHECKING:
    import pandas as pd
from mapreader.cli.runlog import fingerprint

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

# The saved ClassifierContainer in models/<task>/. MapReader's ``save`` also writes
# model_classifier.pkl and model_state_dict_classifier.pkl beside it.
MODEL_FILE = "classifier.pkl"

# Each step: the folder it writes to, the steps it builds on, and how to count
# what is on disk. Steps are listed in pipeline order.
STEPS = {
    "download": {"folder": "maps", "after": [], "unit": "maps"},
    "patchify": {"folder": "patches", "after": ["download"], "unit": "patches"},
    "annotate": {"folder": "annotations", "after": ["patchify"], "unit": "labels"},
    "train": {"folder": "models", "after": ["patchify", "annotate"], "unit": "models"},
    "predict": {"folder": "predictions", "after": ["train"], "unit": "tasks"},
    "export": {"folder": "predictions", "after": ["predict"], "unit": None},
}


def init(
    path: str | pathlib.Path = ".",
    name: str | None = None,
    source: str = "nls-tiles",
    layer: str | None = None,
    url: str | None = None,
    sheet_index: str | None = None,
    zoom: int = 14,
    force: bool = False,
) -> Project:
    """Make a new MapReader project.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        The folder to make the project in, by default ".".
    name : str or None, optional
        The project's name, by default the folder's name.
    source : str, optional
        Where the maps come from: "nls-tiles", "iiif" or "local", by default "nls-tiles".
    layer : str or None, optional
        A known tile layer (see ``project.LAYERS``), which sets ``url``, by default None.
    url : str or None, optional
        The tile URL, with ``{z}``, ``{x}`` and ``{y}``, by default None.
    sheet_index : str or None, optional
        The sheet metadata file (.json), for "nls-tiles" projects, by default None.
    zoom : int, optional
        The zoom level to download tiles at, by default 14.
    force : bool, optional
        Whether to overwrite an existing ``mapreader.toml``, by default False.

    Returns
    -------
    Project
        The new project.
    """
    project = Project.create(
        path,
        name=name,
        source=source,
        layer=layer,
        url=url,
        sheet_index=sheet_index,
        zoom=zoom,
        force=force,
    )
    with project.log.record(
        "init",
        {"name": project.name, "source": source, "layer": layer},
    ) as run:
        run.add_output("mapreader.toml")
    return project


@contextlib.contextmanager
def _working_dir(path: pathlib.Path):
    # MapReader writes some files (e.g. the tile cache) to the working directory.
    before = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(before)


def _list_maps(project: Project) -> list[pathlib.Path]:
    return sorted(
        p
        for p in project.path("maps").iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def download(
    project: Project,
    wfs_ids: list[int] | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    polygon: str | pathlib.Path | None = None,
    point: tuple[float, float] | None = None,
    line: tuple[float, float, float, float] | None = None,
    search: str | None = None,
    columns: list[str] | None = None,
    intersects: bool = False,
    all_sheets: bool = False,
    iiif: list[str] | None = None,
    georeferenced: bool = False,
    zoom: int | None = None,
    overwrite: bool = False,
    force: bool = False,
    dry_run: bool = False,
) -> int:
    """Download map sheets into the project's ``maps`` folder.

    For "nls-tiles" projects, sheets are found in the sheet index by one or more
    queries (their results are combined) and built from tiles with
    :class:`mapreader.SheetDownloader`. For "iiif" projects, maps are saved from IIIF
    manifests with :class:`mapreader.IIIFDownloader`. Sheets already in ``maps``
    are skipped, so a download that stopped can be run again.

    Parameters
    ----------
    project : Project
        The project.
    wfs_ids : list of int or None, optional
        Sheets to find by WFS ID number, by default None.
    bbox : tuple of float or None, optional
        Sheets to find within ``(min_lon, min_lat, max_lon, max_lat)``, by default None.
    polygon : str or pathlib.Path or None, optional
        A GeoJSON (or other vector) file; sheets are found within its shapes, by default None.
    point : tuple of float or None, optional
        Sheets to find containing ``(lon, lat)``, by default None.
    line : tuple of float or None, optional
        Sheets to find crossing the line ``(lon1, lat1, lon2, lat2)``, by default None.
    search : str or None, optional
        Sheets to find by text (or a regular expression) in their metadata, by default None.
    columns : list of str or None, optional
        The metadata columns ``search`` looks in, by default all.
    intersects : bool, optional
        Whether ``bbox`` and ``polygon`` find sheets that overlap them, not just those
        wholly within them, by default False.
    all_sheets : bool, optional
        Whether to download every sheet in the sheet index, by default False.
    iiif : list of str or None, optional
        IIIF manifest URLs, by default the ``manifests`` in ``mapreader.toml``.
    georeferenced : bool, optional
        Whether to save IIIF maps as georeferenced GeoTIFFs, by default False.
    zoom : int or None, optional
        The zoom level, by default the ``zoom`` in ``mapreader.toml``.
    overwrite : bool, optional
        Whether to download sheets that are already in ``maps`` again, by default False.
    force : bool, optional
        Whether to go ahead with a download estimated at over 100 MB, by default False.
    dry_run : bool, optional
        Whether to only list the sheets found, without downloading, by default False.

    Returns
    -------
    int
        The number of sheets found (with ``dry_run``) or of maps now in ``maps``.
    """
    source = project.config.get("source", {})
    kind = source.get("kind", "nls-tiles")
    maps_dir = project.path("maps")

    if kind == "local":
        raise ValueError(
            f'[ERROR] This is a "local" project, so there is nothing to download. Copy your map images into {maps_dir}.'
        )

    if kind == "iiif":
        manifests = list(iiif or source.get("manifests") or [])
        if not manifests:
            raise ValueError(
                "[ERROR] No IIIF manifests given. Pass ``iiif`` (--iiif) or list ``manifests`` under [source] in mapreader.toml."
            )
        if dry_run:
            for manifest in manifests:
                print(f"[INFO] Would download {manifest}")
            return len(manifests)
        try:
            from mapreader.download.iiif_downloader import IIIFDownloader
        except ImportError as err:
            raise ImportError(
                f"[ERROR] IIIF downloads need piffle, which MapReader installs separately ({err})."
            ) from err

        args = {"iiif": manifests, "georeferenced": georeferenced}
        with project.log.record("download", args) as run, _working_dir(project.root):
            downloader = IIIFDownloader(manifests)
            if georeferenced:
                downloader.save_georeferenced_maps(path_save="maps")
            else:
                downloader.save_maps(path_save="maps")
            run.add_output("maps")
        return len(_list_maps(project))

    url = source.get("url")
    sheet_index = source.get("sheet_index")
    if not url:
        raise ValueError("[ERROR] No tile ``url`` under [source] in mapreader.toml.")
    if not sheet_index or not pathlib.Path(sheet_index).expanduser().is_file():
        raise ValueError(
            f"[ERROR] Sheet index not found: {sheet_index!r}. Set ``sheet_index`` under [source] in mapreader.toml to your sheet metadata (.json) file."
        )
    zoom = int(zoom if zoom is not None else source.get("zoom", 14))
    queries = [wfs_ids, bbox, polygon, point, line, search]
    if not all_sheets and all(q is None or q == [] for q in queries):
        raise ValueError(
            "[ERROR] Say which sheets to download: by WFS ID, bounding box, polygon, point, line or search text, or all of them."
        )

    from mapreader.download.downloader_utils import (
        create_line_from_latlons,
        create_polygon_from_latlons,
    )
    from mapreader.download.sheet_downloader import SheetDownloader

    sd = SheetDownloader(str(pathlib.Path(sheet_index).expanduser()), url)
    sd.get_grid_bb(zoom)
    mode = "intersects" if intersects else "within"

    if not all_sheets:
        if wfs_ids:
            sd.query_map_sheets_by_wfs_ids(list(wfs_ids), append=True)
        if bbox is not None:
            min_lon, min_lat, max_lon, max_lat = bbox
            sd.query_map_sheets_by_polygon(
                create_polygon_from_latlons(min_lat, min_lon, max_lat, max_lon),
                mode=mode,
                append=True,
            )
        if polygon is not None:
            import geopandas as gpd

            shapes = gpd.read_file(polygon)
            if shapes.crs is not None and shapes.crs != sd.crs:
                shapes = shapes.to_crs(sd.crs)
            shape = shapes.union_all()
            for part in getattr(shape, "geoms", [shape]):
                if part.geom_type != "Polygon":
                    raise ValueError(
                        f"[ERROR] {polygon} must hold polygons, not {part.geom_type}."
                    )
                sd.query_map_sheets_by_polygon(part, mode=mode, append=True)
        if point is not None:
            sd.query_map_sheets_by_coordinates(tuple(point), append=True)
        if line is not None:
            lon1, lat1, lon2, lat2 = line
            sd.query_map_sheets_by_line(
                create_line_from_latlons((lat1, lon1), (lat2, lon2)), append=True
            )
        if search is not None:
            sd.query_map_sheets_by_string(search, columns=columns, append=True)

        if len(sd.found_queries) == 0:
            raise ValueError("[ERROR] No sheets match. Nothing to download.")

    found = len(sd.metadata) if all_sheets else len(sd.found_queries)
    if dry_run:
        if not all_sheets:
            sd.print_found_queries()
        print(f"[INFO] {found} sheet(s) found. Nothing was downloaded (dry run).")
        return found

    args = {
        "wfs_ids": list(wfs_ids) if wfs_ids else None,
        "bbox": list(bbox) if bbox is not None else None,
        "polygon": str(polygon) if polygon is not None else None,
        "point": list(point) if point is not None else None,
        "line": list(line) if line is not None else None,
        "search": search,
        "columns": columns,
        "mode": mode,
        "all_sheets": all_sheets,
        "zoom": zoom,
        "url": url,
    }
    args = {k: v for k, v in args.items() if v is not None and v is not False}
    with project.log.record("download", args) as run, _working_dir(project.root):
        run.add_input(pathlib.Path(sheet_index).expanduser())
        if all_sheets:
            sd.download_all_map_sheets(
                path_save="maps", overwrite=overwrite, force=force
            )
        else:
            sd.download_map_sheets_by_queries(
                path_save="maps", overwrite=overwrite, force=force
            )
        run.add_output("maps")
    return len(_list_maps(project))


def patchify(
    project: Project,
    size: int | None = None,
    unit: str | None = None,
    overlap: float | None = None,
    skip_blank: bool | None = None,
    force: bool = False,
) -> int:
    """Cut the maps in ``maps`` into patches, and save the patch and parent tables.

    Patch images go in ``patches/images``. The tables go in ``patches`` as
    ``patch_df.csv`` and ``parent_df.csv``, and also as ``.geojson`` when the maps
    are georeferenced. Map metadata is read from ``maps/metadata.csv`` (which
    ``download`` writes) if it is there; otherwise GeoTIFFs are read for their
    coordinates. Patches already made with the same settings are kept.

    Parameters
    ----------
    project : Project
        The project.
    size : int or None, optional
        The patch size, by default ``size`` under [patches] in ``mapreader.toml``.
    unit : str or None, optional
        "pixel" or "meters", by default ``unit`` under [patches].
    overlap : float or None, optional
        The fraction by which patches overlap, by default ``overlap`` under [patches].
    skip_blank : bool or None, optional
        Whether to leave out empty patches, by default ``skip_blank`` under [patches].
    force : bool, optional
        Whether to delete patches made with other settings and start again, by default False.

    Returns
    -------
    int
        The number of patches.
    """
    settings = project.config.get("patches", {})
    args = {
        "size": int(size if size is not None else settings.get("size", 100)),
        "unit": unit if unit is not None else settings.get("unit", "pixel"),
        "overlap": float(
            overlap if overlap is not None else settings.get("overlap", 0)
        ),
        "skip_blank": bool(
            skip_blank if skip_blank is not None else settings.get("skip_blank", False)
        ),
    }
    if args["unit"] not in ("pixel", "meters"):
        raise ValueError(
            f"[ERROR] ``unit`` must be \"pixel\" or \"meters\", not {args['unit']!r}."
        )

    maps = _list_maps(project)
    if not maps:
        raise ValueError(
            f"[ERROR] No map images in {project.path('maps')}. Run `mapreader download`, or copy your images there."
        )
    suffixes = {p.suffix.lower().lstrip(".") for p in maps}
    if len(suffixes) > 1:
        raise ValueError(
            f"[ERROR] {project.path('maps')} holds more than one image type ({', '.join(sorted(suffixes))}). Keep one type of image there."
        )

    patches_dir = project.path("patches")
    images_dir = patches_dir / "images"
    has_patches = images_dir.is_dir() and any(images_dir.iterdir())
    if has_patches:
        last = project.log.last("patchify")
        if last is None or last[1].get("args") != args:
            if not force:
                raise ValueError(
                    f"[ERROR] {images_dir} already holds patches made with other (or unknown) settings. Use ``force=True`` (or --force) to delete them and start again."
                )
            shutil.rmtree(images_dir)

    from mapreader.load.loader import loader

    with project.log.record("patchify", args) as run:
        run.add_input("maps")
        metadata = project.path("maps") / "metadata.csv"
        if metadata.is_file():
            run.add_input(metadata)

        map_images = loader(str(project.path("maps")), file_ext=suffixes.pop())
        if metadata.is_file():
            map_images.add_metadata(str(metadata))
        elif all(p.suffix.lower() in (".tif", ".tiff") for p in maps):
            try:
                map_images.add_geo_info()
            except Exception as err:  # not every TIFF is georeferenced
                print(f"[WARNING] Could not read coordinates from the GeoTIFFs: {err}")

        map_images.patchify_all(
            method=args["unit"],
            patch_size=args["size"],
            path_save=str(images_dir),
            skip_blank_patches=args["skip_blank"],
            overlap=args["overlap"],
        )

        map_images.check_georeferencing()
        parent_df, patch_df = map_images.convert_images()
        parent_df.to_csv(patches_dir / "parent_df.csv")
        patch_df.to_csv(patches_dir / "patch_df.csv")
        run.add_output(images_dir)
        run.add_output(patches_dir / "parent_df.csv")
        run.add_output(patches_dir / "patch_df.csv")
        if map_images.georeferenced:
            for name, df in (("parent_df", parent_df), ("patch_df", patch_df)):
                out = patches_dir / f"{name}.geojson"
                df.to_file(out, driver="GeoJSON", engine="pyogrio")
                run.add_output(out)
        else:
            print("[INFO] The maps have no coordinates, so no GeoJSON was written.")
    return len(patch_df)


def _task_name(task: str) -> str:
    if not task or any(c in task for c in "/\\#"):
        raise ValueError(
            f"[ERROR] {task!r} can't be a task name: leave out ``/``, ``\\`` and ``#``."
        )
    return task.replace(" ", "_")


def annotation_files(project: Project, task: str) -> list[pathlib.Path]:
    """Return a task's label files in ``annotations``.

    These are the files MapReader's annotators write, ``<task>_#<annotator>#.csv``,
    and ``<task>.csv`` if there is one.

    Parameters
    ----------
    project : Project
        The project.
    task : str
        The task's name.

    Returns
    -------
    list of pathlib.Path
        The files, sorted by name.
    """
    task = _task_name(task)
    folder = project.path("annotations")
    files = set(folder.glob(f"{glob.escape(task)}_#*#.csv"))
    if (folder / f"{task}.csv").is_file():
        files.add(folder / f"{task}.csv")
    return sorted(files)


def load_labels(
    project: Project, task: str, include_accepted: bool = False
) -> pd.DataFrame:
    """Read a task's labels from all its annotators into one table.

    Patches labelled the same way by several annotators are kept once. Patches
    the annotators disagree on are left out, with a warning. Labels accepted in
    bulk from suggestions (``source`` "accepted", written by Groma) are left out
    unless ``include_accepted`` is True.

    Parameters
    ----------
    project : Project
        The project.
    task : str
        The task's name.
    include_accepted : bool, optional
        Whether to keep accepted suggestions, by default False.

    Returns
    -------
    pandas.DataFrame
        One row per patch, indexed by ``image_id``, with a ``label`` column
        (and ``source``, if the annotator wrote one).
    """
    import pandas as pd

    files = annotation_files(project, task)
    if not files:
        raise ValueError(
            f"[ERROR] No labels for task {task!r} in {project.path('annotations')}. Label some patches first."
        )
    frames = []
    for file in files:
        df = pd.read_csv(file, index_col=0)
        if "label" not in df.columns:
            raise ValueError(f"[ERROR] {file} has no ``label`` column.")
        keep = ["label"] + (["source"] if "source" in df.columns else [])
        frames.append(df[keep])
    labels = pd.concat(frames)
    labels.index.name = "image_id"
    labels = labels[labels["label"].notna()]
    labels["label"] = labels["label"].astype(str)

    if "source" in labels.columns and not include_accepted:
        accepted = labels["source"] == "accepted"
        if accepted.any():
            print(
                f"[INFO] Leaving out {accepted.sum()} accepted suggestions (pass ``include_accepted=True`` to use them)."
            )
            labels = labels[~accepted]

    n_labels = labels.groupby(level=0)["label"].nunique()
    disagreed = n_labels[n_labels > 1].index
    if len(disagreed):
        print(
            f"[WARNING] Leaving out {len(disagreed)} patch(es) the annotators labelled differently."
        )
        labels = labels[~labels.index.isin(disagreed)]
    return labels[~labels.index.duplicated()]


def _labels_map(project: Project, task: str, labels: pd.DataFrame) -> dict:
    # Use the label order from mapreader.toml where there is one, so label indices
    # stay the same between runs; labels not listed there come after.
    order = list(project.config.get("tasks", {}).get(task, {}).get("labels", []))
    for label in sorted(labels["label"].unique()):
        if label not in order:
            order.append(label)
    return dict(enumerate(order))


def _to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


def train(
    project: Project,
    task: str,
    model: str | object | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    split: tuple[float, float, float] | None = None,
    seed: int = 1364,
    device: str = "default",
    include_accepted: bool = False,
    force: bool = False,
) -> dict:
    """Train a classifier on a task's labels and save it in ``models/<task>``.

    The labels are split into train, validation and test sets. The model with the
    lowest validation loss is kept and then scored on the test set. The scores per
    epoch and on the test set go in ``models/<task>/metrics.json``.

    Parameters
    ----------
    project : Project
        The project.
    task : str
        The task's name, as used when labelling.
    model : str or torch.nn.Module or None, optional
        A model name MapReader knows (e.g. "resnet18") or a PyTorch model,
        by default ``model`` under [train.<task>] in ``mapreader.toml``, or "resnet18".
    epochs : int or None, optional
        Number of epochs, by default ``epochs`` under [train.<task>], or 10.
    batch_size : int or None, optional
        Batch size, by default ``batch_size`` under [train.<task>], or 16.
    split : tuple of float or None, optional
        Fractions for the train, validation and test sets, by default ``split``
        under [train.<task>], or (0.7, 0.15, 0.15).
    seed : int, optional
        Random seed for the split, by default 1364 (MapReader's default).
    device : str, optional
        "cpu", "cuda:0" etc., by default "default" (a GPU if there is one).
    include_accepted : bool, optional
        Whether to train on suggestions accepted in bulk, by default False.
    force : bool, optional
        Whether to replace a model already trained for this task, by default False.

    Returns
    -------
    dict
        The test-set scores, e.g. ``{"fscore_macro": 0.93, ...}``.
    """
    import json

    task = _task_name(task)
    settings = project.config.get("train", {}).get(task, {})
    model = model if model is not None else settings.get("model", "resnet18")
    epochs = int(epochs if epochs is not None else settings.get("epochs", 10))
    batch_size = int(
        batch_size if batch_size is not None else settings.get("batch_size", 16)
    )
    split = tuple(
        split if split is not None else settings.get("split", (0.7, 0.15, 0.15))
    )
    if len(split) != 3 or abs(sum(split) - 1) > 1e-6:
        raise ValueError(
            f"[ERROR] ``split`` must be three fractions adding up to 1, not {split}."
        )

    out_dir = project.path("models") / task
    if (out_dir / MODEL_FILE).exists() and not force:
        raise FileExistsError(
            f"[ERROR] A model for {task!r} is already in {out_dir}. Use ``force=True`` (or --force) to replace it."
        )

    labels = load_labels(project, task, include_accepted=include_accepted)
    labels_map = _labels_map(project, task, labels)
    images_dir = project.path("patches") / "images"
    if not images_dir.is_dir():
        raise ValueError("[ERROR] No patches yet. Run `mapreader patchify` first.")

    from mapreader.classify.classifier import ClassifierContainer
    from mapreader.classify.load_annotations import AnnotationsLoader

    args = {
        "task": task,
        "model": model if isinstance(model, str) else type(model).__name__,
        "epochs": epochs,
        "batch_size": batch_size,
        "split": list(split),
        "seed": seed,
        "include_accepted": include_accepted,
        "labels_map": {str(k): v for k, v in labels_map.items()},
        "n_labels": len(labels),
    }
    with project.log.record("train", args) as run, _working_dir(project.root):
        for file in annotation_files(project, task):
            run.add_input(file)

        loader = AnnotationsLoader()
        loader.load(labels, labels_map=labels_map, images_dir=str(images_dir))
        loader.create_datasets(
            frac_train=split[0],
            frac_val=split[1],
            frac_test=split[2],
            random_state=seed,
        )
        dataloaders = loader.create_dataloaders(batch_size=batch_size)

        classifier = ClassifierContainer(
            model, labels_map=loader.labels_map, dataloaders=dataloaders, device=device
        )
        classifier.add_loss_fn("cross-entropy")
        params = classifier.generate_layerwise_lrs(
            min_lr=1e-4, max_lr=1e-3, spacing="geomspace"
        )
        classifier.initialize_optimizer(params2optimize=params)
        classifier.initialize_scheduler()
        try:
            classifier.train(num_epochs=epochs, save_model_dir=None)
            scores = {}
            if "test" in dataloaders and len(dataloaders["test"].dataset):
                classifier.inference(set_name="test")
                classifier.calculate_add_metrics(
                    y_true=classifier.gt_label_indices,
                    y_pred=classifier.pred_label_indices,
                    y_score=classifier.pred_conf,
                    phase="test",
                )
                scores = {
                    k: _to_jsonable(v[-1])
                    for k, v in classifier.metrics["test"].items()
                    if isinstance(v, list) and v
                }

            out_dir.mkdir(parents=True, exist_ok=True)
            classifier.save(str(out_dir / MODEL_FILE), force=True)
            (out_dir / "metrics.json").write_text(
                json.dumps(
                    {
                        "best_epoch": int(classifier.best_epoch),
                        "best_val_loss": _to_jsonable(classifier.best_loss),
                        "test": scores,
                        "epochs": _to_jsonable(
                            {k: v for k, v in classifier.metrics.items() if k != "test"}
                        ),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            run.entry["args"]["test_scores"] = {
                k: scores[k]
                for k in ("fscore_macro", "precision_macro", "recall_macro")
                if k in scores
            }
            run.add_output(out_dir)
        finally:
            # MapReader keeps a checkpoint in ./tmp_checkpoints while training
            # and testing; it is not needed once the model is saved.
            # (``save`` writes model_<name> and model_state_dict_<name> beside it).
            tmp_file = pathlib.Path(classifier.tmp_save_filename)
            for prefix in ("", "model_", "model_state_dict_"):
                (tmp_file.parent / f"{prefix}{tmp_file.name}").unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                tmp_file.parent.rmdir()
    return scores


def predict(
    project: Project,
    task: str,
    batch_size: int = 16,
    device: str = "default",
) -> dict:
    """Run a task's trained model over every patch and save the predictions.

    Predictions go in ``predictions/<task>.csv`` (one row per patch, with
    ``predicted_label``, ``pred`` and ``conf`` columns) and, when the patches have
    coordinates, ``predictions/<task>.geojson``.

    Parameters
    ----------
    project : Project
        The project.
    task : str
        The task's name.
    batch_size : int, optional
        Batch size, by default 16.
    device : str, optional
        "cpu", "cuda:0" etc., by default "default" (a GPU if there is one).

    Returns
    -------
    dict
        The number of patches given each label.
    """
    import pandas as pd

    task = _task_name(task)
    model_file = project.path("models") / task / MODEL_FILE
    if not model_file.is_file():
        raise ValueError(
            f"[ERROR] No model for {task!r}. Run `mapreader train {task}` first."
        )
    patches_dir = project.path("patches")
    patch_csv = patches_dir / "patch_df.csv"
    if not patch_csv.is_file():
        raise ValueError("[ERROR] No patches yet. Run `mapreader patchify` first.")

    from mapreader.classify.classifier import ClassifierContainer
    from mapreader.classify.datasets import PatchDataset

    out_csv = project.path("predictions") / f"{task}.csv"
    args = {"task": task, "batch_size": batch_size}
    with project.log.record("predict", args) as run, _working_dir(project.root):
        run.add_input(model_file)
        run.add_input(patch_csv)

        patch_df = pd.read_csv(patch_csv, index_col=0)
        # Point at the patches where they are now, in case the project moved
        patch_df["image_path"] = [
            str(patches_dir / "images" / image_id) for image_id in patch_df.index
        ]
        dataset = PatchDataset(patch_df, transform="test")

        classifier = ClassifierContainer(
            None, None, None, load_path=str(model_file), device=device
        )
        classifier.load_dataset(dataset, set_name="infer", batch_size=batch_size)
        classifier.inference(set_name="infer")

        out_csv.parent.mkdir(exist_ok=True)
        classifier.save_predictions(set_name="infer", save_path=str(out_csv))
        run.add_output(out_csv)

        predictions = pd.read_csv(out_csv, index_col=0)
        geojson = patches_dir / "patch_df.geojson"
        if geojson.is_file():
            import geopandas as gpd

            shapes = gpd.read_file(geojson).set_index("image_id")
            cols = ["predicted_label", "pred", "conf"]
            out = shapes[["geometry"]].join(predictions[cols], how="inner")
            out_geojson = out_csv.with_suffix(".geojson")
            out.reset_index().to_file(out_geojson, driver="GeoJSON", engine="pyogrio")
            run.add_output(out_geojson)

        counts = predictions["predicted_label"].value_counts().to_dict()
        run.entry["args"]["counts"] = {str(k): int(v) for k, v in counts.items()}
    return {str(k): int(v) for k, v in counts.items()}


def _count_on_disk(project: Project, step: str) -> int:
    folder = project.path(STEPS[step]["folder"])
    if not folder.is_dir():
        return 0
    if step in ("download", "patchify"):
        return sum(1 for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if step == "annotate":
        rows = 0
        for file in folder.glob("*.csv"):
            with open(file, newline="", encoding="utf-8") as f:
                rows += max(sum(1 for _ in csv.reader(f)) - 1, 0)
        return rows
    if step == "train":
        return sum(1 for _ in folder.glob(f"*/{MODEL_FILE}"))
    if step == "predict":
        return sum(1 for _ in folder.glob("*.csv"))
    return 0


def status(project: Project) -> list[dict]:
    """Report which steps have run and which are out of date.

    A step that ran is "stale" if a file or folder it read has changed since, or
    if a step it builds on is itself stale. A step that noted no inputs is also
    stale if a step it builds on ran again after it.
    A step that never ran from the command line, but whose folder has files in
    it (for example, made in a notebook), is "on disk".

    Parameters
    ----------
    project : Project
        The project.

    Returns
    -------
    list of dict
        One dict per step, in pipeline order, with keys "step", "state"
        ("done", "stale", "on disk" or "not run"), "count", "unit", "reasons",
        "finished" and "args".
    """
    report = []
    by_step = {}
    for step, spec in STEPS.items():
        last = project.log.last(step)
        count = _count_on_disk(project, step) if spec["unit"] else None
        row = {
            "step": step,
            "state": "not run",
            "count": count,
            "unit": spec["unit"],
            "reasons": [],
            "finished": None,
            "args": {},
        }
        if last is not None:
            position, entry = last
            row.update(
                state="done",
                finished=entry.get("finished"),
                args=entry.get("args", {}),
            )
            for rel, recorded in entry.get("inputs", {}).items():
                if fingerprint(project.root / rel) != recorded:
                    row["reasons"].append(f"{rel} changed since this ran")
            for before in spec["after"]:
                prev = by_step.get(before)
                if prev is None:
                    continue
                # A step that noted its inputs is judged by them alone: running
                # an earlier step again without changing anything is harmless.
                reran = prev["position"] is not None and prev["position"] > position
                if reran and not entry.get("inputs"):
                    row["reasons"].append(f"{before} ran again after this")
                elif prev["state"] == "stale":
                    row["reasons"].append(f"{before} is stale")
            if row["reasons"]:
                row["state"] = "stale"
        elif count:
            row["state"] = "on disk"
        by_step[step] = {
            "state": row["state"],
            "position": last[0] if last is not None else None,
        }
        report.append(row)
    return report
