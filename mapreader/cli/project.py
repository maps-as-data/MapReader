from __future__ import annotations

import json
import pathlib
import sys

from mapreader.cli.runlog import RunLog

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

CONFIG_NAME = "mapreader.toml"

# Folders every project has, in the order the pipeline fills them.
FOLDERS = ["maps", "patches", "annotations", "models", "predictions", "runs"]

SOURCES = ["nls-tiles", "iiif", "local"]

# Tile layers whose URLs are known, so ``init --layer`` can fill them in.
LAYERS = {
    "1inch_2nd_ed": "https://mapseries-tilesets.s3.amazonaws.com/1inch_2nd_ed/{z}/{x}/{y}.png",
    "6inch_2nd_ed": "https://mapseries-tilesets.s3.amazonaws.com/os/6inchsecond/{z}/{x}/{y}.png",
}

CONFIG_TEMPLATE = """\
# MapReader project settings.
# Options given on the command line override these for one run.

[project]
name = {name}

[source]
kind = {source}  # "nls-tiles", "iiif" or "local"
{source_extra}
[patches]
size = 100
unit = "pixel"  # "pixel" or "meters"
overlap = 0  # fraction of a patch, e.g. 0.1
skip_blank = false

# Labelling tasks are added by `mapreader annotate`, for example:
#
# [tasks.railspace]
# labels = ["no", "railspace"]
"""


def _toml_str(value: str) -> str:
    # A JSON string is a valid TOML basic string.
    return json.dumps(value, ensure_ascii=False)


class Project:
    """A MapReader project: a folder holding ``mapreader.toml``.

    Parameters
    ----------
    root : str or pathlib.Path
        The project folder.
    """

    def __init__(self, root: str | pathlib.Path):
        self.root = pathlib.Path(root).resolve()
        self.config_path = self.root / CONFIG_NAME
        if not self.config_path.is_file():
            raise FileNotFoundError(
                f"[ERROR] No ``{CONFIG_NAME}`` in {self.root}. Run `mapreader init` to make a project."
            )
        self.config = self._read_config()
        self.log = RunLog(self.root / "runs" / "log.jsonl", root=self.root)

    def __repr__(self) -> str:
        return f"Project({self.name!r}, root={str(self.root)!r})"

    def _read_config(self) -> dict:
        with open(self.config_path, "rb") as f:
            try:
                return tomllib.load(f)
            except tomllib.TOMLDecodeError as err:
                raise ValueError(
                    f"[ERROR] Could not read {self.config_path}: {err}"
                ) from err

    def reload(self) -> None:
        """Read ``mapreader.toml`` again, after it was changed on disk."""
        self.config = self._read_config()

    @property
    def name(self) -> str:
        return self.config.get("project", {}).get("name", self.root.name)

    def path(self, folder: str) -> pathlib.Path:
        """Return the path of one of the project's folders.

        Parameters
        ----------
        folder : str
            One of "maps", "patches", "annotations", "models", "predictions" or "runs".

        Returns
        -------
        pathlib.Path
            The folder's path.
        """
        if folder not in FOLDERS:
            raise ValueError(
                f"[ERROR] ``folder`` must be one of {FOLDERS}, not {folder!r}."
            )
        return self.root / folder

    @classmethod
    def find(cls, start: str | pathlib.Path = ".") -> Project:
        """Find the project containing ``start``, looking in its parent folders too.

        Parameters
        ----------
        start : str or pathlib.Path, optional
            Where to start looking, by default ".".

        Returns
        -------
        Project
            The nearest project at or above ``start``.
        """
        start = pathlib.Path(start).resolve()
        for folder in [start, *start.parents]:
            if (folder / CONFIG_NAME).is_file():
                return cls(folder)
        raise FileNotFoundError(
            f"[ERROR] No ``{CONFIG_NAME}`` in {start} or any folder above it. Run `mapreader init` to make a project."
        )

    @classmethod
    def create(
        cls,
        root: str | pathlib.Path,
        name: str | None = None,
        source: str = "nls-tiles",
        layer: str | None = None,
        url: str | None = None,
        sheet_index: str | None = None,
        zoom: int = 14,
        force: bool = False,
    ) -> Project:
        """Make a new project folder with ``mapreader.toml`` and its subfolders.

        Parameters
        ----------
        root : str or pathlib.Path
            The folder to make the project in. It is created if needed.
        name : str or None, optional
            The project's name, by default the folder's name.
        source : str, optional
            Where the maps come from: "nls-tiles", "iiif" or "local", by default "nls-tiles".
        layer : str or None, optional
            A tile layer from ``LAYERS``, which sets ``url``, by default None.
        url : str or None, optional
            The tile URL, with ``{z}``, ``{x}`` and ``{y}``, for "nls-tiles" projects, by default None.
        sheet_index : str or None, optional
            The sheet metadata file (e.g. ``metadata_OS_Six_Inch_GB_WFS_light.json``),
            for "nls-tiles" projects, by default None.
        zoom : int, optional
            The zoom level to download tiles at, for "nls-tiles" projects, by default 14.
        force : bool, optional
            Whether to overwrite an existing ``mapreader.toml``, by default False.

        Returns
        -------
        Project
            The new project.
        """
        if source not in SOURCES:
            raise ValueError(
                f"[ERROR] ``source`` must be one of {SOURCES}, not {source!r}."
            )
        root = pathlib.Path(root).resolve()
        config_path = root / CONFIG_NAME
        if config_path.exists() and not force:
            raise FileExistsError(
                f"[ERROR] {config_path} already exists. Use ``force=True`` (or --force) to overwrite it."
            )

        if layer is not None:
            if layer not in LAYERS:
                raise ValueError(
                    f"[ERROR] ``layer`` must be one of {list(LAYERS)}, not {layer!r}. Pass ``url`` for other layers."
                )
            if url is not None and url != LAYERS[layer]:
                raise ValueError("[ERROR] Pass ``layer`` or ``url``, not both.")
            url = LAYERS[layer]

        source_extra = ""
        if source == "nls-tiles":
            source_extra += f"url = {_toml_str(url or '')}\n"
            if sheet_index is not None:
                sheet_index = str(pathlib.Path(sheet_index).expanduser().resolve())
            source_extra += f"sheet_index = {_toml_str(sheet_index or '')}  # sheet metadata (.json)\n"
            source_extra += f"zoom = {int(zoom)}\n"
        elif source == "iiif":
            source_extra += "manifests = []  # IIIF manifest URLs\n"

        root.mkdir(parents=True, exist_ok=True)
        for folder in FOLDERS:
            (root / folder).mkdir(exist_ok=True)
        config_path.write_text(
            CONFIG_TEMPLATE.format(
                name=_toml_str(name or root.name),
                source=_toml_str(source),
                source_extra=source_extra,
            ),
            encoding="utf-8",
        )
        return cls(root)
