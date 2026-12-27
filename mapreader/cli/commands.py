"""The ``mapreader`` command.

Each command parses its options and calls one function in ``steps.py``. Keep
imports of ``mapreader`` (and so torch) inside the commands that need them.
"""

from __future__ import annotations

import json
import pathlib

import click

from mapreader.cli import steps
from mapreader.cli.project import LAYERS, SOURCES, Project

STATE_COLOURS = {"done": "green", "stale": "red", "on disk": "yellow", "not run": None}


def _open_project(ctx: click.Context) -> Project:
    try:
        return Project.find(ctx.obj["project_dir"])
    except (FileNotFoundError, ValueError) as err:
        raise click.ClickException(str(err)) from err


@click.group()
@click.version_option(package_name="mapreader", prog_name="mapreader")
@click.option(
    "-C",
    "--project",
    "project_dir",
    type=click.Path(file_okay=False, path_type=pathlib.Path),
    default=".",
    show_default=True,
    help="Project folder (or any folder inside it).",
)
@click.pass_context
def main(ctx: click.Context, project_dir: pathlib.Path) -> None:
    """Run MapReader projects from the command line.

    A project is a folder with a mapreader.toml file. Every command reads it,
    does one step, and writes to the project's folders, so a notebook can open
    the same project with mapreader.cli.open().
    """
    ctx.ensure_object(dict)
    ctx.obj["project_dir"] = project_dir


@main.command()
@click.argument(
    "path",
    type=click.Path(file_okay=False, path_type=pathlib.Path),
    default=".",
)
@click.option("--name", help="Project name. Defaults to the folder's name.")
@click.option(
    "--source",
    type=click.Choice(SOURCES),
    default="nls-tiles",
    show_default=True,
    help="Where the maps come from.",
)
@click.option(
    "--layer",
    type=click.Choice(list(LAYERS)),
    help="A known NLS tile layer; sets --url.",
)
@click.option("--url", help="Tile URL with {z}, {x} and {y}, for other layers.")
@click.option(
    "--sheet-index",
    type=click.Path(dir_okay=False, exists=True),
    help="Sheet metadata file (.json), e.g. metadata_OS_Six_Inch_GB_WFS_light.json.",
)
@click.option(
    "--zoom", type=int, default=14, show_default=True, help="Tile zoom level."
)
@click.option("--force", is_flag=True, help="Overwrite an existing mapreader.toml.")
def init(
    path: pathlib.Path,
    name: str | None,
    source: str,
    layer: str | None,
    url: str | None,
    sheet_index: str | None,
    zoom: int,
    force: bool,
) -> None:
    """Make a new project in PATH (by default, here)."""
    try:
        project = steps.init(
            path,
            name=name,
            source=source,
            layer=layer,
            url=url,
            sheet_index=sheet_index,
            zoom=zoom,
            force=force,
        )
    except (FileExistsError, ValueError) as err:
        raise click.ClickException(str(err)) from err
    click.echo(f"[INFO] Made project {project.name!r} in {project.root}")
    click.echo(f"[INFO] Settings are in {project.config_path.name}; edit them there.")


@main.command()
@click.option(
    "--wfs-id",
    "wfs_ids",
    type=int,
    multiple=True,
    help="Sheet WFS ID number. Repeat for more sheets.",
)
@click.option(
    "--bbox",
    type=float,
    nargs=4,
    metavar="MIN_LON MIN_LAT MAX_LON MAX_LAT",
    help="Sheets within this box.",
)
@click.option(
    "--polygon",
    type=click.Path(dir_okay=False, exists=True),
    help="Sheets within the shapes in this GeoJSON file.",
)
@click.option(
    "--point",
    type=float,
    nargs=2,
    metavar="LON LAT",
    help="Sheets containing this point.",
)
@click.option(
    "--line",
    type=float,
    nargs=4,
    metavar="LON1 LAT1 LON2 LAT2",
    help="Sheets this line crosses.",
)
@click.option("--search", help="Sheets whose metadata contains this text (or regex).")
@click.option(
    "--column",
    "columns",
    multiple=True,
    help="Metadata column for --search to look in. Repeat for more.",
)
@click.option(
    "--intersects",
    is_flag=True,
    help="With --bbox or --polygon, include sheets that only overlap it.",
)
@click.option("--all", "all_sheets", is_flag=True, help="Every sheet in the index.")
@click.option(
    "--iiif",
    multiple=True,
    help="IIIF manifest URL, for iiif projects. Repeat for more.",
)
@click.option(
    "--georeferenced", is_flag=True, help="Save IIIF maps as georeferenced GeoTIFFs."
)
@click.option("--zoom", type=int, help="Tile zoom level, instead of mapreader.toml's.")
@click.option(
    "--overwrite", is_flag=True, help="Download sheets already in maps/ again."
)
@click.option(
    "--yes",
    "force",
    is_flag=True,
    help="Go ahead with downloads estimated over 100 MB.",
)
@click.option(
    "--dry-run", is_flag=True, help="List the sheets found; download nothing."
)
@click.pass_context
def download(ctx: click.Context, **options) -> None:
    """Download map sheets into maps/.

    Queries can be combined; sheets matching any of them are downloaded.
    Sheets already downloaded are skipped, so an interrupted download can be
    run again.
    """
    project = _open_project(ctx)
    for key in ("wfs_ids", "iiif", "columns"):
        options[key] = list(options[key]) or None
    for key in ("bbox", "point", "line"):
        options[key] = options[key] or None
    try:
        count = steps.download(project, **options)
    except (ValueError, ImportError) as err:
        raise click.ClickException(str(err)) from err
    except Warning as err:  # MapReader raises this to ask for confirmation
        raise click.ClickException(f"{err} Run again with --yes to go ahead.") from err
    if not options["dry_run"]:
        click.echo(f"[INFO] {count} map(s) in {project.path('maps')}")


@main.command()
@click.option("--size", type=int, help="Patch size, instead of mapreader.toml's.")
@click.option("--unit", type=click.Choice(["pixel", "meters"]), help="Unit of --size.")
@click.option(
    "--overlap", type=float, help="Fraction by which patches overlap, e.g. 0.1."
)
@click.option(
    "--skip-blank/--keep-blank",
    default=None,
    help="Leave out patches that are completely empty.",
)
@click.option(
    "--force", is_flag=True, help="Delete patches made with other settings first."
)
@click.pass_context
def patchify(
    ctx: click.Context,
    size: int | None,
    unit: str | None,
    overlap: float | None,
    skip_blank: bool | None,
    force: bool,
) -> None:
    """Cut the maps in maps/ into patches.

    Patches go in patches/images; the patch and parent tables in patches/.
    Patches already made with the same settings are kept.
    """
    project = _open_project(ctx)
    try:
        count = steps.patchify(
            project,
            size=size,
            unit=unit,
            overlap=overlap,
            skip_blank=skip_blank,
            force=force,
        )
    except ValueError as err:
        raise click.ClickException(str(err)) from err
    click.echo(f"[INFO] {count:,} patches in {project.path('patches')}")


@main.command()
@click.argument("task")
@click.option("--model", help='Model name, e.g. "resnet18" (the default).')
@click.option("--epochs", type=int, help="Number of epochs (default 10).")
@click.option("--batch-size", type=int, help="Batch size (default 16).")
@click.option(
    "--split",
    type=float,
    nargs=3,
    metavar="TRAIN VAL TEST",
    help="Fractions of the labels for each set (default 0.7 0.15 0.15).",
)
@click.option(
    "--seed", type=int, default=1364, show_default=True, help="Seed for the split."
)
@click.option(
    "--device",
    default="default",
    help='"cpu", "cuda:0" etc. Default: GPU if there is one.',
)
@click.option(
    "--include-accepted",
    is_flag=True,
    help="Also train on suggestions accepted in bulk.",
)
@click.option("--force", is_flag=True, help="Replace a model already trained for TASK.")
@click.pass_context
def train(ctx: click.Context, task: str, split, **options) -> None:
    """Train a classifier on the labels for TASK.

    Labels come from annotations/TASK_#<annotator>#.csv. The best model (by
    validation loss) is saved in models/TASK/ with its scores in metrics.json.
    Settings can also go under [train.TASK] in mapreader.toml.
    """
    project = _open_project(ctx)
    try:
        scores = steps.train(project, task, split=split or None, **options)
    except (ValueError, FileExistsError) as err:
        raise click.ClickException(str(err)) from err
    click.echo(f"[INFO] Model saved in {project.path('models') / task}")
    if scores:
        shown = ", ".join(
            f"{k} {scores[k]:.3f}"
            for k in ("fscore_macro", "precision_macro", "recall_macro")
            if k in scores
        )
        click.echo(f"[INFO] Test set: {shown}")


@main.command()
@click.argument("task")
@click.option("--batch-size", type=int, default=16, show_default=True)
@click.option(
    "--device",
    default="default",
    help='"cpu", "cuda:0" etc. Default: GPU if there is one.',
)
@click.pass_context
def predict(ctx: click.Context, task: str, batch_size: int, device: str) -> None:
    """Label every patch with TASK's trained model.

    Writes predictions/TASK.csv, and predictions/TASK.geojson when the patches
    have coordinates.
    """
    project = _open_project(ctx)
    try:
        counts = steps.predict(project, task, batch_size=batch_size, device=device)
    except ValueError as err:
        raise click.ClickException(str(err)) from err
    total = sum(counts.values())
    for label, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        click.echo(f"  {label}: {n:,} ({n / total:.1%})")
    click.echo(f"[INFO] Predictions in {project.path('predictions') / (task + '.csv')}")


@main.command()
@click.option("--json", "as_json", is_flag=True, help="Print the report as JSON.")
@click.pass_context
def status(ctx: click.Context, as_json: bool) -> None:
    """Show which steps have run and which are out of date."""
    project = _open_project(ctx)
    report = steps.status(project)

    if as_json:
        click.echo(
            json.dumps(
                {"project": project.name, "root": str(project.root), "steps": report},
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    click.echo(f"{project.name}  ({project.root})")
    width = max(len(row["step"]) for row in report)
    for row in report:
        state = row["state"]
        detail = ""
        if row["count"]:
            detail = f"{row['count']:,} {row['unit']}"
        if row["reasons"]:
            detail = "; ".join(filter(None, [detail, *row["reasons"]]))
        click.echo(
            "  "
            + row["step"].ljust(width + 2)
            + click.style(state, fg=STATE_COLOURS[state])
            + (" " * (11 - len(state)) + detail if detail else "")
        )


if __name__ == "__main__":
    main()
