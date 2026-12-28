Using MapReader from the command line
=====================================

MapReader installs a ``mapreader`` command that runs the main steps of the pipeline from a terminal: downloading maps, cutting them into patches, training a classifier and predicting labels for every patch.
It is useful for long jobs (training and inference can run in ``tmux``, ``nohup`` or a batch job on a cluster, with no notebook kernel to keep alive) and for keeping a record of what was run on which files.

The command does not replace the Python API.
Each command calls the same classes described in the :doc:`/using-mapreader/step-by-step-guide/index` (``SheetDownloader``, ``MapImages``, ``AnnotationsLoader``, ``ClassifierContainer``), and a notebook can open the same project at any point.

.. note:: The command line covers downloading, patchifying, training and predicting. Labelling is still done in a notebook, with MapReader's ``Annotator`` (see :doc:`/using-mapreader/step-by-step-guide/3-annotate`), saving to the project's ``annotations/`` folder.

Projects
--------

The command works on a **project**: a folder with a ``mapreader.toml`` file in it.
Every command reads ``mapreader.toml``, does one step and writes its outputs to a fixed place in the folder:

.. code-block:: text

    railspace-edinburgh/
      mapreader.toml     settings
      maps/              map sheets and metadata.csv
      patches/           images/, patch_df.csv, parent_df.csv (and .geojson)
      annotations/       labels, one file per annotator
      models/            one folder per labelling task
      predictions/       one .csv (and .geojson) per labelling task
      runs/log.jsonl     what ran, with which settings, on which files

Commands look for ``mapreader.toml`` in the current folder and the folders above it, so they can be run from anywhere inside a project.
Use ``-C`` to point at a project from elsewhere, e.g. ``mapreader -C path/to/project status``.

Settings in ``mapreader.toml`` are used unless an option on the command line overrides them for one run.

Quick start
-----------

.. code-block:: bash

    # make a project for the OS one-inch maps (2nd edition) from NLS
    mapreader init edinburgh --layer 1inch_2nd_ed \
        --sheet-index MapReader/nls_metadata/metadata_OS_One_Inch_GB_WFS_light.json
    cd edinburgh

    mapreader download --point -3.19 55.95 --dry-run   # list the sheets found
    mapreader download --point -3.19 55.95
    mapreader patchify --size 200

    # label patches in a notebook, saving to annotations/, then:
    mapreader train railspace --epochs 10
    mapreader predict railspace

    mapreader status

Run ``mapreader --help``, or ``mapreader COMMAND --help``, to see every option.
``python -m mapreader`` works the same as ``mapreader``.

Commands
--------

``mapreader init``
~~~~~~~~~~~~~~~~~~

Makes a project folder, its subfolders and ``mapreader.toml``:

.. code-block:: bash

    mapreader init FOLDER --layer 1inch_2nd_ed --sheet-index path/to/metadata.json
    mapreader init FOLDER --url "https://example.org/tiles/{z}/{x}/{y}.png" --sheet-index path/to/metadata.json
    mapreader init FOLDER --source iiif
    mapreader init FOLDER --source local

``--source`` is ``nls-tiles`` (the default), ``iiif`` or ``local``.
For tile servers, ``--layer`` picks one of the NLS layers MapReader knows (``1inch_2nd_ed`` or ``6inch_2nd_ed``), and ``--url`` sets any other tile URL.
``--sheet-index`` is the metadata file listing the map sheets (see :doc:`/using-mapreader/input-guidance/accessing-maps-via-tileservers`), and ``--zoom`` the tile zoom level.

``mapreader download``
~~~~~~~~~~~~~~~~~~~~~~

Finds and downloads map sheets, using :class:`~.download.sheet_downloader.SheetDownloader`:

.. code-block:: bash

    mapreader download --point -3.19 55.95
    mapreader download --bbox -3.4 55.85 -3.0 56.0 --intersects
    mapreader download --polygon area.geojson
    mapreader download --line -3.4 55.9 -3.0 55.95
    mapreader download --wfs-id 131 --wfs-id 132
    mapreader download --search Edinburgh --column WFS_TITLE
    mapreader download --all

Queries can be combined: sheets matching any of them are downloaded.
``--dry-run`` lists the sheets without downloading them.
Sheets already in ``maps/`` are skipped unless ``--overwrite``.
MapReader asks for confirmation before downloads it estimates at over 100 MB: run the command again with ``--yes``.

For ``iiif`` projects, use ``--iiif MANIFEST_URL`` (once per manifest), which uses :class:`~.download.iiif_downloader.IIIFDownloader`.
For ``local`` projects, there is nothing to download: copy your images into ``maps/``.

``mapreader patchify``
~~~~~~~~~~~~~~~~~~~~~~

Loads the maps, adds their metadata and cuts them into patches, using :func:`~.load.loader.loader` and ``MapImages.patchify_all``:

.. code-block:: bash

    mapreader patchify
    mapreader patchify --size 200 --unit pixel --overlap 0.1 --skip-blank

Patch images go in ``patches/images/``, and the patch and parent tables in ``patches/patch_df.csv`` and ``patches/parent_df.csv`` (and ``.geojson`` when the maps have coordinates).
Coordinates come from ``maps/metadata.csv``, which ``download`` writes, or else from GeoTIFFs.

Running ``patchify`` again with the same settings keeps the patches already made.
Different settings need ``--force``, which deletes the old patches first.

``mapreader train TASK``
~~~~~~~~~~~~~~~~~~~~~~~~

Trains a classifier on the labels for one labelling task, using :class:`~.classify.load_annotations.AnnotationsLoader` and :class:`~.classify.classifier.ClassifierContainer`:

.. code-block:: bash

    mapreader train railspace
    mapreader train railspace --model resnet50 --epochs 20 --split 0.8 0.1 0.1

``train`` reads the labels in ``annotations/TASK.csv`` and in one file per annotator, ``annotations/TASK_#ANNOTATOR#.csv``.
Patches labelled the same way by several annotators count once.
Patches they disagree on are left out, with a warning.

The labels are split into train, validation and test sets (``--split``, 0.7, 0.15 and 0.15 by default).
The model with the lowest validation loss is saved as ``models/TASK/classifier.pkl`` and then scored on the test set.
The scores for every epoch, and on the test set, are saved in ``models/TASK/metrics.json``.
Training a task again needs ``--force``.

Settings for a task can go in ``mapreader.toml``:

.. code-block:: toml

    [tasks.railspace]
    labels = ["no", "railspace"]   # the order of the label indices

    [train.railspace]
    model = "resnet18"
    epochs = 10
    batch_size = 16
    split = [0.7, 0.15, 0.15]

``mapreader predict TASK``
~~~~~~~~~~~~~~~~~~~~~~~~~~

Runs the task's model over every patch in the project:

.. code-block:: bash

    mapreader predict railspace

Predictions are saved in ``predictions/TASK.csv``, with ``predicted_label``, ``pred`` and ``conf`` columns, and in ``predictions/TASK.geojson`` when the patches have coordinates.

``mapreader status``
~~~~~~~~~~~~~~~~~~~~

Shows which steps have run and which are out of date:

.. code-block:: bash

    mapreader status
    mapreader status --json

Every command adds a line to ``runs/log.jsonl`` with its settings, a fingerprint of the files it read, the files it wrote and the MapReader version.
A step is **stale** if a file or folder it read has changed since it ran, or if a step it builds on is stale.
For example, if you add labels after training, ``train`` and ``predict`` show as stale.
A step that has files in its folder but never ran from the command line (because it was done in a notebook, say) shows as **on disk**.

Using a project in a notebook
-----------------------------

A notebook or script can open a project to read its settings and find its folders:

.. code-block:: python

    import mapreader.cli

    project = mapreader.cli.open("railspace-edinburgh")

    project.config["patches"]["size"]
    project.path("patches")

The steps themselves are plain functions in ``mapreader.cli.steps``, which take the project and the same options as the commands:

.. code-block:: python

    from mapreader.cli import steps

    steps.patchify(project, size=200)
    steps.status(project)

Tips
----

- On a busy machine, set ``OMP_NUM_THREADS`` (e.g. ``export OMP_NUM_THREADS=2``) before ``train`` or ``predict``. By default, PyTorch starts one thread per CPU core, which can slow training down a lot when other jobs are running.
- Use ``--device`` with ``train`` and ``predict`` to choose where the model runs, e.g. ``--device cpu``.
