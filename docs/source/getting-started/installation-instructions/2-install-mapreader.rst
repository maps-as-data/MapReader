Step 2: Install MapReader
==========================

.. note:: The commands below use ``uv pip``. If you set up your environment with conda or venv instead of uv, just replace ``uv pip`` with ``pip``.

Make sure your virtual environment from Step 1 is activated before running these commands.

Method 1: Install from `PyPI <https://pypi.org/project/mapreader/>`_
--------------------------------------------------------------------

Installing MapReader from PyPI is the easiest way to install MapReader.

We recommend using this method if:

- You want to use the latest stable release of MapReader.
- You **only want to use MapReader's classification pipeline** (i.e. you do not need the text spotting functionality).
- You do not need access to the MapReader code.

To install ``mapreader`` without the text spotting dependencies (i.e. just the classification pipeline):

.. code-block:: bash

   uv pip install mapreader

.. note:: To install the dev dependencies too, use ``uv pip install "mapreader[dev]"``.

.. admonition:: Updating an existing installation
   :class: tip

   To update a PyPI installation of MapReader to the latest release, run:

   .. code-block:: bash

      uv pip install --upgrade mapreader

Method 2: Install from source
-----------------------------

Installing from source is the best way to install MapReader if you want to use the text spotting functionality.

We recommend using this method if:

- You want to keep up with the latest changes to MapReader.
- You **want to use the text spotting functionality** in addition to the classification pipeline.
- You want access to the MapReader code (e.g. for development purposes).

This method will clone the ``MapReader`` repository onto your machine. This folder will contain all the MapReader code and docs.

.. note:: You will need to have `git <https://git-scm.com/>`__ installed to use this method. You can install git by following the instructions on `their website <https://git-scm.com/book/en/v2/Getting-Started-Installing-Git>`__ (or, if you are using conda, by running ``conda install git``).

Clone the ``mapreader`` source code from the `MapReader GitHub repository <https://github.com/maps-as-data/MapReader>`_:

.. code-block:: bash

   git clone https://github.com/maps-as-data/MapReader.git

.. note:: The worked examples are in a separate repository, see :doc:`/in-depth-resources/worked-examples/index`.

Then, to install ``mapreader`` without the text spotting dependencies:

.. code-block:: bash

   cd MapReader
   uv pip install .

.. note:: To install the dev dependencies too, use ``uv pip install ".[dev]"``.

Finally, to install the text spotting dependencies, from the ``MapReader`` directory, you should run:

.. code-block:: bash

   uv pip install --no-build-isolation -r text-requirements.txt

.. note:: The ``--no-build-isolation`` flag is required because detectron2 and the text spotting frameworks import ``torch`` in their ``setup.py`` files. It lets them use the PyTorch you installed with MapReader. Without it, they are built in an isolated environment where ``torch`` is not installed, and the install fails with ``Getting requirements to build wheel did not run successfully`` or ``No module named 'torch'``. Building them takes a few minutes and needs a C++ compiler (on Windows, see :doc:`troubleshooting </getting-started/troubleshooting-problems>`).

.. admonition:: Updating an existing installation
   :class: tip

   If you have already cloned the MapReader repository, you do not need to clone it again to update MapReader.
   Instead, from the ``MapReader`` directory, pull the latest changes and reinstall:

   .. code-block:: bash

      cd MapReader
      git pull
      uv pip install .

   If you use the text spotting functionality, you should also re-run ``uv pip install --no-build-isolation -r text-requirements.txt`` in case its dependencies have changed.
