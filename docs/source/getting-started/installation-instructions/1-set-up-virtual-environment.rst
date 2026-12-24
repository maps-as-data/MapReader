Step 1: Set up a virtual Python environment
===========================================

The most recent version of MapReader supports Python versions 3.11-3.14.

Method 1: Using uv (recommended)
--------------------------------

`uv <https://docs.astral.sh/uv/>`__ is a fast, single-file tool for installing Python and Python packages.
We recommend it because:

- it downloads the right version of Python for you, so you don't need to install or check Python first;
- installing MapReader and its dependencies takes seconds rather than minutes;
- it works the same way on macOS, Linux and Windows.

- Install uv (you only need to do this once per computer):

  On macOS and Linux:

  .. code-block:: bash

     curl -LsSf https://astral.sh/uv/install.sh | sh

  On Windows (in PowerShell):

  .. code-block:: powershell

     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

  .. note:: If you prefer, you can also install uv with ``brew install uv`` (macOS) or ``pip install uv``. See the `uv installation guide <https://docs.astral.sh/uv/getting-started/installation/>`__ for other options. You may need to open a new terminal window after installing uv.

- Go to the folder you want to work in (e.g. ``cd ~/Documents/my-map-project``) and create a virtual environment:

  .. code-block:: bash

     uv venv --python 3.12

  This creates a folder called ``.venv`` containing Python 3.12 (downloaded automatically if needed) for you to install MapReader and its dependencies into.

- Activate your virtual environment:

  On macOS and Linux:

  .. code-block:: bash

     source .venv/bin/activate

  On Windows:

  .. code-block:: powershell

     .venv\Scripts\activate

  .. note:: You will need to run this ``activate`` command each time you open a new terminal to work with MapReader.

Method 2: Using conda
---------------------

If you already use Anaconda (`installation instructions here <https://docs.anaconda.com/anaconda/install/>`__) or miniconda (`installation instructions here <https://docs.conda.io/en/latest/miniconda.html>`__), you can use conda to create your virtual environment instead.

Open your terminal (on Windows, use the "Anaconda Prompt" from the Start menu) and use the following commands:

-  Create a new conda environment for ``mapreader`` (you can call this whatever you like, we use ``mapreader``):

   .. code-block:: bash

      conda create -n mapreader python=3.12

-  Activate your conda environment:

   .. code-block:: bash

      conda activate mapreader

.. note:: MapReader itself is installed from PyPI using ``pip`` (see Step 2), even inside a conda environment.

Method 3: Using venv
--------------------

You can also use Python's built-in ``venv`` module, if you already have Python installed:

-  First, check which version of Python your system is using:

   .. code-block:: bash

      python3 --version

   If this returns a version below 3.11, you will need to download an updated Python version from `here <https://www.python.org/downloads/>`__.

-  Create a new virtual Python environment for ``mapreader`` (you can call this whatever you like, we use ``.venv``, a common convention that keeps the folder hidden and out of the way):

   .. code-block:: bash

      python3 -m venv .venv

   .. note:: Avoid naming your virtual environment ``mapreader``.
      ``venv`` creates a folder with the environment's name, and if you start Python or Jupyter from the directory containing a folder called ``mapreader``, ``import mapreader`` may import that folder instead of the MapReader package.
      See :ref:`venv_shadowing` for more details.

-  Activate your virtual environment:

   .. code-block:: bash

      source .venv/bin/activate

   On Windows, use ``.venv\Scripts\activate`` instead.

-  Upgrade pip (older versions of pip can fail to install MapReader):

   .. code-block:: bash

      python -m pip install --upgrade pip
