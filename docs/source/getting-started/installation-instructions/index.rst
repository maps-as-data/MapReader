Installation Instructions
=========================

.. note:: Run these commands from your terminal.

Quick start
-----------

If you just want to get going, these commands will install MapReader in a fresh environment using `uv <https://docs.astral.sh/uv/>`__.
You do not need to have Python installed already: uv will download the right version for you.

**1. Install uv** (once per computer):

.. code-block:: bash

   # macOS and Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh

.. code-block:: powershell

   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

**2. Create an environment and install MapReader** (from the folder you want to work in):

.. code-block:: bash

   uv venv --python 3.12
   source .venv/bin/activate        # on Windows: .venv\Scripts\activate
   uv pip install mapreader

That's it. Next time you open a terminal, ``cd`` to the same folder and run the ``activate`` command again.

If you want the text spotting functionality, the worked examples, or would rather use conda or venv, follow the step-by-step instructions below.

Step-by-step instructions
-------------------------

There are three steps to setting up MapReader.
You should choose one method within each step and follow the instructions for that method.

.. note:: You do not need to use the same method between steps. i.e. It is completely fine to follow Method 1 for Step 1 and Method 2 for Step 2.

.. toctree::
   :maxdepth: 2

   1-set-up-virtual-environment
   2-install-mapreader
   3-add-virtual-environment-to-notebooks
