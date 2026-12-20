Troubleshooting
===============

.. _venv_shadowing:

``import mapreader`` imports the wrong thing
--------------------------------------------

If ``import mapreader`` gives confusing errors such as ``AttributeError: module 'mapreader' has no attribute ...`` (rather than ``ModuleNotFoundError``), Python may be importing a folder called ``mapreader`` from your current working directory instead of the MapReader package.

This commonly happens if you created a ``venv`` virtual environment called ``mapreader`` (e.g. ``python3 -m venv mapreader``) and then started Python or Jupyter from the directory containing it.
Python treats that folder as a namespace package, which "shadows" the real MapReader package.
It can affect editable installs (``pip install -e .``) and installs that failed part-way through.

To check what is being imported, run:

.. code-block:: python

    import mapreader
    print(mapreader.__file__, mapreader.__path__)

If this points to your virtual environment folder (or ``__file__`` is ``None``), either:

-  start Python/Jupyter from a different directory, or
-  recreate your virtual environment with a different name (e.g. ``python3 -m venv mapreader-env``) and reinstall MapReader into it.


numpy/scikit-image issues with M1 mac
-------------------------------------

If you are using an M1 mac and are having issues installing MapReader due to an error when installing numpy or scikit-image:

-  Try separately installing the problem packages (edit as needed) and then installing MapReader:

   .. code-block:: bash

      pip install numpy==1.21.5
      pip install scikit-image==0.18.3
      pip install mapreader

-  Alternatively, you can try using a different version of openBLAS when installing:

   .. code-block:: bash

      brew install openblas
      OPENBLAS="$(brew --prefix openblas)" pip install mapreader


detectron2 issues on Windows
----------------------------

If you are having issues installing detectron2 and running a windows machine, please try the following:

- Install `Visual Studio Build Tools <https://visualstudio.microsoft.com/downloads/?q=build+tools>`__.
- Follow instructions `here <https://stackoverflow.com/questions/64261546/how-to-solve-error-microsoft-visual-c-14-0-or-greater-is-required-when-inst>`__ to install the required packages. (The format might be different in newer versions of Visual Studio Build Tools, so you might need to look up the specific package names.
- Once this is done, try rerunning the installation of detectron2 (`pip install "mapreader[text]"`)
