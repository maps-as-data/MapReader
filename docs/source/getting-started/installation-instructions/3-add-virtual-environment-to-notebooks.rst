Step 3: Add virtual Python environment to notebooks
===================================================

- To allow the newly created Python virtual environment to show up in Jupyter notebooks, run the following command (with your environment activated):

.. code-block:: bash

    python -m ipykernel install --user --name mapreader --display-name "Python (mapreader)"

.. note:: If you are using conda or venv and have used a different name for your Python virtual environment, you can replace ``mapreader`` with whatever name you have used.

- You can then start Jupyter from the same terminal with:

.. code-block:: bash

    jupyter lab

and choose the "Python (mapreader)" kernel when opening a notebook.

.. note:: If you use VS Code, it will usually find a ``.venv`` folder created with uv automatically, so you can simply pick it from the kernel list.
