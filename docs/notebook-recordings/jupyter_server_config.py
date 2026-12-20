"""JupyterLab server config for recordings (passed via --config).

Uses JupyterLab's own Galata test config (no token, temp settings/workspaces,
the Galata helper extension) but serves the prepared content directory instead
of a random temp dir, so the notebook can load the map fixture.
"""
import os

from jupyterlab.galata import configure_jupyter_server

configure_jupyter_server(c)  # noqa: F821

c.ServerApp.root_dir = os.path.join(os.environ["RECORDING_WORK_DIR"], "content")  # noqa: F821
c.ServerApp.port = 8888  # noqa: F821
c.ServerApp.port_retries = 0  # noqa: F821
