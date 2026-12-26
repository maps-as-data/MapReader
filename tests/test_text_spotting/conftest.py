"""Skip the text spotting integration tests when their model repo is not set up.

Each test module needs a clone of one model fork (and its package installed).
In GitHub Actions the forks are cloned into the working directory; locally the
path comes from an environment variable. Without either, the modules would fail
at import time, so skip them with a message saying what to set.
"""

from __future__ import annotations

import os

import pytest

MODEL_PATH_ENV_VARS = {
    "test_deepsolo_runner.py": "DEEPSOLO_PATH",
    "test_dptext_runner.py": "DPTEXT_DETR_PATH",
    "test_maptext_runner.py": "MAPTEXTPIPELINE_PATH",
    "test_wordspotter_runner.py": "WORDSPOTTER_PATH",
}


class _SkippedModule(pytest.Module):
    skip_reason = ""

    def collect(self):
        pytest.skip(self.skip_reason)


def pytest_pycollect_makemodule(module_path, parent):
    env_var = MODEL_PATH_ENV_VARS.get(module_path.name)
    if env_var is None or os.getenv("GITHUB_ACTIONS") == "true" or os.getenv(env_var):
        return None  # collect as usual
    module = _SkippedModule.from_parent(parent, path=module_path)
    module.skip_reason = (
        f"{env_var} is not set: set it to the path of your model repo clone "
        "to run these text spotting tests"
    )
    return module
