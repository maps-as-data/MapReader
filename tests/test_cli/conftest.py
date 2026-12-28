from __future__ import annotations

import os
import pathlib

import pytest

# torch starts one thread per core by default, which slows training to a crawl
# on a busy machine. Set before any test module imports torch.
os.environ.setdefault("OMP_NUM_THREADS", "2")


@pytest.fixture
def sample_dir():
    return pathlib.Path(__file__).resolve().parent.parent / "sample_files"
