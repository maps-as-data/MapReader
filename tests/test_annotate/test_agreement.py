from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mapreader.annotate.agreement import agreement_table, krippendorff_alpha


def test_krippendorff_alpha_worked_example():
    # Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability", nominal
    # example: 4 observers, 12 units, some values missing; alpha = 0.743
    n = None
    labels = pd.DataFrame(
        {
            "A": [1, 2, 3, 3, 2, 1, 4, 1, 2, n, n, n],
            "B": [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, n, 3],
            "C": [n, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, n],
            "D": [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, n],
        },
        dtype=object,
    )
    assert krippendorff_alpha(labels) == pytest.approx(0.743, abs=0.001)


def test_krippendorff_alpha_edge_cases():
    perfect = pd.DataFrame({"a": ["x", "y", "x"], "b": ["x", "y", "x"]})
    assert krippendorff_alpha(perfect) == 1
    one_label = pd.DataFrame({"a": ["x", "x"], "b": ["x", "x"]})
    assert np.isnan(krippendorff_alpha(one_label))
    no_overlap = pd.DataFrame({"a": ["x", None], "b": [None, "y"]})
    assert np.isnan(krippendorff_alpha(no_overlap))


def test_agreement_table():
    labels = pd.DataFrame(
        {
            "anna": ["a", "a", "b", "b", None],
            "ben": ["a", "b", "b", "b", "a"],
            "cleo": ["a", "a", "b", None, "b"],
        }
    )
    table = agreement_table(labels)
    assert list(table.index) == ["anna & ben", "anna & cleo", "ben & cleo", "all"]
    assert table.loc["anna & ben", "patches"] == 4
    assert table.loc["anna & ben", "agreement"] == 0.75
    assert table.loc["anna & cleo", "agreement"] == 1
    assert table.loc["anna & cleo", "cohen_kappa"] == 1
    assert table.loc["all", "patches"] == 5
    assert table.loc["all", "agreement"] == 0.6
    assert np.isnan(table.loc["all", "cohen_kappa"])
