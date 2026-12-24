from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


def krippendorff_alpha(labels: pd.DataFrame) -> float:
    """
    Computes Krippendorff's alpha for nominal labels.

    Unlike Cohen's kappa this works for any number of annotators and allows for
    patches that not everyone labelled.

    Parameters
    ----------
    labels : pandas.DataFrame
        One row per patch and one column per annotator, with missing labels as
        NaN/None.

    Returns
    -------
    float
        Krippendorff's alpha: 1 for perfect agreement, 0 for agreement at chance
        level. NaN if fewer than two patches were labelled by two or more
        annotators, or if only one label was used.
    """
    values = [row.dropna().to_list() for _, row in labels.iterrows()]
    values = [v for v in values if len(v) >= 2]
    categories = sorted({x for v in values for x in v}, key=str)
    if len(values) < 2 or len(categories) < 2:
        return float("nan")

    index = {c: i for i, c in enumerate(categories)}
    coincidences = np.zeros((len(categories), len(categories)))
    for v in values:
        counts = np.zeros(len(categories))
        for x in v:
            counts[index[x]] += 1
        pairs = np.outer(counts, counts) - np.diag(counts)
        coincidences += pairs / (len(v) - 1)

    n_c = coincidences.sum(axis=1)
    n = n_c.sum()
    observed = coincidences.sum() - np.trace(coincidences)
    expected = (np.outer(n_c, n_c).sum() - (n_c**2).sum()) / (n - 1)
    if expected == 0:
        return float("nan")
    return float(1 - observed / expected)


def agreement_table(labels: pd.DataFrame) -> pd.DataFrame:
    """
    Reports agreement between each pair of annotators, and between all of them.

    Parameters
    ----------
    labels : pandas.DataFrame
        One row per patch and one column per annotator, with missing labels as
        NaN/None.

    Returns
    -------
    pandas.DataFrame
        One row per pair of annotators and one for all annotators, with the
        number of patches both (or at least two) labelled, the share of those on
        which they agreed, Cohen's kappa (pairs only) and Krippendorff's alpha.
    """
    rows = []
    for a, b in combinations(labels.columns, 2):
        both = labels[[a, b]].dropna()
        kappa = (
            cohen_kappa_score(both[a].astype(str), both[b].astype(str))
            if len(both) >= 2 and both.stack().nunique() > 1
            else float("nan")
        )
        rows.append(
            {
                "annotators": f"{a} & {b}",
                "patches": len(both),
                "agreement": (both[a] == both[b]).mean() if len(both) else float("nan"),
                "cohen_kappa": kappa,
                "krippendorff_alpha": krippendorff_alpha(both),
            }
        )

    shared = labels[labels.notna().sum(axis=1) >= 2]
    unanimous = shared.apply(lambda row: row.dropna().nunique() == 1, axis=1)
    rows.append(
        {
            "annotators": "all",
            "patches": len(shared),
            "agreement": unanimous.mean() if len(shared) else float("nan"),
            "cohen_kappa": float("nan"),
            "krippendorff_alpha": krippendorff_alpha(labels),
        }
    )
    return pd.DataFrame(rows).set_index("annotators")
