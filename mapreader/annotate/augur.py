from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from PIL import Image
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def colour_features(
    image_paths: list[str | pathlib.Path | Image.Image],
    size: int = 32,
) -> np.ndarray:
    """
    Computes cheap colour and texture features for a list of patch images.

    Each patch is described by a hue/saturation/value histogram, its mean and
    standard deviation per RGB channel, a small greyscale thumbnail and its
    edge density. No deep learning libraries are needed.

    Parameters
    ----------
    image_paths : list of str, pathlib.Path or PIL.Image.Image
        Paths to the patch images, or the images themselves (e.g. read from a
        IIIF server).
    size : int, optional
        Size (in pixels) to which each patch is resized before computing
        features, by default 32.

    Returns
    -------
    numpy.ndarray
        Array of shape (number of patches, number of features).
    """
    features = []
    for image_path in image_paths:
        img = (
            image_path
            if isinstance(image_path, Image.Image)
            else Image.open(image_path)
        )
        img = img.convert("RGB").resize((size, size))
        rgb = np.asarray(img, dtype=np.float32) / 255.0
        hsv = np.asarray(img.convert("HSV"), dtype=np.float32) / 255.0
        grey = rgb.mean(axis=2)

        hist = [
            np.histogram(hsv[:, :, channel], bins=8, range=(0, 1))[0] / (size * size)
            for channel in range(3)
        ]
        stats = np.concatenate([rgb.mean(axis=(0, 1)), rgb.std(axis=(0, 1))])
        thumb = (
            np.asarray(
                Image.fromarray((grey * 255).astype(np.uint8)).resize((8, 8)),
                dtype=np.float32,
            ).ravel()
            / 255.0
        )
        grad_y, grad_x = np.gradient(grey)
        magnitude = np.hypot(grad_x, grad_y)
        edges = np.array([magnitude.mean(), (magnitude > 0.1).mean()])

        features.append(np.concatenate(hist + [stats, thumb, edges]))

    return np.vstack(features).astype(np.float32)


def resnet18_features(
    image_paths: list[str | pathlib.Path | Image.Image],
    batch_size: int = 64,
) -> np.ndarray:
    """
    Computes features for a list of patch images using a frozen, ImageNet
    pretrained ResNet-18 from torchvision.

    Parameters
    ----------
    image_paths : list of str, pathlib.Path or PIL.Image.Image
        Paths to the patch images, or the images themselves.
    batch_size : int, optional
        Number of patches per forward pass, by default 64.

    Returns
    -------
    numpy.ndarray
        Array of shape (number of patches, 512).
    """
    import torch
    from torchvision import models, transforms

    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    features = []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            batch = torch.stack(
                [
                    transform(
                        (
                            path if isinstance(path, Image.Image) else Image.open(path)
                        ).convert("RGB")
                    )
                    for path in image_paths[start : start + batch_size]
                ]
            )
            features.append(model(batch).numpy())

    return np.vstack(features).astype(np.float32)


def grid_neighbours(patch_df: pd.DataFrame) -> sparse.csr_matrix:
    """
    Builds a row-normalised adjacency matrix linking each patch to its (up to
    eight) neighbours on the same parent image.

    Parameters
    ----------
    patch_df : pandas.DataFrame
        Patch DataFrame with ``parent_id`` and ``pixel_bounds`` columns.

    Returns
    -------
    scipy.sparse.csr_matrix
        Matrix of shape (number of patches, number of patches).
    """
    bounds = np.array(patch_df["pixel_bounds"].to_list(), dtype=float)
    widths = np.maximum(bounds[:, 2] - bounds[:, 0], 1)
    heights = np.maximum(bounds[:, 3] - bounds[:, 1], 1)
    cols = np.round(bounds[:, 0] / widths).astype(int)
    rows = np.round(bounds[:, 1] / heights).astype(int)
    parents = patch_df["parent_id"].to_list()

    position = {
        (parent, row, col): i
        for i, (parent, row, col) in enumerate(zip(parents, rows, cols))
    }

    row_idx, col_idx = [], []
    for i, (parent, row, col) in enumerate(zip(parents, rows, cols)):
        for d_row in (-1, 0, 1):
            for d_col in (-1, 0, 1):
                if d_row == 0 and d_col == 0:
                    continue
                j = position.get((parent, row + d_row, col + d_col))
                if j is not None:
                    row_idx.append(i)
                    col_idx.append(j)

    n = len(patch_df)
    adjacency = sparse.csr_matrix(
        (np.ones(len(row_idx)), (row_idx, col_idx)), shape=(n, n)
    )
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    degree[degree == 0] = 1
    return sparse.diags(1 / degree) @ adjacency


class Augur:
    """
    Suggests labels for unlabelled patches by learning from the labels made so
    far.

    A logistic regression is fitted on per-patch features and its predicted
    probabilities are blended with those of each patch's neighbours (labelled
    neighbours count as certain).

    Parameters
    ----------
    features : numpy.ndarray
        Array of shape (number of patches, number of features).
    labels : list
        The list of labels.
    neighbours : scipy.sparse.csr_matrix or None, optional
        Row-normalised adjacency matrix (see ``grid_neighbours``). If None, no
        spatial smoothing is done. By default None.
    smoothing : float, optional
        How much weight the neighbours get, between 0 and 1, by default 0.3.
    min_per_class : int, optional
        Minimum number of labelled patches a label needs before it can be
        suggested, by default 2.
    """

    def __init__(
        self,
        features: np.ndarray,
        labels: list,
        neighbours: sparse.csr_matrix | None = None,
        smoothing: float = 0.3,
        min_per_class: int = 2,
    ):
        if not 0 <= smoothing <= 1:
            raise ValueError("[ERROR] ``smoothing`` must be between 0 and 1.")

        self.features = features
        self.labels = labels
        self.neighbours = neighbours
        self.smoothing = smoothing
        self.min_per_class = min_per_class
        self.version = 0
        self.probs = None

    def fit(self, y: np.ndarray, train_mask: np.ndarray | None = None) -> bool:
        """
        Fits the model and updates ``probs``.

        Parameters
        ----------
        y : numpy.ndarray
            Label index for each patch, -1 for unlabelled patches.
        train_mask : numpy.ndarray or None, optional
            Boolean mask of labelled patches to train on. If None, all labelled
            patches are used. By default None.

        Returns
        -------
        bool
            Whether a model could be fitted (at least two labels need
            ``min_per_class`` examples each).
        """
        y = np.asarray(y)
        if train_mask is None:
            train_mask = y >= 0
        train_mask = train_mask & (y >= 0)

        counts = np.bincount(y[train_mask], minlength=len(self.labels))
        classes = np.flatnonzero(counts >= self.min_per_class)
        if len(classes) < 2:
            self.probs = None
            return False

        train_mask = train_mask & np.isin(y, classes)
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        )
        model.fit(self.features[train_mask], y[train_mask])

        probs = np.zeros((len(y), len(self.labels)))
        probs[:, model.classes_] = model.predict_proba(self.features)

        if self.neighbours is not None and self.smoothing > 0:
            known = probs.copy()
            labelled = np.flatnonzero(y >= 0)
            known[labelled] = 0
            known[labelled, y[labelled]] = 1
            has_neighbours = np.asarray(self.neighbours.sum(axis=1)).ravel() > 0
            blended = (1 - self.smoothing) * probs + self.smoothing * (
                self.neighbours @ known
            )
            probs[has_neighbours] = blended[has_neighbours]

        self.probs = probs
        self.version += 1
        return True

    def suggest(self) -> tuple[np.ndarray, np.ndarray] | None:
        """
        Returns the suggested label index and confidence for each patch.

        Returns
        -------
        tuple of numpy.ndarray or None
            Suggested label indices and confidences, or None if no model has
            been fitted.
        """
        if self.probs is None:
            return None
        return self.probs.argmax(axis=1), self.probs.max(axis=1)

    def query(self, candidates: np.ndarray) -> int | None:
        """
        Returns the candidate patch the model is least sure about (smallest
        margin between its two most likely labels).

        Parameters
        ----------
        candidates : numpy.ndarray
            Indices of patches to choose from (e.g. unlabelled patches).

        Returns
        -------
        int or None
            Index of the chosen patch, or None if there are no candidates or no
            model has been fitted.
        """
        candidates = np.asarray(candidates)
        if self.probs is None or len(candidates) == 0:
            return None
        top_two = np.sort(self.probs[candidates], axis=1)[:, -2:]
        margin = top_two[:, 1] - top_two[:, 0]
        return int(candidates[np.argmin(margin)])


def calibration_table(
    annotations: pd.DataFrame,
    bins: list[float] | None = None,
    label_col: str = "label",
) -> pd.DataFrame:
    """
    Reports how often human labels agreed with the suggestion shown (or hidden,
    in blind mode) when they were made, per confidence bin.

    Accepted suggestions are left out, since they agree by definition.

    Parameters
    ----------
    annotations : pandas.DataFrame
        Annotations with ``source``, ``suggested_label`` and ``confidence``
        columns.
    bins : list of float or None, optional
        Bin edges for confidence, by default [0, 0.5, 0.7, 0.8, 0.9, 0.95, 1].
    label_col : str, optional
        Name of the label column, by default "label".

    Returns
    -------
    pandas.DataFrame
        One row per confidence bin with the number of labels and the share
        that agreed with the suggestion.
    """
    if bins is None:
        bins = [0, 0.5, 0.7, 0.8, 0.9, 0.95, 1]

    human = annotations[
        (annotations["source"] != "accepted") & annotations["suggested_label"].notna()
    ]
    agreed = human[label_col] == human["suggested_label"]
    binned = pd.cut(human["confidence"].astype(float), bins=bins, include_lowest=True)

    return (
        pd.DataFrame({"confidence": binned, "agreed": agreed})
        .groupby("confidence", observed=False)["agreed"]
        .agg(n="size", agreement="mean")
    )
