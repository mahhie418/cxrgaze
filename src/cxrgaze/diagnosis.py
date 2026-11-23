# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Diagnostics of whether the gaze reaches the maps that the evaluation scores."""

import math

import numpy
import numpy.typing
import torch

import cxrgaze.explanations

def pool(
    heatmaps: numpy.typing.NDArray[numpy.float64],
    *,
    cells: int = cxrgaze.explanations.CELLS
) -> numpy.typing.NDArray[numpy.float64]:

    """Averages gaze heatmaps over the cells of the feature grid and scales each to sum to 1, as the gaze alignment loss does.

    Args:
        heatmaps: Gaze heatmaps on the square grid, with shape (count, size, size);
                  all zeros for an image without gaze.
        cells: Cells along each side of the feature grid.

    Returns:
        The pooled heatmaps, with shape (count, cells, cells); all zeros for an image without gaze.
    """

    pooled = torch.nn.functional.adaptive_avg_pool2d(torch.from_numpy(heatmaps), cells).flatten(1)

    return torch.nn.functional.normalize(pooled, p = 1, dim = 1).reshape(len(heatmaps), cells, cells).numpy()

def correlate(
    first: numpy.typing.NDArray[numpy.floating],
    second: numpy.typing.NDArray[numpy.floating]
) -> numpy.typing.NDArray[numpy.float64]:

    """Computes the Pearson correlation of each pair of maps over their cells, with numpy.corrcoef.

    Args:
        first: Maps, with shape (count, cells, cells).
        second: Maps to compare them with, with the same shape.

    Returns:
        The correlation of each pair; NaN where either map is constant, such
        as a rectified map that is zero everywhere.
    """

    return numpy.array([numpy.corrcoef(first[index, :, :].ravel(), second[index, :, :].ravel())[0, 1] if first[index, :, :].std() > 0 and second[index, :, :].std() > 0 else math.nan for index in range(len(first))])

def reach(
    first: numpy.typing.NDArray[numpy.floating],
    second: numpy.typing.NDArray[numpy.floating]
) -> float:

    """Averages the correlation of each pair of maps (see correlate) over the pairs where it is defined.

    Args:
        first: Maps, with shape (count, cells, cells).
        second: Maps to compare them with, with the same shape.

    Returns:
        The mean correlation; NaN when no pair has one.
    """

    values = correlate(first, second)
    finite = values[numpy.isfinite(values)]

    return float(finite.mean()) if finite.size else math.nan
