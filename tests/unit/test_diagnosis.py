# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import numpy
import pytest

import cxrgaze.diagnosis

def test_diagnosis_heatmap_pooling() -> None:

    heatmaps = numpy.zeros((2, 14, 14))
    heatmaps[0, :7, :7] = 1.

    pooled = cxrgaze.diagnosis.pool(heatmaps, cells = 2)

    assert pooled.shape == (2, 2, 2)
    assert pooled[0, :, :].tolist() == [[1., 0.], [0., 0.]]
    assert not pooled[1, :, :].any()

def test_diagnosis_map_correlation() -> None:

    first = numpy.array([[[0., 1.], [2., 3.]], [[1., 1.], [1., 1.]]])
    second = numpy.array([[[0., 2.], [4., 6.]], [[0., 1.], [2., 3.]]])
    values = cxrgaze.diagnosis.correlate(first, second)

    assert values[0] == pytest.approx(1.)
    assert numpy.isnan(values[1])

def test_diagnosis_reach_mean() -> None:

    first = numpy.array([[[0., 1.], [2., 3.]], [[3., 2.], [1., 0.]], [[1., 1.], [1., 1.]]])
    second = numpy.repeat(numpy.array([[[0., 1.], [2., 3.]]]), 3, axis = 0)

    assert cxrgaze.diagnosis.reach(first, second) == pytest.approx(0.)
    assert numpy.isnan(cxrgaze.diagnosis.reach(first[2:], second[2:]))
