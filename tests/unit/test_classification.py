# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import numpy
import pytest

import cxrgaze.classification

LABELS = numpy.array([[False, False], [False, False], [True, True], [True, True]])

SCORES = numpy.array([[0.1, 0.2], [0.4, 0.3], [0.35, 0.6], [0.8, 0.9]], dtype = numpy.float32)

def test_classification_auroc_weights() -> None:

    weights = numpy.array([1, 2, 1, 3], dtype = numpy.int64)

    assert cxrgaze.classification.auroc(LABELS, SCORES, weights) == pytest.approx(cxrgaze.classification.auroc(numpy.repeat(LABELS, weights, axis = 0), numpy.repeat(SCORES, weights, axis = 0)))

def test_classification_operating_points() -> None:

    assert cxrgaze.classification.youden(LABELS, SCORES) == pytest.approx((0.8, 0.6))

def test_classification_rates_threshold() -> None:

    assert cxrgaze.classification.rates(LABELS, SCORES, (0.8, 0.6)) == ((0.5, 1.), (1., 1.))

def test_classification_rates_undefined() -> None:

    (sensitivity, specificity), = cxrgaze.classification.rates(numpy.zeros((2, 1), dtype = numpy.bool), numpy.array([[0.2], [0.6]], dtype = numpy.float32), (0.5,))

    assert numpy.isnan(sensitivity)
    assert specificity == 0.5

def test_classification_brier_scores() -> None:

    assert cxrgaze.classification.brier(numpy.array([[False], [True]]), numpy.array([[0.2], [0.6]], dtype = numpy.float32)) == pytest.approx((0.1,))

def test_classification_calibration_curve() -> None:

    scores = ((numpy.arange(20) + 0.5) / 20).astype(numpy.float32)

    (predicted, observed), = cxrgaze.classification.calibration((scores > 0.5)[:, numpy.newaxis], scores[:, numpy.newaxis])

    assert numpy.allclose(predicted, (numpy.arange(10) + 0.5) / 10)
    assert observed.tolist() == [0.] * 5 + [1.] * 5
