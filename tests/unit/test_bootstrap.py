# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import dataclasses
import statistics

import numpy
import pytest

import cxrgaze.bootstrap
import cxrgaze.classification
import cxrgaze.labels

SCORES = numpy.array([[0.2, 0.4, 0.9], [0.6, 0., 0.3]])

INDICES = numpy.array([0, 0, 5], dtype = numpy.intp)

WEIGHTS = numpy.array([[1, 1, 1], [3, 1, 0]], dtype = numpy.int64)

VERDICTS = [
    (0.02, 0.05, 'above the minimum detectable effect'),
    (0.005, 0.02, 'detected, size unresolved'),
    (0.002, 0.008, 'detected, below the minimum detectable effect'),
    (-0.03, -0.01, 'harm'),
    (-0.004, 0.006, 'no effect as large as the minimum detectable effect'),
    (-0.004, 0.02, 'inconclusive')
]

def test_bootstrap_draw_totals() -> None:

    draws = cxrgaze.bootstrap.draw(5, 3, 7, generator = numpy.random.default_rng(0))

    assert draws.patients.shape == (7, 5)
    assert draws.seeds.shape == (7, 3)
    assert (draws.patients.sum(axis = 1) == 5).all()
    assert (draws.seeds.sum(axis = 1) == 3).all()

def test_bootstrap_mean_weights() -> None:

    means = cxrgaze.bootstrap.mean(SCORES, INDICES, WEIGHTS)

    assert means.shape == (2, 2, len(cxrgaze.labels.DISEASES))
    assert means[0, :, 0].tolist() == pytest.approx([0.3, 0.3])
    assert means[1, :, 0].tolist() == pytest.approx([0.25, 0.45])
    assert means[0, :, 5].tolist() == pytest.approx([0.9, 0.3])

def test_bootstrap_mean_absence() -> None:

    means = cxrgaze.bootstrap.mean(SCORES, INDICES, WEIGHTS)

    assert numpy.isnan(means[1, :, 5]).all()
    assert numpy.isnan(means[:, :, 1]).all()

def test_bootstrap_mean_gaps() -> None:

    scores = numpy.array([[0.2, numpy.nan, 0.9]])

    means = cxrgaze.bootstrap.mean(scores, INDICES, WEIGHTS)

    assert means[:, 0, 0].tolist() == pytest.approx([0.2, 0.2])
    assert means[0, 0, 5] == pytest.approx(0.9)

def test_bootstrap_auroc_repetition() -> None:

    labels = numpy.array([[False, True], [True, False], [False, False], [True, True]])
    scores = numpy.array([[[0.1, 0.8], [0.7, 0.3], [0.4, 0.2], [0.3, 0.6]]], dtype = numpy.float32)
    counts = numpy.array([2, 0, 1, 3], dtype = numpy.int64)

    values = cxrgaze.bootstrap.auroc(labels, scores, counts[numpy.newaxis, :])

    assert values[0, 0, :].tolist() == pytest.approx(cxrgaze.classification.auroc(numpy.repeat(labels, counts, axis = 0), numpy.repeat(scores[0, :, :], counts, axis = 0)))

def test_bootstrap_seed_averages() -> None:

    estimate = numpy.array([[[0.2], [0.4]]])
    replicates = numpy.array([[[0.1], [0.5]], [[0.3], [0.7]]])

    averages = cxrgaze.bootstrap.average(estimate, replicates, numpy.array([[2, 0], [1, 1]], dtype = numpy.int64))

    assert averages.estimate.ravel().tolist() == pytest.approx([0.3])
    assert averages.both.ravel().tolist() == pytest.approx([0.1, 0.5])
    assert averages.patients.ravel().tolist() == pytest.approx([0.3, 0.5])
    assert averages.seeds.ravel().tolist() == pytest.approx([0.2, 0.3])

def test_bootstrap_static_averages() -> None:

    averages = cxrgaze.bootstrap.average(numpy.array([[[0.4]]]), numpy.array([[[0.1]], [[0.5]], [[0.6]]]), None)

    assert averages.both.ravel().tolist() == pytest.approx([0.1, 0.5, 0.6])
    assert averages.patients.ravel().tolist() == pytest.approx([0.1, 0.5, 0.6])
    assert averages.seeds.ravel().tolist() == pytest.approx([0.4, 0.4, 0.4])

def test_bootstrap_contrast_summary() -> None:

    first = cxrgaze.bootstrap.Replicates(
        estimate = numpy.array([[0.7, 0.5]]),
        both = numpy.array([[0.1, 0.1], [0.2, numpy.nan], [0.3, 0.3], [0.4, 0.4], [0.5, 0.5]]),
        patients = numpy.array([[0.1, 0.3], [0.3, 0.5]]),
        seeds = numpy.array([[0.2, 0.2], [0.2, 0.2]])
    )

    second = cxrgaze.bootstrap.Replicates(
        estimate = numpy.array([[0.2, 0.2]]),
        both = numpy.zeros((5, 2)),
        patients = numpy.zeros((2, 2)),
        seeds = numpy.full((2, 2), 0.1)
    )

    summary = cxrgaze.bootstrap.summarise(cxrgaze.bootstrap.difference(first, second), [0, 1])

    assert dataclasses.astuple(summary) == pytest.approx((0.4, 0.11, 0.49, numpy.std([0.1, 0.2, 0.3, 0.4, 0.5], ddof = 1), numpy.std([0.2, 0.4], ddof = 1), 0.))

def test_bootstrap_summary_absence() -> None:

    replicates = cxrgaze.bootstrap.Replicates(
        estimate = numpy.array([[0.2]]),
        both = numpy.array([[0.1], [numpy.nan], [0.3]]),
        patients = numpy.array([[0.1], [numpy.nan], [0.3]]),
        seeds = numpy.array([[0.2], [0.2], [0.2]])
    )

    summary = cxrgaze.bootstrap.summarise(replicates, [0])

    assert dataclasses.astuple(summary) == pytest.approx((0.2, 0.105, 0.295, numpy.std([0.1, 0.3], ddof = 1), numpy.std([0.1, 0.3], ddof = 1), 0.))

def test_bootstrap_summary_emptiness() -> None:

    replicates = cxrgaze.bootstrap.Replicates(estimate = numpy.full((1, 2), numpy.nan), both = numpy.full((3, 2), numpy.nan), patients = numpy.full((3, 2), numpy.nan), seeds = numpy.full((3, 2), numpy.nan))

    assert numpy.isnan(dataclasses.astuple(cxrgaze.bootstrap.summarise(replicates, [0, 1]))).all()

def test_bootstrap_detection_scales() -> None:

    replicates = cxrgaze.bootstrap.Replicates(
        estimate = numpy.zeros((1, 2)),
        both = numpy.zeros((4, 2)),
        patients = numpy.array([[0.1, 0.3], [0.3, 0.1], [0.2, 0.2], [numpy.nan, 0.4]]),
        seeds = numpy.full((4, 2), 0.05)
    )

    multiplier = statistics.NormalDist().inv_cdf(0.975) + statistics.NormalDist().inv_cdf(0.8)

    detection = cxrgaze.bootstrap.detect(replicates, [0, 1], [1., 0.5])

    assert dataclasses.astuple(detection) == pytest.approx((multiplier * 0.025, 0.025, 0.025, 0.))

@pytest.mark.parametrize(('lower', 'upper', 'verdict'), VERDICTS)
def test_bootstrap_verdict_positions(
    lower: float,
    upper: float,
    verdict: str
) -> None:

    summary = cxrgaze.bootstrap.Summary(estimate = (lower + upper) / 2, lower = lower, upper = upper, error = 0., patients = 0., seeds = 0.)

    assert cxrgaze.bootstrap.judge(summary, 0.01) == verdict
