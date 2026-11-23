# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import numpy
import pytest

import cxrgaze.ellipses
import cxrgaze.labels
import cxrgaze.localisation
import cxrgaze.priors
import cxrgaze.reflacx

BOUNDS = [(1, 1, 7, 9), (4, 2, 12, 8), (8, 6, 15, 15), (2, 9, 8, 15), (5, 5, 11, 11)]

RANKINGS = [
    ([[2., 1.], [1., 0.]], [[1., 1.], [1., 1.]], 0.875),
    ([[1., 1.], [0., 0.]], [[1., 1.], [1., 1.]], 0.75),
    ([[2., 1.], [1., 0.]], [[0., 1.], [0., 3.]], 1.),
    ([[1., 2.], [1., 0.]], [[2., 1.], [1., 0.]], 0.375)
]

LOCATIONS = ['centre', 'prior', 'random']

OVERLAPS = [
    (0.2, 1 / 4),
    (0.6, 1 / 3),
    (0.9, 1 / 2)
]

PEAKS = [
    ([[9., 2., 0., 9.], [9., 0., 0., 9.]], 1.),
    ([[9., 0., 2., 9.], [9., 0., 0., 9.]], 0.),
    ([[9., 2., 2., 9.], [9., 0., 0., 9.]], 0.5),
    ([[0., 0., 0., 0.], [0., 0., 0., 0.]], 0.25)
]

SPILLS = [
    ([[3., 0., 0., 0.], [0., 3., 2., 0.]], {'mass': 0.375, 'peak': 0.5}),
    ([[0., 0., 0., 0.], [0., 1., 1., 1.]], {'mass': 0., 'peak': 0.}),
    ([[0., 0., 0., 0.], [0., 0., 0., 0.]], {'mass': 0.625, 'peak': 0.625})
]

def reading(
    identifier: str
) -> cxrgaze.reflacx.Reading:

    certainties: dict[str, int | None] = {label: 5 if label == 'Atelectasis' else 0 for label in cxrgaze.labels.LABELS}

    return cxrgaze.reflacx.Reading(reading = identifier, phase = 3, patient = '1', study = 's1', image = identifier, width = 16, height = 16, partition = 'train', gaze = True, certainties = certainties)

def lesions() -> tuple[list[cxrgaze.reflacx.Reading], dict[str, list[cxrgaze.ellipses.Ellipse]]]:

    readings = [reading(f'xxx{index}') for index in range(len(BOUNDS))]
    ellipses = {item.reading: [cxrgaze.ellipses.Ellipse(xmin = xmin, ymin = ymin, xmax = xmax, ymax = ymax, certainty = 5, labels = frozenset({'Atelectasis'}))] for item, (xmin, ymin, xmax, ymax) in zip(readings, BOUNDS, strict = True)}

    return readings, ellipses

@pytest.mark.parametrize(('explanation', 'weights', 'expected'), RANKINGS)
def test_localisation_weighted_ranks(
    explanation: list[list[float]],
    weights: list[list[float]],
    expected: float
) -> None:

    mask = numpy.array([[True, False], [False, False]])

    assert cxrgaze.localisation.auc(numpy.array(explanation), mask, numpy.array(weights)) == pytest.approx(expected)

def test_localisation_uniform_map() -> None:

    readings, ellipses = lesions()
    prior = cxrgaze.priors.lesion(readings, ellipses, size = 16)['Atelectasis']

    for item in readings: assert cxrgaze.localisation.auc(numpy.ones((16, 16)), cxrgaze.ellipses.draw(ellipses[item.reading], 'Atelectasis', item, size = 16), prior) == 0.5

@pytest.mark.parametrize('name', LOCATIONS)
def test_localisation_location_maps(
    name: str
) -> None:

    readings, ellipses = lesions()
    prior = cxrgaze.priors.lesion(readings, ellipses, size = 16)['Atelectasis']
    rows, columns = numpy.indices((16, 16)) + 0.5
    maps = {'centre': -numpy.hypot(rows - 8, columns - 8), 'prior': prior, 'random': numpy.random.default_rng(0).random((16, 16))}

    scores = [cxrgaze.localisation.auc(maps[name], cxrgaze.ellipses.draw(ellipses[item.reading], 'Atelectasis', item, size = 16), prior) for item in readings]

    assert numpy.mean(scores) == pytest.approx(0.5, abs = 1e-12)

def test_localisation_complement_bias() -> None:

    readings, ellipses = lesions()
    frequency = cxrgaze.priors.lesion(readings, ellipses, normalise = False, size = 16)['Atelectasis']
    masks = [cxrgaze.ellipses.draw(ellipses[item.reading], 'Atelectasis', item, size = 16) for item in readings]

    scores = [cxrgaze.localisation.auc(frequency, mask, frequency * ~mask) for mask in masks]

    assert numpy.mean(scores) > 0.5

def test_localisation_plain_auc() -> None:

    explanation = numpy.array([[9., 3., 1., 9.], [9., 2., 2., 9.], [9., 1., 0., 9.], [9., 0., 1., 9.]])
    mask = numpy.zeros((4, 4), dtype = numpy.bool)
    mask[0, 1] = mask[1, 1] = True
    region = numpy.zeros((4, 4), dtype = numpy.bool)
    region[:, 1:3] = True

    assert cxrgaze.localisation.auc(explanation, mask, (region & ~mask).astype(numpy.float64)) == pytest.approx(23 / 24)

@pytest.mark.parametrize(('threshold', 'expected'), OVERLAPS)
def test_localisation_overlap_threshold(
    threshold: float,
    expected: float
) -> None:

    explanation = numpy.array([[-5., 1., 0.8, -5.], [-5., 0.5, 0., -5.], [-5., 0., 0., -5.], [-5., 0., 0., -5.]])
    mask = numpy.zeros((4, 4), dtype = numpy.bool)
    mask[0, 1] = mask[1, 2] = True
    region = numpy.zeros((4, 4), dtype = numpy.bool)
    region[:, 1:3] = True

    assert cxrgaze.localisation.iou(explanation, mask, region, threshold) == pytest.approx(expected)

def test_localisation_overlap_constant() -> None:

    mask = numpy.zeros((4, 4), dtype = numpy.bool)
    mask[0, 1] = True
    region = numpy.zeros((4, 4), dtype = numpy.bool)
    region[:, 1:3] = True

    assert cxrgaze.localisation.iou(numpy.zeros((4, 4)), mask, region, 0.5) == 0.

@pytest.mark.parametrize(('explanation', 'expected'), PEAKS)
def test_localisation_hit_share(
    explanation: list[list[float]],
    expected: float
) -> None:

    mask = numpy.zeros((2, 4), dtype = numpy.bool)
    mask[0, 1] = True
    region = numpy.zeros((2, 4), dtype = numpy.bool)
    region[:, 1:3] = True

    assert cxrgaze.localisation.hit(numpy.array(explanation), mask, region) == pytest.approx(expected)

@pytest.mark.parametrize(('explanation', 'expected'), SPILLS)
def test_localisation_spill_share(
    explanation: list[list[float]],
    expected: dict[str, float]
) -> None:

    support = numpy.zeros((2, 4), dtype = numpy.bool)
    support[1, 1:] = True

    assert cxrgaze.localisation.spill(numpy.array(explanation), support) == pytest.approx(expected)

def test_localisation_all_scores() -> None:

    readings, ellipses = lesions()
    prior = cxrgaze.priors.lesion(readings, ellipses, size = 16)['Atelectasis']
    frequency = cxrgaze.priors.lesion(readings, ellipses, normalise = False, size = 16)['Atelectasis']
    mask = cxrgaze.ellipses.draw(ellipses[readings[0].reading], 'Atelectasis', readings[0], size = 16)
    region = numpy.ones((16, 16), dtype = numpy.bool)
    explanation = numpy.random.default_rng(0).random((16, 16))

    scores = cxrgaze.localisation.score(explanation, mask, region, {'auc': prior}, frequency)

    assert list(scores) == ['auc', 'outside', 'plain', 'iou 0.2', 'iou 0.3', 'iou 0.4', 'iou 0.5', 'iou 0.6', 'iou 0.7', 'iou 0.8', 'hit']
    assert scores['auc'] == cxrgaze.localisation.auc(explanation, mask, prior)
    assert scores['outside'] == cxrgaze.localisation.auc(explanation, mask, frequency * ~mask)
    assert scores['plain'] == cxrgaze.localisation.auc(explanation, mask, (~mask).astype(numpy.float64))
    assert scores['iou 0.5'] == cxrgaze.localisation.iou(explanation, mask, region, 0.5)
    assert scores['hit'] == cxrgaze.localisation.hit(explanation, mask, region)

def test_localisation_correct_map() -> None:

    readings, ellipses = lesions()
    prior = cxrgaze.priors.lesion(readings, ellipses, size = 16)['Atelectasis']
    mask = cxrgaze.ellipses.draw(ellipses[readings[0].reading], 'Atelectasis', readings[0], size = 16)

    assert cxrgaze.localisation.auc(mask.astype(numpy.float64), mask, prior) == pytest.approx(1 - prior[mask].sum() / 2)
