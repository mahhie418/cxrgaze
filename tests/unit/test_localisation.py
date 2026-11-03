import numpy
import pytest

import cxrgaze.ellipses
import cxrgaze.labels
import cxrgaze.localisation
import cxrgaze.priors
import cxrgaze.reflacx

BOUNDS = [(1, 1, 7, 9), (4, 2, 12, 8), (8, 6, 15, 15), (2, 9, 8, 15), (5, 5, 11, 11)]

RANKINGS = [
    ([[2.0, 1.0], [1.0, 0.0]], [[1.0, 1.0], [1.0, 1.0]], 0.875),
    ([[1.0, 1.0], [0.0, 0.0]], [[1.0, 1.0], [1.0, 1.0]], 0.75),
    ([[2.0, 1.0], [1.0, 0.0]], [[0.0, 1.0], [0.0, 3.0]], 1.0),
    ([[1.0, 2.0], [1.0, 0.0]], [[2.0, 1.0], [1.0, 0.0]], 0.375)
]

LOCATIONS = ['centre', 'prior', 'random']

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

def test_localisation_correct_map() -> None:

    readings, ellipses = lesions()
    prior = cxrgaze.priors.lesion(readings, ellipses, size = 16)['Atelectasis']
    mask = cxrgaze.ellipses.draw(ellipses[readings[0].reading], 'Atelectasis', readings[0], size = 16)

    assert cxrgaze.localisation.auc(mask.astype(numpy.float64), mask, prior) == pytest.approx(1 - prior[mask].sum() / 2)
