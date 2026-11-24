# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import dataclasses

import numpy
import numpy.typing
import pytest

import cxrgaze.boxes
import cxrgaze.ellipses
import cxrgaze.fixations
import cxrgaze.labels
import cxrgaze.priors
import cxrgaze.reflacx
import cxrgaze.vindrcxr

NARROW = [[1, 1, 0, 0]] * 4

WIDE = [[0, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 1], [0, 1, 1, 0]]

def reading(
    identifier: str,
    certainty: int
) -> cxrgaze.reflacx.Reading:

    certainties: dict[str, int | None] = {label: certainty if label == 'Atelectasis' else 0 for label in cxrgaze.labels.LABELS}

    return cxrgaze.reflacx.Reading(reading = identifier, phase = 3, patient = '1', study = 's1', image = identifier, width = 4, height = 4, partition = 'train', gaze = True, certainties = certainties)

def ellipse(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float
) -> cxrgaze.ellipses.Ellipse:

    return cxrgaze.ellipses.Ellipse(xmin = xmin, ymin = ymin, xmax = xmax, ymax = ymax, certainty = 5, labels = frozenset({'Atelectasis'}))

def image(
    identifier: str,
    *labels: str
) -> cxrgaze.vindrcxr.Image:

    return cxrgaze.vindrcxr.Image(image = identifier, split = 'train', width = 4, height = 4, labels = {label: label in labels for label in cxrgaze.labels.DISEASES})

def box(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    reader: str
) -> cxrgaze.boxes.Box:

    return cxrgaze.boxes.Box(xmin = xmin, ymin = ymin, xmax = xmax, ymax = ymax, labels = frozenset({'Atelectasis'}), reader = reader)

def fixation(
    x: float,
    y: float
) -> cxrgaze.fixations.Fixation:

    return cxrgaze.fixations.Fixation(x = x, y = y, duration = 1., resolution = (0.001, 0.001), display = (0., 0., 4., 4.))

def point(
    row: int,
    column: int
) -> numpy.typing.NDArray[numpy.float64]:

    heatmap = numpy.zeros((4, 4))
    heatmap[row, column] = 1

    return heatmap

def test_priors_lesion_mean() -> None:

    readings = [reading('xxx1', 5), reading('xxx2', 3), reading('xxx3', 2)]
    ellipses = {'xxx1': [ellipse(0, 0, 2, 4)], 'xxx2': [ellipse(0, 0, 4, 4)], 'xxx3': [ellipse(2, 0, 4, 4)]}
    priors = cxrgaze.priors.lesion(readings, ellipses, size = 4)

    assert list(priors) == list(cxrgaze.labels.DISEASES)
    assert numpy.allclose(priors['Atelectasis'], (numpy.array(NARROW) / 8 + numpy.array(WIDE) / 12) / 2)

def test_priors_lesion_frequency() -> None:

    readings = [reading('xxx1', 5), reading('xxx2', 3), reading('xxx3', 2)]
    ellipses = {'xxx1': [ellipse(0, 0, 2, 4)], 'xxx2': [ellipse(0, 0, 4, 4)], 'xxx3': [ellipse(2, 0, 4, 4)]}
    priors = cxrgaze.priors.lesion(readings, ellipses, normalise = False, size = 4)

    assert numpy.allclose(priors['Atelectasis'], (numpy.array(NARROW) + numpy.array(WIDE)) / 20)

def test_priors_lesion_absence() -> None:

    priors = cxrgaze.priors.lesion([reading('xxx1', 2)], {'xxx1': [ellipse(0, 0, 4, 4)]}, size = 4)

    assert not any(prior.any() for prior in priors.values())

def test_priors_lesion_certainty() -> None:

    readings = [reading('xxx1', 5), reading('xxx2', 3)]
    ellipses = {'xxx1': [ellipse(0, 0, 2, 4)], 'xxx2': [ellipse(0, 0, 4, 4)]}
    priors = cxrgaze.priors.lesion(readings, ellipses, certainty = 4, size = 4)

    assert numpy.allclose(priors['Atelectasis'], numpy.array(NARROW) / 8)

def test_priors_smoothing_choice() -> None:

    readings = [dataclasses.replace(reading(f'xxx{index}', 5), patient = f'xxx{index}') for index in range(3)]
    ellipses = {'xxx0': [ellipse(0, 0, 1, 4)], 'xxx1': [ellipse(1, 0, 2, 4)], 'xxx2': [ellipse(2, 0, 3, 4)]}
    smoothing = cxrgaze.priors.smooth(readings, ellipses, size = 4)['Atelectasis']

    assert smoothing.deviation in cxrgaze.priors.DEVIATIONS[1:]
    assert smoothing.floor in cxrgaze.priors.FLOORS
    assert smoothing.prior.sum() == pytest.approx(1.)
    assert smoothing.prior.min() > 0

def test_priors_smoothing_patient() -> None:

    readings = [reading('xxx1', 5), reading('xxx2', 3)]
    ellipses = {'xxx1': [ellipse(0, 0, 2, 4)], 'xxx2': [ellipse(0, 0, 4, 4)]}
    smoothing = cxrgaze.priors.smooth(readings, ellipses, size = 4)['Atelectasis']

    assert (smoothing.deviation, smoothing.floor) == (0., 0.)
    assert numpy.allclose(smoothing.prior, cxrgaze.priors.lesion(readings, ellipses, size = 4)['Atelectasis'])

def test_priors_box_mean() -> None:

    images = [image('xxx1', 'Atelectasis'), image('xxx2')]
    boxes = {'xxx1': [box(0, 0, 2, 4, 'R1'), box(0, 0, 2, 2, 'R1'), box(0, 0, 4, 4, 'R2')], 'xxx2': [box(0, 0, 4, 4, 'R1')]}
    priors = cxrgaze.priors.box(images, boxes, size = 4)

    assert numpy.allclose(priors['Atelectasis'], numpy.array([[3, 3, 1, 1]] * 4) / 32)
    assert not priors['Pneumothorax'].any()

def test_priors_gaze_mean() -> None:

    readings = [reading('xxx1', 5), reading('xxx2', 3), reading('xxx3', 0)]
    fixations = {'xxx1': [fixation(0.5, 0.5)], 'xxx2': [fixation(3.5, 3.5)], 'xxx3': [fixation(0.5, 3.5)]}
    overall, specific = cxrgaze.priors.gaze(readings, fixations, size = 4)

    assert numpy.allclose(overall, (point(0, 0) + point(3, 3) + point(3, 0)) / 3)
    assert numpy.allclose(specific['Atelectasis'], (point(0, 0) + point(3, 3)) / 2)
    assert not specific['Pneumothorax'].any()
