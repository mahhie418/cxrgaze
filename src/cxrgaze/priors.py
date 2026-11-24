# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Lesion priors and static gaze priors drawn from the training readings and images."""

import collections.abc
import dataclasses
import itertools

import cv2
import numpy
import numpy.typing

import cxrgaze.boxes
import cxrgaze.ellipses
import cxrgaze.fixations
import cxrgaze.geometry
import cxrgaze.labels
import cxrgaze.reflacx
import cxrgaze.vindrcxr

# Deviations of the Gaussian blur in pixels of the grid, from none upwards, and shares of the
# uniform prior among which smooth chooses, each about twice or three times the one before.
DEVIATIONS = (0., 1., 2., 4., 8., 16., 32., 64.)
FLOORS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Smoothing:

    """A lesion prior smoothed as a baseline of fixation locations is (see smooth).

    Attributes:
        prior: Smoothed prior on the square grid, with rows first, summing to 1.
        deviation: Standard deviation of the Gaussian blur in pixels of the grid; 0 for none.
        floor: Share of the uniform prior mixed in; 0 for none.
    """

    prior: numpy.typing.NDArray[numpy.float64]
    deviation: float
    floor: float

def lesion(
    readings: collections.abc.Iterable[cxrgaze.reflacx.Reading],
    ellipses: collections.abc.Mapping[str, collections.abc.Sequence[cxrgaze.ellipses.Ellipse]],
    *,
    normalise: bool = True,
    certainty: int = cxrgaze.labels.THRESHOLD,
    size: int = cxrgaze.geometry.SIZE
) -> dict[str, numpy.typing.NDArray[numpy.float64]]:

    """Draws the lesion prior of each primary disease.

    The prior of a disease is the mean, over the readings positive for it, of
    the disease's mask scaled to sum to 1: where a pixel of a positive reading
    taken at random lies. Without normalisation, it is how often each grid
    pixel lies in the disease's mask, scaled to sum to 1, which gives more
    weight to large masks.

    Args:
        readings: Readings to draw from, such as those of the training split.
        ellipses: Ellipses by reading identifier.
        normalise: Whether each mask is scaled to sum to 1 before the mean.
        certainty: Smallest certainty of a positive reading and of the
                   ellipses of its mask.
        size: Side of the grid in pixels.

    Returns:
        The size by size prior of each primary disease, with rows first; all
        zeros for a disease with no positive reading.
    """

    totals = {label: numpy.zeros((size, size)) for label in cxrgaze.labels.DISEASES}

    for reading in readings:

        for label in cxrgaze.labels.DISEASES:

            if (reading.certainties[label] or 0) < certainty: continue

            mask = cxrgaze.ellipses.draw(ellipses[reading.reading], label, reading, certainty = certainty, size = size).astype(numpy.float64)
            totals[label] += _scale(mask) if normalise else mask

    return {label: _scale(total) for label, total in totals.items()}

def smooth(
    readings: collections.abc.Sequence[cxrgaze.reflacx.Reading],
    ellipses: collections.abc.Mapping[str, collections.abc.Sequence[cxrgaze.ellipses.Ellipse]],
    *,
    certainty: int = cxrgaze.labels.THRESHOLD,
    size: int = cxrgaze.geometry.SIZE
) -> dict[str, Smoothing]:

    """Draws the smoothed lesion prior of each primary disease.

    Kümmerer et al. (PNAS 2015) fit their baseline of fixation locations on
    the fixations of all other images, as a histogram mixed with a uniform
    share, and chose the bin width and the share by a grid search. Here the
    lesion prior (see lesion) is blurred with a Gaussian and mixed with a
    uniform share, with the deviation of DEVIATIONS and the share of FLOORS
    under which the masks of each patient are most likely given the prior of
    the other patients' masks: the log-likelihood of each mask, scaled to sum
    to 1, summed over the patients that are left out in turn.

    Args:
        readings: Readings to draw from, such as those of the training split.
        ellipses: Ellipses by reading identifier.
        certainty: Smallest certainty of a positive reading and of the
                   ellipses of its mask.
        size: Side of the grid in pixels.

    Returns:
        The smoothing of each primary disease; for a disease whose masks come
        from fewer than two patients, its lesion prior with deviation and share 0.
    """

    smoothings = {}

    for label in cxrgaze.labels.DISEASES:

        shares: dict[str, numpy.typing.NDArray[numpy.float64]] = {}

        for reading in readings:

            if (reading.certainties[label] or 0) < certainty or not (mask := cxrgaze.ellipses.draw(ellipses[reading.reading], label, reading, certainty = certainty, size = size)).any(): continue

            shares[reading.patient] = shares.get(reading.patient, numpy.zeros((size, size))) + _scale(mask.astype(numpy.float64))

        smoothings[label] = _fit(list(shares.values()), size)

    return smoothings

def box(
    images: collections.abc.Iterable[cxrgaze.vindrcxr.Image],
    boxes: collections.abc.Mapping[str, collections.abc.Sequence[cxrgaze.boxes.Box]],
    *,
    size: int = cxrgaze.geometry.SIZE
) -> dict[str, numpy.typing.NDArray[numpy.float64]]:

    """Draws the lesion prior of each primary disease from the readers' boxes.

    The prior of a disease is the mean, over every image positive for it and
    every reader who drew the disease there, of that reader's mask (the union
    of the reader's boxes for the disease) scaled to sum to 1, as in lesion.
    A reader who drew none adds nothing.

    Args:
        images: Images to draw from, such as those of the training split.
        boxes: Boxes by image identifier, with their readers.
        size: Side of the grid in pixels.

    Returns:
        The size by size prior of each primary disease, with rows first; all
        zeros for a disease with no positive image.
    """

    totals = {label: numpy.zeros((size, size)) for label in cxrgaze.labels.DISEASES}

    for image in images:

        readers = cxrgaze.boxes.group(boxes.get(image.image, []))

        for label in cxrgaze.labels.DISEASES:

            if not image.labels[label]: continue

            for group in readers.values(): totals[label] += _scale(cxrgaze.boxes.draw(group, label, image, size = size).astype(numpy.float64))

    return {label: _scale(total) for label, total in totals.items()}

def gaze(
    readings: collections.abc.Iterable[cxrgaze.reflacx.Reading],
    fixations: collections.abc.Mapping[str, collections.abc.Sequence[cxrgaze.fixations.Fixation]],
    *,
    size: int = cxrgaze.geometry.SIZE
) -> tuple[numpy.typing.NDArray[numpy.float64], dict[str, numpy.typing.NDArray[numpy.float64]]]:

    """Draws the static gaze priors: a global one and one per primary disease.

    The global prior is the mean gaze heatmap over the readings, and the prior
    of a disease is the mean over the readings positive for it; each sums to 1.
    Every heatmap is drawn once.

    Args:
        readings: Readings with gaze to draw from, such as those of the training split.
        fixations: Fixations by reading identifier.
        size: Side of the grid in pixels.

    Returns:
        The size by size global prior and the prior of each primary disease,
        with rows first; all zeros where no reading counts.
    """

    overall = numpy.zeros((size, size))
    totals = {label: numpy.zeros((size, size)) for label in cxrgaze.labels.DISEASES}

    for reading in readings:

        heatmap = cxrgaze.fixations.draw(fixations[reading.reading], reading, size = size)
        overall += heatmap

        for label in cxrgaze.labels.DISEASES:

            if (reading.certainties[label] or 0) >= cxrgaze.labels.THRESHOLD: totals[label] += heatmap

    return _scale(overall), {label: _scale(total) for label, total in totals.items()}

def _blur(
    prior: numpy.typing.NDArray[numpy.float64],
    deviation: float
) -> numpy.typing.NDArray[numpy.float64]:

    if deviation <= 0: return prior

    return numpy.asarray(cv2.GaussianBlur(prior, (0, 0), deviation, borderType = cv2.BORDER_CONSTANT), dtype = numpy.float64)

def _fit(
    shares: list[numpy.typing.NDArray[numpy.float64]],
    size: int
) -> Smoothing:

    total = sum(shares, numpy.zeros((size, size)))

    if len(shares) <= 1: return Smoothing(prior = _scale(total), deviation = 0., floor = 0.)

    likelihoods = dict.fromkeys(itertools.product(DEVIATIONS, FLOORS), 0.)

    for deviation, share in itertools.product(DEVIATIONS, shares):

        rest = _scale(numpy.maximum(_blur(total - share, deviation), 0.))

        weights, values = share[share > 0], rest[share > 0]

        for floor in FLOORS: likelihoods[deviation, floor] += float((weights * numpy.log(values * (1 - floor) + floor / rest.size)).sum())

    deviation, floor = max(likelihoods, key = likelihoods.__getitem__)

    return Smoothing(prior = _scale(_blur(total, deviation)) * (1 - floor) + floor / total.size, deviation = deviation, floor = floor)

def _scale(
    total: numpy.typing.NDArray[numpy.float64]
) -> numpy.typing.NDArray[numpy.float64]:

    return total / mass if (mass := total.sum()) > 0 else total
