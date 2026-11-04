"""Lesion priors and static gaze priors drawn from the training readings and images."""

import collections.abc

import numpy
import numpy.typing

import cxrgaze.boxes
import cxrgaze.ellipses
import cxrgaze.fixations
import cxrgaze.geometry
import cxrgaze.labels
import cxrgaze.reflacx
import cxrgaze.vindrcxr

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

def _scale(
    total: numpy.typing.NDArray[numpy.float64]
) -> numpy.typing.NDArray[numpy.float64]:

    return total / mass if (mass := total.sum()) > 0 else total
