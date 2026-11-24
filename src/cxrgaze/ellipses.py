# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Abnormality ellipses of REFLACX readings and the masks drawn from them."""

import collections.abc
import csv
import dataclasses
import os
import pathlib

import numpy
import numpy.typing

import cxrgaze.geometry
import cxrgaze.labels
import cxrgaze.reflacx

FILE = 'anomaly_location_ellipses.csv'

_BOUNDS = ('xmin', 'ymin', 'xmax', 'ymax')
_COLUMNS = (*_BOUNDS, 'certainty')
_FLAGS = {'True': True, 'False': False}

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Ellipse:

    """One abnormality ellipse that a radiologist drew in a reading.

    REFLACX ellipses are axis-aligned, so their bounding box defines them.

    Attributes:
        xmin: Left edge in image pixels.
        ymin: Top edge in image pixels.
        xmax: Right edge in image pixels.
        ymax: Bottom edge in image pixels.
        certainty: Certainty from 1 to 5 that the radiologist gave the ellipse.
        labels: Labels of the ellipse (see cxrgaze.labels); in Phase 1, only
                the primary diseases.
    """

    xmin: float
    ymin: float
    xmax: float
    ymax: float
    certainty: int
    labels: frozenset[str]

def read(
    dataset: pathlib.Path,
    reading: cxrgaze.reflacx.Reading
) -> list[Ellipse]:

    """Reads the ellipses of one reading.

    Args:
        dataset: Directory that holds the physionet.org download tree.
        reading: Reading whose ellipses are wanted.

    Returns:
        The ellipses in the order of the file; empty when the radiologist drew none.

    Raises:
        REFLACXError: The ellipse file is missing, lacks a column, or has rows
                      that cannot be read. Messages give counts, never values.
    """

    path = pathlib.Path(os.path.join(dataset, *cxrgaze.reflacx.ROOT, cxrgaze.reflacx.READINGS, reading.reading, FILE))

    if not path.is_file(): raise cxrgaze.reflacx.REFLACXError(f'{FILE} is missing')

    with path.open(encoding = 'utf-8', newline = '') as file:

        reader = csv.DictReader(file)
        rows = list(reader)

    if (missing := sorted({*_COLUMNS, *cxrgaze.labels.columns(reading.phase)} - set(reader.fieldnames or []))): raise cxrgaze.reflacx.REFLACXError(f'{FILE} lacks columns: {', '.join(missing)}')

    ellipses = []
    failures = 0

    for row in rows:

        try: ellipses.append(_parse(row, reading.phase))
        except ValueError: failures += 1

    if failures: raise cxrgaze.reflacx.REFLACXError(f'{FILE} has rows that cannot be read: {failures}')

    return ellipses

def draw(
    ellipses: collections.abc.Iterable[Ellipse],
    label: str,
    reading: cxrgaze.reflacx.Reading,
    *,
    certainty: int = cxrgaze.labels.THRESHOLD,
    size: int = cxrgaze.geometry.SIZE
) -> numpy.typing.NDArray[numpy.bool]:

    """Draws the mask of one label on the square grid of a reading's image.

    The mask is the union of the label's ellipses whose certainty reaches the
    threshold. A grid pixel belongs to it when its centre lies inside one of
    those ellipses and on the image rather than on the padding.

    Args:
        ellipses: Ellipses of the reading.
        label: Label whose mask is wanted.
        reading: Reading, for the size of its image.
        certainty: Smallest certainty of the ellipses that count.
        size: Side of the grid in pixels.

    Returns:
        The size by size mask, with rows first.
    """

    placement = cxrgaze.geometry.place(reading.width, reading.height, size = size)
    centres = numpy.arange(size) + 0.5
    columns, rows = centres[numpy.newaxis, :], centres[:, numpy.newaxis]
    mask = numpy.zeros((size, size), dtype = numpy.bool)

    for ellipse in ellipses:

        if label not in ellipse.labels or ellipse.certainty < certainty: continue

        xmin, ymin, xmax, ymax = (float(value) for value in cxrgaze.geometry.transform(numpy.array([[ellipse.xmin, ellipse.ymin], [ellipse.xmax, ellipse.ymax]]), placement).ravel())
        mask |= ((columns - (xmin + xmax) / 2) / ((xmax - xmin) / 2)) ** 2 + ((rows - (ymin + ymax) / 2) / ((ymax - ymin) / 2)) ** 2 <= 1

    return mask & cxrgaze.geometry.region(reading.width, reading.height, size = size)

def union(
    ellipses: collections.abc.Iterable[Ellipse],
    reading: cxrgaze.reflacx.Reading,
    *,
    certainty: int = cxrgaze.labels.THRESHOLD,
    size: int = cxrgaze.geometry.SIZE
) -> numpy.typing.NDArray[numpy.float64]:

    """Draws the union of a reading's masks of the primary diseases as a map that sums to 1.

    It takes the place of the gaze heatmap as the target of the gaze
    alignment loss in the positive control (cxrgaze.training.CONTROL).

    Args:
        ellipses: Ellipses of the reading.
        reading: Reading, for the size of its image.
        certainty: Smallest certainty of the ellipses that count.
        size: Side of the grid in pixels.

    Returns:
        The size by size map, with rows first, spread evenly over the union;
        all zeros when no ellipse of a primary disease counts.
    """

    items = list(ellipses)
    mask = numpy.any([draw(items, label, reading, certainty = certainty, size = size) for label in cxrgaze.labels.DISEASES], axis = 0)

    return mask / mask.sum() if mask.any() else numpy.zeros((size, size))

def _parse(
    row: dict[str, str],
    phase: int
) -> Ellipse:

    xmin, ymin, xmax, ymax = (float(row[bound]) for bound in _BOUNDS)

    if not (xmin < xmax and ymin < ymax) or any(row[column] not in _FLAGS for column in cxrgaze.labels.columns(phase)): raise ValueError

    return Ellipse(
        xmin = xmin,
        ymin = ymin,
        xmax = xmax,
        ymax = ymax,
        certainty = cxrgaze.labels.parse(row['certainty']),
        labels = frozenset(label for label in cxrgaze.labels.LABELS if any(_FLAGS[row[source]] for source in cxrgaze.labels.sources(label, phase)))
    )
