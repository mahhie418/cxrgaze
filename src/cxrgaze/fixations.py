# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Fixations of REFLACX readings and the gaze heatmaps drawn from them."""

import collections.abc
import csv
import dataclasses
import math
import os
import pathlib

import numpy
import numpy.typing

import cxrgaze.geometry
import cxrgaze.reflacx

FILE = 'fixations.csv'

# Standard deviation of each fixation's Gaussian, in degrees of visual angle.
DEVIATION = 1.

_COLUMNS = (
    'timestamp_start_fixation', 'timestamp_end_fixation', 'x_position', 'y_position',
    'angular_resolution_x_pixels_per_degree', 'angular_resolution_y_pixels_per_degree',
    'xmin_shown_from_image', 'ymin_shown_from_image', 'xmax_shown_from_image', 'ymax_shown_from_image'
)

_ERF = numpy.vectorize(math.erf, otypes = [numpy.float64])

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Fixation:

    """One fixation of a radiologist's gaze during a reading.

    Attributes:
        x: Horizontal position in image pixels.
        y: Vertical position in image pixels.
        duration: Length of the fixation in seconds.
        resolution: Image pixels in one degree of visual angle along x and y at
                    the fixation, with the zoom of that moment included.
        display: Part of the image on screen as xmin, ymin, xmax and ymax, in
                 image pixels.
    """

    x: float
    y: float
    duration: float
    resolution: tuple[float, float]
    display: tuple[float, float, float, float]

def read(
    dataset: pathlib.Path,
    reading: cxrgaze.reflacx.Reading
) -> list[Fixation]:

    """Reads the fixations of one reading.

    Args:
        dataset: Directory that holds the physionet.org download tree.
        reading: Reading whose fixations are wanted; it must keep its
                 eye-tracking data.

    Returns:
        The fixations in the order of the file.

    Raises:
        REFLACXError: The fixation file is missing, lacks a column, or has rows
                      that cannot be read. Messages give counts, never values.
    """

    path = pathlib.Path(os.path.join(dataset, *cxrgaze.reflacx.ROOT, cxrgaze.reflacx.READINGS, reading.reading, FILE))

    if not path.is_file(): raise cxrgaze.reflacx.REFLACXError(f'{FILE} is missing')

    with path.open(encoding = 'utf-8', newline = '') as file:

        reader = csv.DictReader(file)
        rows = list(reader)

    if (missing := sorted(set(_COLUMNS) - set(reader.fieldnames or []))): raise cxrgaze.reflacx.REFLACXError(f'{FILE} lacks columns: {', '.join(missing)}')

    fixations = []
    failures = 0

    for row in rows:

        try: fixations.append(_parse(row))
        except ValueError: failures += 1

    if failures: raise cxrgaze.reflacx.REFLACXError(f'{FILE} has rows that cannot be read: {failures}')

    return fixations

def draw(
    fixations: collections.abc.Iterable[Fixation],
    reading: cxrgaze.reflacx.Reading,
    *,
    size: int = cxrgaze.geometry.SIZE
) -> numpy.typing.NDArray[numpy.float64]:

    """Draws the gaze heatmap of a reading on the square grid of its image.

    Each fixation adds a Gaussian centred on it and weighted by its duration,
    with a standard deviation of one degree of visual angle along each axis
    (Bigolin Lanfredi et al. 2023). As in the REFLACX authors' code, the
    Gaussian covers only the part of the image on screen during the fixation
    and is not rescaled, so a fixation off that part still adds the tail that
    falls on it; the padding gets nothing. Integrating each Gaussian over the
    grid pixels equals drawing it at the image's resolution and shrinking it
    with area interpolation.

    Args:
        fixations: Fixations of the reading.
        reading: Reading, for the size of its image.
        size: Side of the grid in pixels.

    Returns:
        The size by size heatmap, with rows first, summing to 1; all zeros when
        no fixation adds anything.
    """

    placement = cxrgaze.geometry.place(reading.width, reading.height, size = size)
    edges = numpy.arange(size + 1, dtype = numpy.float64)
    heatmap = numpy.zeros((size, size))

    for fixation in fixations:

        xmin, ymin, xmax, ymax = fixation.display
        corners = numpy.array([[max(xmin, 0), max(ymin, 0)], [min(xmax, reading.width), min(ymax, reading.height)]])
        left, top, right, bottom = (float(value) for value in cxrgaze.geometry.transform(corners, placement).ravel())
        x, y = (float(value) for value in cxrgaze.geometry.transform(numpy.array([fixation.x, fixation.y]), placement))
        horizontal, vertical = (resolution * DEVIATION * placement.scale for resolution in fixation.resolution)
        columns = _integrate(edges, x, horizontal, left, right)
        rows = _integrate(edges, y, vertical, top, bottom)
        heatmap += fixation.duration * numpy.outer(rows, columns)

    total = heatmap.sum()

    return heatmap / total if total > 0 else heatmap

def visible(
    fixation: Fixation,
    reading: cxrgaze.reflacx.Reading
) -> float:

    """Measures the share of the image that was on screen during a fixation.

    REFLACX gives the part of the image shown on the screen at the start of
    each fixation, which zooming and panning change.

    Args:
        fixation: Fixation of the reading.
        reading: Reading, for the size of its image.

    Returns:
        The share of the image's area on screen, from 0 to 1.
    """

    xmin, ymin, xmax, ymax = fixation.display
    width = max(min(xmax, reading.width) - max(xmin, 0), 0)
    height = max(min(ymax, reading.height) - max(ymin, 0), 0)

    return width * height / (reading.width * reading.height)

def _parse(
    row: dict[str, str]
) -> Fixation:

    start, end, x, y, horizontal, vertical, xmin, ymin, xmax, ymax = (float(row[column]) for column in _COLUMNS)

    if not (start <= end and horizontal > 0 and vertical > 0): raise ValueError

    return Fixation(x = x, y = y, duration = end - start, resolution = (horizontal, vertical), display = (xmin, ymin, xmax, ymax))

def _integrate(
    edges: numpy.typing.NDArray[numpy.float64],
    centre: float,
    deviation: float,
    start: float,
    end: float
) -> numpy.typing.NDArray[numpy.float64]:

    clipped = (numpy.clip(edges, start, end) - centre) / (deviation * math.sqrt(2))

    return numpy.diff(_ERF(clipped)) / 2
