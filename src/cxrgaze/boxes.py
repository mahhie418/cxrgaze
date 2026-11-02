"""Boxes of the VinDr-CXR test consensus and the masks drawn from them."""

import collections.abc
import csv
import dataclasses
import os
import pathlib

import numpy
import numpy.typing

import cxrgaze.geometry
import cxrgaze.vindrcxr

FILE = 'annotations_test.csv'

# Label of the rows that carry no box.
NORMAL = 'No finding'

_BOUNDS = ('x_min', 'y_min', 'x_max', 'y_max')
_COLUMNS = ('image_id', 'class_name', *_BOUNDS)

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Box:

    """One box that the consensus drew on a VinDr-CXR test image.

    Attributes:
        xmin: Left edge in image pixels.
        ymin: Top edge in image pixels.
        xmax: Right edge in image pixels.
        ymax: Bottom edge in image pixels.
        labels: Primary diseases that the box's VinDr-CXR label belongs to
                (see cxrgaze.vindrcxr.SOURCES); empty for the other labels.
    """

    xmin: float
    ymin: float
    xmax: float
    ymax: float
    labels: frozenset[str]

def read(
    dataset: pathlib.Path
) -> dict[str, list[Box]]:

    """Reads the boxes of the test images.

    Args:
        dataset: Directory that holds the physionet.org download tree.

    Returns:
        The boxes by image identifier, in the order of the file; images with
        no finding have none.

    Raises:
        VinDrCXRError: The box file is missing, lacks a column, or has rows
                       that cannot be read. Messages give counts, never values.
    """

    path = pathlib.Path(os.path.join(dataset, *cxrgaze.vindrcxr.ROOT, cxrgaze.vindrcxr.ANNOTATIONS, FILE))

    if not path.is_file(): raise cxrgaze.vindrcxr.VinDrCXRError(f'{FILE} is missing')

    with path.open(encoding = 'utf-8', newline = '') as file:

        reader = csv.DictReader(file)
        rows = list(reader)

    if (missing := sorted(set(_COLUMNS) - set(reader.fieldnames or []))): raise cxrgaze.vindrcxr.VinDrCXRError(f'{FILE} lacks columns: {', '.join(missing)}')

    boxes = {}
    failures = 0

    for row in rows:

        if row['class_name'] == NORMAL: continue

        try: boxes.setdefault(row['image_id'], []).append(_parse(row))
        except ValueError: failures += 1

    if failures: raise cxrgaze.vindrcxr.VinDrCXRError(f'{FILE} has rows that cannot be read: {failures}')

    return boxes

def draw(
    boxes: collections.abc.Iterable[Box],
    label: str,
    image: cxrgaze.vindrcxr.Image,
    *,
    size: int = cxrgaze.geometry.SIZE
) -> numpy.typing.NDArray[numpy.bool]:

    """Draws the mask of one primary disease on the square grid of an image.

    The mask is the union of the disease's boxes. A grid pixel belongs to it
    when its centre lies inside one of those boxes and on the image rather
    than on the padding, as for the REFLACX ellipses.

    Args:
        boxes: Boxes of the image.
        label: Primary disease whose mask is wanted.
        image: Image, for its size.
        size: Side of the grid in pixels.

    Returns:
        The size by size mask, with rows first.
    """

    placement = cxrgaze.geometry.place(image.width, image.height, size = size)
    (left, top), (right, bottom) = cxrgaze.geometry.transform(numpy.array([[0.0, 0.0], [image.width, image.height]]), placement)
    centres = numpy.arange(size) + 0.5
    columns, rows = centres[numpy.newaxis, :], centres[:, numpy.newaxis]
    mask = numpy.zeros((size, size), dtype = numpy.bool)

    for box in boxes:

        if label not in box.labels: continue

        (xmin, ymin), (xmax, ymax) = cxrgaze.geometry.transform(numpy.array([[box.xmin, box.ymin], [box.xmax, box.ymax]]), placement)
        mask |= (xmin <= columns) & (columns < xmax) & (ymin <= rows) & (rows < ymax)

    return mask & (left <= columns) & (columns < right) & (top <= rows) & (rows < bottom)

def _parse(
    row: dict[str, str]
) -> Box:

    xmin, ymin, xmax, ymax = (float(row[bound]) for bound in _BOUNDS)

    if not (xmin <= xmax and ymin <= ymax): raise ValueError

    return Box(xmin = xmin, ymin = ymin, xmax = xmax, ymax = ymax, labels = frozenset(disease for disease, sources in cxrgaze.vindrcxr.SOURCES.items() if row['class_name'] in sources))
