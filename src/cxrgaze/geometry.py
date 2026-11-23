# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Square padding and resizing of images, with the matching transform of coordinates, and the centre crop that the padding replaces."""

import dataclasses

import cv2
import numpy
import numpy.typing

# Side of the square grid, the input size of TorchXRayVision's densenet121-res224-chex
# (Cohen et al. 2022).
SIZE = 224

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Placement:

    """Where an image lands on the square grid after padding and resizing.

    Attributes:
        scale: Grid pixels per image pixel.
        left: Grid x coordinate of the image's left edge.
        top: Grid y coordinate of the image's top edge.
    """

    scale: float
    left: float
    top: float

def place(
    width: int,
    height: int,
    *,
    size: int = SIZE
) -> Placement:

    """Computes where an image lands on the square grid.

    The image is padded to a square and centred; when the difference between
    its sides is odd, the extra padding pixel goes to the right or the bottom.
    The square is then scaled to size by size pixels.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        size: Side of the grid in pixels.

    Returns:
        The placement of the image on the grid.
    """

    side = max(width, height)
    scale = size / side

    return Placement(scale = scale, left = (side - width) // 2 * scale, top = (side - height) // 2 * scale)

def transform(
    points: numpy.typing.NDArray[numpy.float64],
    placement: Placement
) -> numpy.typing.NDArray[numpy.float64]:

    """Maps image coordinates to grid coordinates.

    Args:
        points: Array whose last axis holds x and y in image pixels, with the
                origin at the top-left corner of the top-left pixel.
        placement: Placement of the image on the grid.

    Returns:
        The same points in grid pixels.
    """

    return points * placement.scale + numpy.array([placement.left, placement.top])

def resize(
    image: numpy.typing.NDArray[numpy.uint8],
    *,
    size: int = SIZE
) -> numpy.typing.NDArray[numpy.uint8]:

    """Pads a grayscale image to a centred square with zeros and resizes it.

    Uses area interpolation. The result agrees with `place` and `transform`.

    Args:
        image: Grayscale image, with rows first.
        size: Side of the result in pixels.

    Returns:
        The size by size image.
    """

    height, width = image.shape
    side = max(width, height)
    left, top = (side - width) // 2, (side - height) // 2

    square = numpy.zeros((side, side), dtype = numpy.uint8)
    square[top:top + height, left:left + width] = image

    return numpy.asarray(cv2.resize(square, (size, size), interpolation = cv2.INTER_AREA), dtype = numpy.uint8)

def square(
    width: int,
    height: int
) -> tuple[int, int, int]:

    """Finds the centred square that a centre crop keeps.

    The square is the one TorchXRayVision's XRayCenterCrop keeps, after which
    its chex weights were trained (Cohen et al., MIDL 2022, train_model.py):
    its side is the shorter side of the image, and its left and top edges are
    half the width and half the height less half the side, each half rounded down.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.

    Returns:
        The left and top edges and the side of the square, in image pixels.
    """

    side = min(width, height)

    return width // 2 - side // 2, height // 2 - side // 2, side

def crop(
    image: numpy.typing.NDArray[numpy.uint8],
    *,
    size: int = SIZE
) -> numpy.typing.NDArray[numpy.uint8]:

    """Crops a grayscale image to its centred square and resizes it.

    Uses area interpolation, as resize does, so the two differ only in cutting
    the long side instead of padding the short one.

    Args:
        image: Grayscale image, with rows first.
        size: Side of the result in pixels.

    Returns:
        The size by size image.
    """

    height, width = image.shape
    left, top, side = square(width, height)

    return numpy.asarray(cv2.resize(image[top:top + side, left:left + side], (size, size), interpolation = cv2.INTER_AREA), dtype = numpy.uint8)

def window(
    width: int,
    height: int,
    *,
    size: int = SIZE
) -> numpy.typing.NDArray[numpy.bool]:

    """Marks the grid pixels of a padded image that its centre crop would keep.

    A grid pixel is kept when its centre lies inside the centred square, as
    for the masks of ellipses and boxes.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        size: Side of the grid in pixels.

    Returns:
        The size by size mask of the kept pixels, with rows first.
    """

    left, top, side = square(width, height)

    return _mark(numpy.array([[left, top], [left + side, top + side]], dtype = numpy.float64), place(width, height, size = size), size)

def region(
    width: int,
    height: int,
    *,
    size: int = SIZE
) -> numpy.typing.NDArray[numpy.bool]:

    """Marks the grid pixels of a padded image that lie on the image rather than on the padding.

    A grid pixel lies on the image when its centre does, as for the masks of
    ellipses and boxes.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        size: Side of the grid in pixels.

    Returns:
        The size by size mask of the image's pixels, with rows first.
    """

    return _mark(numpy.array([[0., 0.], [width, height]]), place(width, height, size = size), size)

def _mark(
    corners: numpy.typing.NDArray[numpy.float64],
    placement: Placement,
    size: int
) -> numpy.typing.NDArray[numpy.bool]:

    xmin, ymin, xmax, ymax = (float(value) for value in transform(corners, placement).ravel())
    centres = numpy.arange(size) + 0.5
    columns, rows = centres[numpy.newaxis, :], centres[:, numpy.newaxis]

    return (xmin <= columns) & (columns < xmax) & (ymin <= rows) & (rows < ymax)
