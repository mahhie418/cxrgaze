"""Square padding and resizing of images, with the matching transform of coordinates."""

import dataclasses

import cv2
import numpy
import numpy.typing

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
