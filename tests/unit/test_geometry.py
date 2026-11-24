# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import numpy
import pytest
import torchxrayvision

import cxrgaze.geometry

SIZES = [
    (32, 17),
    (17, 32),
    (31, 16),
    (20, 20)
]

def test_geometry_placement_landscape() -> None:

    placement = cxrgaze.geometry.place(32, 16, size = 4)

    assert placement == cxrgaze.geometry.Placement(scale = 0.125, left = 0., top = 1.)

def test_geometry_placement_portrait() -> None:

    placement = cxrgaze.geometry.place(17, 32, size = 4)

    assert placement == cxrgaze.geometry.Placement(scale = 0.125, left = 0.875, top = 0.)

def test_geometry_point_transform() -> None:

    placement = cxrgaze.geometry.place(32, 16, size = 4)
    points = cxrgaze.geometry.transform(numpy.array([[0., 0.], [32., 16.], [8., 4.]]), placement)

    assert numpy.allclose(points, [[0., 1.], [4., 3.], [1., 1.5]])

def test_geometry_image_padding() -> None:

    image = numpy.full((16, 32), 255, dtype = numpy.uint8)
    resized = cxrgaze.geometry.resize(image, size = 4)

    assert resized.dtype == numpy.uint8
    assert resized.tolist() == [[0] * 4, [255] * 4, [255] * 4, [0] * 4]

def test_geometry_block_alignment() -> None:

    image = numpy.zeros((16, 32), dtype = numpy.uint8)
    image[0:8, 8:16] = 255

    resized = cxrgaze.geometry.resize(image, size = 4)
    corner = cxrgaze.geometry.transform(numpy.array([8., 0.]), cxrgaze.geometry.place(32, 16, size = 4))

    assert corner.tolist() == [1., 1.]
    assert resized[1, 1] == 255
    assert int(resized.sum()) == 255

@pytest.mark.parametrize(('width', 'height'), SIZES)
def test_geometry_crop_square(
    width: int,
    height: int
) -> None:

    image = numpy.arange(width * height).reshape(height, width)
    left, top, side = cxrgaze.geometry.square(width, height)

    assert numpy.array_equal(image[top:top + side, left:left + side], torchxrayvision.datasets.XRayCenterCrop()(image[numpy.newaxis])[0])

def test_geometry_image_cropping() -> None:

    image = numpy.zeros((16, 32), dtype = numpy.uint8)
    image[:, 8:24] = 255

    cropped = cxrgaze.geometry.crop(image, size = 4)

    assert cropped.dtype == numpy.uint8
    assert cropped.tolist() == [[255] * 4] * 4

def test_geometry_image_region() -> None:

    expected = numpy.zeros((30, 30), dtype = numpy.bool)
    expected[:, 5:25] = True

    assert numpy.array_equal(cxrgaze.geometry.region(20, 30, size = 30), expected)

def test_geometry_crop_window() -> None:

    expected = numpy.zeros((30, 30), dtype = numpy.bool)
    expected[5:25, 5:25] = True

    assert numpy.array_equal(cxrgaze.geometry.window(20, 30, size = 30), expected)
