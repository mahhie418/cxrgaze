import numpy

import cxrgaze.geometry

def test_geometry_placement_landscape() -> None:

    placement = cxrgaze.geometry.place(32, 16, size = 4)

    assert placement == cxrgaze.geometry.Placement(scale = 0.125, left = 0.0, top = 1.0)

def test_geometry_placement_portrait() -> None:

    placement = cxrgaze.geometry.place(17, 32, size = 4)

    assert placement == cxrgaze.geometry.Placement(scale = 0.125, left = 0.875, top = 0.0)

def test_geometry_point_transform() -> None:

    placement = cxrgaze.geometry.place(32, 16, size = 4)
    points = cxrgaze.geometry.transform(numpy.array([[0.0, 0.0], [32.0, 16.0], [8.0, 4.0]]), placement)

    assert numpy.allclose(points, [[0.0, 1.0], [4.0, 3.0], [1.0, 1.5]])

def test_geometry_image_padding() -> None:

    image = numpy.full((16, 32), 255, dtype = numpy.uint8)
    resized = cxrgaze.geometry.resize(image, size = 4)

    assert resized.dtype == numpy.uint8
    assert resized.tolist() == [[0] * 4, [255] * 4, [255] * 4, [0] * 4]

def test_geometry_block_alignment() -> None:

    image = numpy.zeros((16, 32), dtype = numpy.uint8)
    image[0:8, 8:16] = 255

    resized = cxrgaze.geometry.resize(image, size = 4)
    corner = cxrgaze.geometry.transform(numpy.array([8.0, 0.0]), cxrgaze.geometry.place(32, 16, size = 4))

    assert corner.tolist() == [1.0, 1.0]
    assert resized[1, 1] == 255
    assert int(resized.sum()) == 255
