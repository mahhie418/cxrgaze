# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Explanation maps of the classifier on the image grid."""

import numpy
import numpy.typing
import torch
import torch.utils.benchmark

import cxrgaze.classifier
import cxrgaze.geometry
import cxrgaze.training

# Cells along each side of a class activation map: DenseNet-121 reduces its 224 input by 32.
CELLS = 7

# Seconds of repeated drawing that time the maps of one image, so that the median rests on many
# runs; torch.utils.benchmark stops after 0.2 seconds by default.
DURATION = 10.

def draw(
    classifier: cxrgaze.classifier.Classifier,
    images: numpy.typing.NDArray[numpy.uint8]
) -> numpy.typing.NDArray[numpy.float32]:

    """Draws the explanation map of each primary disease for each image.

    The map of a disease is its class activation map with the negative cells
    set to zero, upsampled bilinearly from the feature grid to the image grid,
    as Grad-CAM does (Selvaraju et al., ICCV 2017).

    Args:
        classifier: Classifier, on the device to run on.
        images: 8-bit images on the square grid, with shape (count, size, size).

    Returns:
        The maps, with shape (count, diseases, size, size), with the diseases in
        the order of cxrgaze.labels.DISEASES.
    """

    device = next(classifier.parameters()).device

    classifier.eval()

    with torch.no_grad():

        maps = [torch.nn.functional.interpolate(torch.relu(classifier(cxrgaze.classifier.normalise(torch.from_numpy(images[start:start + cxrgaze.training.BATCH]).unsqueeze(1).to(device)))[1]), size = images.shape[-1], mode = 'bilinear', align_corners = False).cpu().numpy() for start in range(0, len(images), cxrgaze.training.BATCH)]

    return numpy.concatenate(maps)

def clock(
    classifier: cxrgaze.classifier.Classifier
) -> torch.utils.benchmark.Measurement:

    """Times the drawing of the explanation maps of one image.

    torch.utils.benchmark sizes its blocks of runs in a warm-up, then repeats
    them for DURATION seconds and waits for the GPU at the end of each block.
    The drawing includes moving the image to the device and the maps back.

    Args:
        classifier: Classifier, on the device to run on.

    Returns:
        The measurement, with the time of one drawing per run.
    """

    images = numpy.zeros((1, cxrgaze.geometry.SIZE, cxrgaze.geometry.SIZE), dtype = numpy.uint8)
    timer = torch.utils.benchmark.Timer(stmt = 'draw(classifier, images)', globals = {'draw': draw, 'classifier': classifier, 'images': images}, num_threads = torch.get_num_threads())

    return timer.blocked_autorange(min_run_time = DURATION)

def activate(
    classifier: cxrgaze.classifier.Classifier,
    images: numpy.typing.NDArray[numpy.uint8]
) -> numpy.typing.NDArray[numpy.float32]:

    """Computes the class activation map of each primary disease for each image on the feature grid.

    Args:
        classifier: Classifier, on the device to run on.
        images: 8-bit images on the square grid, with shape (count, size, size).

    Returns:
        The signed maps, with shape (count, diseases, CELLS, CELLS), with the
        diseases in the order of cxrgaze.labels.DISEASES.
    """

    device = next(classifier.parameters()).device

    classifier.eval()

    with torch.no_grad():

        maps = [classifier(cxrgaze.classifier.normalise(torch.from_numpy(images[start:start + cxrgaze.training.BATCH]).unsqueeze(1).to(device)))[1].cpu().numpy() for start in range(0, len(images), cxrgaze.training.BATCH)]

    return numpy.concatenate(maps)

def attend(
    maps: numpy.typing.NDArray[numpy.float32]
) -> numpy.typing.NDArray[numpy.float32]:

    """Computes the attention that the gaze alignment loss compares with the gaze.

    The attention is the softmax over the feature grid of the class activation
    maps averaged over the diseases, as in cxrgaze.alignment.loss.

    Args:
        maps: Signed class activation maps (see activate), with shape (count, diseases, cells, cells).

    Returns:
        The attention of each image, with shape (count, cells, cells), summing to 1.
    """

    means = torch.from_numpy(maps).mean(dim = 1)

    return torch.softmax(means.flatten(1), dim = 1).reshape(means.shape).numpy()

def enlarge(
    maps: numpy.typing.NDArray[numpy.floating]
) -> numpy.typing.NDArray[numpy.float32]:

    """Upsamples maps from the feature grid to the image grid bilinearly, as draw does.

    Args:
        maps: Maps on the feature grid, with shape (count, cells, cells).

    Returns:
        The maps on the square grid, with shape (count, size, size).
    """

    return torch.nn.functional.interpolate(torch.from_numpy(numpy.asarray(maps, dtype = numpy.float32)).unsqueeze(1), size = cxrgaze.geometry.SIZE, mode = 'bilinear', align_corners = False).squeeze(1).numpy()

def centre(
    *,
    size: int = cxrgaze.geometry.SIZE
) -> numpy.typing.NDArray[numpy.float64]:

    """Draws a map that depends only on the distance from the centre of the grid.

    Its value at a pixel is minus that distance, so it ranks the pixels from
    the centre outwards. The padding is centred, so the grid's centre is the
    image's.

    Args:
        size: Side of the grid in pixels.

    Returns:
        The size by size map, with rows first.
    """

    rows, columns = numpy.indices((size, size)) + 0.5

    return -numpy.hypot(rows - size / 2, columns - size / 2)

def coarsen(
    maps: numpy.typing.NDArray[numpy.floating] | numpy.typing.NDArray[numpy.bool],
    *,
    cells: int = CELLS
) -> numpy.typing.NDArray[numpy.float32]:

    """Average-pools maps to the grid of the class activation maps and upsamples them back.

    The upsampling is bilinear, as in draw. Applied to reference masks, it
    gives each mask as the grid of the class activation maps can carry it.

    Args:
        maps: Maps on the square grid, with shape (count, size, size).
        cells: Cells along each side of the coarse grid.

    Returns:
        The coarsened maps, with the same shape.
    """

    pooled = torch.nn.functional.adaptive_avg_pool2d(torch.from_numpy(numpy.asarray(maps, dtype = numpy.float32)).unsqueeze(1), cells)

    return torch.nn.functional.interpolate(pooled, size = maps.shape[-1], mode = 'bilinear', align_corners = False).squeeze(1).numpy()
