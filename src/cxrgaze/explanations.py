"""Explanation maps of the classifier on the image grid."""

import numpy
import numpy.typing
import torch

import cxrgaze.classifier
import cxrgaze.training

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
