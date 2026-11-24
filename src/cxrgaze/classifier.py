# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Classifier whose logits are the spatial means of its class activation maps."""

import typing

import torch
import torch.utils.flop_counter
import torchxrayvision

import cxrgaze.geometry
import cxrgaze.labels

# DenseNet-121 pretrained on CheXpert only, which shares no images with MIMIC-CXR or VinDr-CXR.
WEIGHTS = 'densenet121-res224-chex'

# TorchXRayVision scales 8-bit images linearly to -1024 to 1024 (torchxrayvision.utils.normalize).
RANGE = 1024

# Outputs of the chex weights' own head behind each primary disease, through CheXpert's labels.
# The head has no output for Pleural Other, so Effusion stands in for the pleural abnormality.
# Every TorchXRayVision DenseNet head lists its outputs in the order of default_pathologies.
PATHOLOGIES = {
    'Atelectasis': 'Atelectasis',
    'Consolidation': 'Consolidation',
    'Enlarged cardiac silhouette': 'Cardiomegaly',
    'Lung nodule or mass': 'Lung Lesion',
    'Pleural abnormality': 'Effusion',
    'Pneumothorax': 'Pneumothorax'
}

class Classifier(torch.nn.Module):

    """DenseNet-121 of TorchXRayVision with a linear head on the primary diseases.

    The class activation map (Zhou et al., CVPR 2016) of a disease at a grid
    cell is the head's weights times the rectified features there. The logit
    is the map's spatial mean plus the bias, which equals global average
    pooling followed by the head.

    Attributes:
        features: Convolutional layers of the DenseNet, up to its last batch normalisation.
        head: Linear layer with one output per primary disease.
    """

    def __init__(
        self,
        *,
        weights: str | None = WEIGHTS,
        pretrained: bool = False
    ) -> None:

        """Builds the network and loads the pretrained weights.

        Args:
            weights: Name of the TorchXRayVision weights, downloaded on first use;
                     None for random initialisation.
            pretrained: Whether the head takes the rows of the network's own
                        head for the outputs in PATHOLOGIES, which makes the
                        classifier the off-the-shelf model, rather than
                        PyTorch's default initialisation.
        """

        super().__init__()

        network = torchxrayvision.models.DenseNet(weights = weights)

        self.features = network.features
        self.head = torch.nn.Linear(network.classifier.in_features, len(cxrgaze.labels.DISEASES))

        if pretrained:

            rows = [torchxrayvision.datasets.default_pathologies.index(PATHOLOGIES[label]) for label in cxrgaze.labels.DISEASES]

            with torch.no_grad():

                self.head.weight.copy_(network.classifier.weight[rows])
                self.head.bias.copy_(network.classifier.bias[rows])

    @typing.override
    def forward(  # ty: ignore[invalid-mutable-override]
        self,
        images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:

        """Computes the logits and the class activation maps.

        Args:
            images: Batch of one-channel images in TorchXRayVision's range of
                    -1024 to 1024, with shape (batch, 1, 224, 224).

        Returns:
            The logits, with shape (batch, diseases), and the maps, with shape
            (batch, diseases, 7, 7), with the diseases in the order of
            cxrgaze.labels.DISEASES.
        """

        features = torch.relu(self.features(images))
        maps = torch.einsum('dc,bchw->bdhw', self.head.weight, features)

        return maps.mean(dim = (2, 3)) + self.head.bias, maps

    @typing.override
    def __call__(
        self,
        images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:

        """Runs forward through the hooks of torch.nn.Module, keeping the types of forward.

        torch.nn.Module declares its call as returning Any, which would leave
        the logits and the maps of every caller untyped.

        Args:
            images: Batch of images, as forward takes them.

        Returns:
            The logits and the maps that forward returns.
        """

        return super().__call__(images)

def count(
    classifier: Classifier
) -> tuple[int, int]:

    """Counts the trainable parameters and the multiply-accumulate operations on one image.

    torch.utils.flop_counter counts each multiply-accumulate of the
    convolutions and the matrix products as two operations, so the count is
    half its total. For torchvision's DenseNet-121, that half equals the 2.834
    billion operations that torchvision gives for the model.

    Args:
        classifier: Classifier, on the device to run on.

    Returns:
        The number of trainable parameters and the number of multiply-accumulate
        operations on one image of cxrgaze.geometry.SIZE pixels on each side.
    """

    device = next(classifier.parameters()).device
    images = torch.zeros(1, 1, cxrgaze.geometry.SIZE, cxrgaze.geometry.SIZE, device = device)
    counter = torch.utils.flop_counter.FlopCounterMode(display = False)

    classifier.eval()

    with torch.no_grad(), counter: classifier(images)

    return sum(parameter.numel() for parameter in classifier.parameters() if parameter.requires_grad), counter.get_total_flops() // 2

def normalise(
    images: torch.Tensor
) -> torch.Tensor:

    """Scales 8-bit images to the range of TorchXRayVision.

    Args:
        images: Images with values from 0 to 255.

    Returns:
        Float images with values from -1024 to 1024.
    """

    return images.float() / 255 * (RANGE * 2) - RANGE
