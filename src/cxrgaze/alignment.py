# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Loss that aligns the spatial attention of a classifier with a reading's gaze."""

import torch

def loss(
    maps: torch.Tensor,
    heatmaps: torch.Tensor
) -> torch.Tensor:

    """Computes the KL divergence of the classifier's attention from the gaze.

    The attention is the softmax over the grid of the class activation maps
    averaged over the diseases, independently of the labels, because a reading's
    gaze searches for every abnormality. The gaze is the heatmap averaged over
    each cell of the grid and scaled to sum to 1, which restores the mass that
    an augmentation pushed out of the image. The divergence puts the gaze first,
    as the saliency KL metric does (Bylinskii et al., TPAMI 2019).

    Args:
        maps: Class activation maps, with shape (batch, diseases, cells, cells).
        heatmaps: Gaze heatmaps whose side is a multiple of cells, with shape
                  (batch, size, size); all zeros for an image without gaze.

    Returns:
        The mean divergence over the images with gaze; zero when there is none.
    """

    attention = torch.log_softmax(maps.mean(dim = 1).flatten(1), dim = 1)
    gaze = torch.nn.functional.normalize(torch.nn.functional.adaptive_avg_pool2d(heatmaps, maps.shape[-1]).flatten(1), p = 1, dim = 1)

    return torch.nn.functional.kl_div(attention, gaze, reduction = 'sum') / (gaze.sum(dim = 1) > 0).sum().clamp(min = 1)
