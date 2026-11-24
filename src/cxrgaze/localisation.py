# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Localisation scores of explanation maps against reference masks."""

import collections.abc

import numpy
import numpy.typing
import sklearn.metrics

# Thresholds of the min-max scaled map among which CheXlocalize chooses, per disease on
# validation, the one with the largest mean IoU (Saporta et al., Nat Mach Intell 2022;
# tune_heatmap_threshold.py). Its np.arange(0.2, .8, .1) yields 0.8 as well through
# floating-point rounding, and its docstring lists [0.2, 0.3, ... , 0.8].
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)

def auc(
    explanation: numpy.typing.NDArray[numpy.floating],
    mask: numpy.typing.NDArray[numpy.bool],
    weights: numpy.typing.NDArray[numpy.float64]
) -> float:

    """Scores an explanation map against a reference mask as a weighted pixel AUC.

    The positives are the pixels of the mask, weighted equally. The negatives
    are all pixels, each weighted by weights, so a pixel of the mask is also
    a negative wherever its weight is positive. The score is the probability
    that a positive outscores a negative, with ties counted half, which
    scikit-learn's roc_auc_score gives with sample weights.

    With a disease's lesion prior as the weights (cxrgaze.priors.lesion), the
    negatives fall where the positives of the prior's images lie, as the
    shuffled AUC draws them from other images' fixations (Bylinskii et al.,
    TPAMI 2019). A map that depends only on location then scores 0.5 on
    average over those images. Weights of one on the image region outside the
    mask, and zero elsewhere, give the plain pixel AUC.

    Args:
        explanation: Map on the square grid, with rows first.
        mask: Reference mask on the same grid, with at least one pixel.
        weights: Weight of each pixel as a negative, on the same grid,
                 with a positive sum.

    Returns:
        The score, from 0 to 1.
    """

    positives = explanation[mask]
    labels = numpy.concatenate([numpy.ones(positives.size), numpy.zeros(explanation.size)])
    scores = numpy.concatenate([positives, explanation.ravel()])
    sample = numpy.concatenate([numpy.ones(positives.size), weights.ravel()])

    return float(sklearn.metrics.roc_auc_score(labels, scores, sample_weight = sample))

def iou(
    explanation: numpy.typing.NDArray[numpy.floating],
    mask: numpy.typing.NDArray[numpy.bool],
    region: numpy.typing.NDArray[numpy.bool],
    threshold: float
) -> float:

    """Scores an explanation map against a reference mask as the IoU of the binarised map.

    As in CheXlocalize, the map is scaled to run from 0 to 1 over the image
    region, and the pixels of the region above the threshold form the
    prediction. A map that is constant over the region predicts nothing and
    scores 0.

    Args:
        explanation: Map on the square grid, with rows first.
        mask: Reference mask on the same grid, inside the region and with at least one pixel.
        region: Pixels of the grid on the image (cxrgaze.geometry.region).
        threshold: Scaled value that a predicted pixel exceeds, such as one of THRESHOLDS.

    Returns:
        The intersection over the union of the prediction and the mask, from 0 to 1.
    """

    values = explanation[region]
    low, high = float(values.min()), float(values.max())

    if high <= low: return 0.

    prediction = region & ((explanation - low) / (high - low) > threshold)

    return float((prediction & mask).sum() / (prediction | mask).sum())

def hit(
    explanation: numpy.typing.NDArray[numpy.floating],
    mask: numpy.typing.NDArray[numpy.bool],
    region: numpy.typing.NDArray[numpy.bool]
) -> float:

    """Scores whether the maximum of an explanation map lies in a reference mask.

    The maximum is taken over the image region, as the hit rate of
    CheXlocalize takes it over the image. When several pixels share it, the
    score is the share of them in the mask, the chance of a hit for one of
    them taken at random; a map that is constant over the region scores the
    mask's share of the region.

    Args:
        explanation: Map on the square grid, with rows first.
        mask: Reference mask on the same grid, inside the region.
        region: Pixels of the grid on the image (cxrgaze.geometry.region).

    Returns:
        The score, from 0 to 1; 1 or 0 when the maximum is unique.
    """

    peaks = region & (explanation >= explanation[region].max())

    return float((peaks & mask).sum() / peaks.sum())

def spill(
    explanation: numpy.typing.NDArray[numpy.floating],
    support: numpy.typing.NDArray[numpy.bool]
) -> dict[str, float]:

    """Measures how much of an explanation map lies outside a region of the grid.

    With the support of a lesion prior as the region, this is the part of the
    map that the primary metric cannot see, as it draws no negatives where
    the prior is zero (see auc). The shares are taken over the whole grid,
    padding included, as the primary metric draws its negatives. As in hit,
    tied maxima count by their share outside the region, and a map without
    mass counts as constant, its mass spread as its maxima are.

    Args:
        explanation: Map on the square grid, with rows first and no negative values.
        support: Pixels of the same grid in the region.

    Returns:
        The shares by name: mass, of the map's sum outside the region, and
        peak, of its maxima outside it, each from 0 to 1.
    """

    outside = ~support
    peaks = explanation >= explanation.max()
    total = float(explanation.sum())

    return {
        'mass': float(explanation[outside].sum()) / total if total > 0 else float(outside.mean()),
        'peak': float((peaks & outside).sum() / peaks.sum())
    }

def score(
    explanation: numpy.typing.NDArray[numpy.floating],
    mask: numpy.typing.NDArray[numpy.bool],
    region: numpy.typing.NDArray[numpy.bool],
    priors: collections.abc.Mapping[str, numpy.typing.NDArray[numpy.float64]],
    frequency: numpy.typing.NDArray[numpy.float64]
) -> dict[str, float]:

    """Scores an explanation map against a reference mask with every localisation metric.

    Args:
        explanation: Map on the square grid, with rows first.
        mask: Reference mask on the same grid, inside the region and with at least one pixel.
        region: Pixels of the grid on the image (cxrgaze.geometry.region).
        priors: Lesion priors by name, each giving a lesion-prior-weighted AUC.
        frequency: Pixel frequency of the disease's masks (cxrgaze.priors.lesion
                   without normalisation), which weights the negatives outside
                   the mask.

    Returns:
        The scores by name: the AUC with each prior, outside for the AUC with
        the frequency outside the mask, plain for the plain pixel AUC, iou and
        the threshold for the IoU at each of THRESHOLDS, and hit.
    """

    return {
        **{name: auc(explanation, mask, prior) for name, prior in priors.items()},
        'outside': auc(explanation, mask, frequency * ~mask),
        'plain': auc(explanation, mask, (region & ~mask).astype(numpy.float64)),
        **{f'iou {threshold:g}': iou(explanation, mask, region, threshold) for threshold in THRESHOLDS},
        'hit': hit(explanation, mask, region)
    }
