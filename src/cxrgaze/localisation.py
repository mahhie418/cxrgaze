"""Localisation scores of explanation maps against reference masks."""

import numpy
import numpy.typing
import sklearn.metrics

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
    average over those images. Weights of zero inside the mask leave only
    the rest of the frame as negatives.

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
