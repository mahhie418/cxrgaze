# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Classification scores of predicted probabilities: AUROC, operating points, Brier scores and calibration curves."""

import numpy
import numpy.typing
import sklearn.calibration
import sklearn.metrics

# Bins of a calibration curve: deciles of the predicted risk, the grouping of the
# Hosmer-Lemeshow statistic (Hosmer and Lemeshow, Applied Logistic Regression).
BINS = 10

def auroc(
    labels: numpy.typing.NDArray[numpy.bool],
    scores: numpy.typing.NDArray[numpy.float32],
    weights: numpy.typing.NDArray[numpy.int64] | None = None
) -> tuple[float, ...]:

    """Computes the AUROC of each primary disease.

    Args:
        labels: Whether each image is positive for each primary disease,
                with shape (count, diseases).
        scores: Score of each image for each primary disease, with the same shape.
        weights: How often each image counts, such as a bootstrap replicate
                 draws it; None counts every image once.

    Returns:
        The AUROC of each primary disease, from scikit-learn's roc_auc_score;
        NaN for a disease without both positives and negatives.
    """

    return tuple(float(sklearn.metrics.roc_auc_score(labels[:, column], scores[:, column], sample_weight = weights)) for column in range(scores.shape[1]))

def youden(
    labels: numpy.typing.NDArray[numpy.bool],
    scores: numpy.typing.NDArray[numpy.float32]
) -> tuple[float, ...]:

    """Chooses the operating point of each primary disease.

    The threshold of a disease maximises Youden's J, the sensitivity plus the
    specificity minus 1 (Youden, Cancer 1950), over the thresholds of
    scikit-learn's roc_curve, where a score at or above the threshold counts
    as positive. Among equal maxima the highest threshold wins.

    Args:
        labels: Whether each image is positive for each primary disease,
                with shape (count, diseases).
        scores: Probability of each image for each primary disease, with the same shape.

    Returns:
        The threshold of each primary disease.
    """

    thresholds = []

    for column in range(scores.shape[1]):

        fallout, sensitivity, cuts = sklearn.metrics.roc_curve(labels[:, column], scores[:, column])

        thresholds.append(float(cuts[numpy.argmax(sensitivity - fallout)]))

    return tuple(thresholds)

def rates(
    labels: numpy.typing.NDArray[numpy.bool],
    scores: numpy.typing.NDArray[numpy.float32],
    thresholds: tuple[float, ...]
) -> tuple[tuple[float, float], ...]:

    """Computes the sensitivity and the specificity of each primary disease at its threshold.

    A score at or above the threshold counts as positive, as in youden.

    Args:
        labels: Whether each image is positive for each primary disease,
                with shape (count, diseases).
        scores: Probability of each image for each primary disease, with the same shape.
        thresholds: Threshold of each primary disease, such as youden chose on validation.

    Returns:
        The sensitivity and the specificity of each primary disease, from
        scikit-learn's recall_score; NaN where the disease has no positives or
        no negatives.
    """

    predictions = scores >= numpy.array(thresholds)

    return tuple((float(sklearn.metrics.recall_score(labels[:, column], predictions[:, column], zero_division = numpy.nan)), float(sklearn.metrics.recall_score(labels[:, column], predictions[:, column], pos_label = False, zero_division = numpy.nan))) for column in range(scores.shape[1]))  # pyright: ignore[reportArgumentType]

def brier(
    labels: numpy.typing.NDArray[numpy.bool],
    scores: numpy.typing.NDArray[numpy.float32]
) -> tuple[float, ...]:

    """Computes the Brier score of each primary disease.

    Args:
        labels: Whether each image is positive for each primary disease,
                with shape (count, diseases).
        scores: Probability of each image for each primary disease, with the same shape.

    Returns:
        The mean squared difference between the probability and the label of
        each primary disease, from scikit-learn's brier_score_loss.
    """

    return tuple(float(sklearn.metrics.brier_score_loss(labels[:, column], scores[:, column])) for column in range(scores.shape[1]))

def calibration(
    labels: numpy.typing.NDArray[numpy.bool],
    scores: numpy.typing.NDArray[numpy.float32]
) -> tuple[tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]], ...]:

    """Computes the calibration curve of each primary disease.

    The images are grouped into BINS bins at the quantiles of their
    probabilities, by scikit-learn's calibration_curve; a bin that ties leave
    empty is dropped.

    Args:
        labels: Whether each image is positive for each primary disease,
                with shape (count, diseases).
        scores: Probability of each image for each primary disease, with the same shape.

    Returns:
        For each primary disease, the mean probability and the share of
        positives in each bin, in increasing order of probability.
    """

    curves = []

    for column in range(scores.shape[1]):

        observed, predicted = sklearn.calibration.calibration_curve(labels[:, column], scores[:, column], n_bins = BINS, strategy = 'quantile')

        curves.append((numpy.asarray(predicted, dtype = numpy.float64), numpy.asarray(observed, dtype = numpy.float64)))

    return tuple(curves)
