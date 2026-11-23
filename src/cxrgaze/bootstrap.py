# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Paired two-way bootstrap over patients and seeds: the draws, the scores under them, and their summaries."""

import collections.abc
import dataclasses
import math
import statistics

import numpy
import numpy.random
import numpy.typing

import cxrgaze.classification
import cxrgaze.labels

# Replicates of each bootstrap, ten times the 1,000 that Efron and Tibshirani ask at least for
# percentile intervals (An Introduction to the Bootstrap, 1993).
REPLICATES = 10000

# Coverage of the percentile intervals: two-sided, at the usual significance level of 0.05.
COVERAGE = 0.95

# Power at which a test set finds a contrast of its minimum detectable effect: the conventional
# 80 % (Cohen, Statistical Power Analysis for the Behavioral Sciences, 1988).
POWER = 0.8

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Draws:

    """Replicates of a two-way bootstrap.

    Attributes:
        patients: How often each patient enters each replicate, with shape (replicates, patients).
        seeds: How often each seed enters each replicate, with shape (replicates, seeds).
    """

    patients: numpy.typing.NDArray[numpy.int64]
    seeds: numpy.typing.NDArray[numpy.int64]

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Replicates:

    """Score of each primary disease for one map source, averaged over its seeds.

    Attributes:
        estimate: On the evaluation set itself, with shape (1, diseases).
        both: In each replicate with patients and seeds drawn, with shape (replicates, diseases).
        patients: In each replicate with patients drawn and every seed once.
        seeds: In each replicate with seeds drawn and every patient once.
    """

    estimate: numpy.typing.NDArray[numpy.float64]
    both: numpy.typing.NDArray[numpy.float64]
    patients: numpy.typing.NDArray[numpy.float64]
    seeds: numpy.typing.NDArray[numpy.float64]

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Summary:

    """Estimate of a mean or a contrast over some primary diseases, with its uncertainty.

    Attributes:
        estimate: Value on the evaluation set itself.
        lower: Lower limit of the percentile interval at COVERAGE.
        upper: Upper limit of the percentile interval at COVERAGE.
        error: Standard error over the replicates with patients and seeds drawn.
        patients: Standard error with only patients drawn.
        seeds: Standard error with only seeds drawn.
    """

    estimate: float
    lower: float
    upper: float
    error: float
    patients: float
    seeds: float

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Detection:

    """Minimum detectable effect of a contrast on a test set.

    Attributes:
        effect: Smallest true contrast that a two-sided test at the level of
                COVERAGE finds with probability POWER.
        error: Standard error that the contrast is expected to have on the test set.
        patients: Its part from the patients, scaled from validation.
        seeds: Its part from the training seeds, as on validation.
    """

    effect: float
    error: float
    patients: float
    seeds: float

def draw(
    patients: int,
    seeds: int,
    replicates: int,
    *,
    generator: numpy.random.Generator
) -> Draws:

    """Draws patients and seeds with replacement, independently of each other.

    Each replicate takes as many patients and as many seeds as there are, as
    the pigeonhole bootstrap resamples the rows and the columns of a data
    array (Owen, Ann Appl Stat 2007; Owen and Eckles, Ann Appl Stat 2012), so
    that the variation between patients and that between training seeds both
    enter. All the images of a patient go together. Every map source scored on
    the same draws keeps its contrasts paired.

    Args:
        patients: Number of patients of the evaluation set; the images for VinDr-CXR, which has no patient identifier.
        seeds: Number of training seeds of each arm.
        replicates: Number of replicates, such as REPLICATES.
        generator: Source of randomness.

    Returns:
        The draws.
    """

    return Draws(patients = generator.multinomial(patients, numpy.full(patients, 1 / patients), size = replicates), seeds = generator.multinomial(seeds, numpy.full(seeds, 1 / seeds), size = replicates))

def mean(
    scores: numpy.typing.NDArray[numpy.floating],
    diseases: numpy.typing.NDArray[numpy.intp],
    weights: numpy.typing.NDArray[numpy.int64]
) -> numpy.typing.NDArray[numpy.float64]:

    """Averages the localisation scores of a map source over the pairs of each primary disease.

    Args:
        scores: Score of each pair of an image and a primary disease under each
                seed, with shape (seeds, pairs); one row for a static map.
        diseases: Index of each pair's disease in cxrgaze.labels.DISEASES.
        weights: How often each pair enters each replicate, the draw of its
                 patient, with shape (replicates, pairs); a row of ones for the
                 evaluation set itself.

    Returns:
        The mean of each disease under each seed in each replicate, with shape
        (replicates, seeds, diseases); NaN for a disease whose pairs a
        replicate leaves out. A pair without a score (NaN), such as the human
        reference of a reader whose image has no other reading with gaze, is
        left out of the mean.
    """

    present = ~numpy.isnan(scores)
    members = numpy.eye(len(cxrgaze.labels.DISEASES))[diseases]
    products = (numpy.where(present, scores, 0.).T[:, :, numpy.newaxis] * members[:, numpy.newaxis, :]).reshape(len(diseases), -1)
    counts = (present.T[:, :, numpy.newaxis] * members[:, numpy.newaxis, :]).reshape(len(diseases), -1)
    sums = (weights @ products).reshape(len(weights), len(scores), len(cxrgaze.labels.DISEASES))
    totals = (weights @ counts).reshape(len(weights), len(scores), len(cxrgaze.labels.DISEASES))

    return numpy.divide(sums, totals, out = numpy.full(sums.shape, numpy.nan), where = totals > 0)

def auroc(
    labels: numpy.typing.NDArray[numpy.bool],
    scores: numpy.typing.NDArray[numpy.float32],
    weights: numpy.typing.NDArray[numpy.int64]
) -> numpy.typing.NDArray[numpy.float64]:

    """Computes the AUROC of each primary disease under each seed of an arm, with cxrgaze.classification.auroc.

    Args:
        labels: Whether each image is positive for each primary disease, with shape (images, diseases).
        scores: Probability of each image for each primary disease under each seed, with shape (seeds, images, diseases).
        weights: How often each image enters each replicate, the draw of its
                 patient, with shape (replicates, images); a row of ones for the
                 evaluation set itself.

    Returns:
        The AUROC of each disease under each seed in each replicate, with shape
        (replicates, seeds, diseases); NaN for a disease that a replicate leaves
        without positives or without negatives.
    """

    values = numpy.empty((len(weights), len(scores), labels.shape[1]))

    for row in range(len(weights)):

        counts = weights[row, :]
        kept = counts > 0

        for seed in range(len(scores)): values[row, seed, :] = cxrgaze.classification.auroc(labels[kept, :], scores[seed, kept, :], counts[kept])

    return values

def average(
    estimate: numpy.typing.NDArray[numpy.float64],
    replicates: numpy.typing.NDArray[numpy.float64],
    seeds: numpy.typing.NDArray[numpy.int64] | None
) -> Replicates:

    """Averages the scores of a map source over its seeds, as each kind of replicate draws them.

    Args:
        estimate: Score of each disease under each seed on the evaluation set
                  itself, from mean or auroc with a row of ones, with shape (1, seeds, diseases).
        replicates: The same under the drawn patients, with shape (replicates, seeds, diseases).
        seeds: How often each seed enters each replicate (Draws.seeds); None
               for a static map, whose one row does not vary between seeds.

    Returns:
        The averages.
    """

    if seeds is None: return Replicates(estimate = estimate[:, 0, :], both = replicates[:, 0, :], patients = replicates[:, 0, :], seeds = numpy.repeat(estimate[:, 0, :], len(replicates), axis = 0))

    return Replicates(estimate = estimate.mean(axis = 1), both = _combine(replicates, seeds), patients = replicates.mean(axis = 1), seeds = _combine(estimate, seeds))

def difference(
    first: Replicates,
    second: Replicates
) -> Replicates:

    """Subtracts the averages of one map source from those of another, replicate by replicate.

    Both must come from the same draws, so that the contrast stays paired.

    Args:
        first: Averages of the source the contrast credits.
        second: Averages of the source it is compared with.

    Returns:
        The contrast of each disease in each replicate.
    """

    return Replicates(estimate = first.estimate - second.estimate, both = first.both - second.both, patients = first.patients - second.patients, seeds = first.seeds - second.seeds)

def judge(
    summary: Summary,
    effect: float
) -> str:

    """Judges a contrast by where its interval lies against zero and the minimum detectable effect.

    Args:
        summary: Summary of the contrast on a test set.
        effect: Minimum detectable effect of the contrast on that set (see detect).

    Returns:
        'above the minimum detectable effect' when the lower limit exceeds the
        effect; 'detected, size unresolved' when the lower limit exceeds zero
        and the interval holds the effect; 'detected, below the minimum
        detectable effect' when the lower limit exceeds zero and the upper
        limit is below the effect; 'harm' when the upper limit is below zero;
        'no effect as large as the minimum detectable effect' when the
        interval holds zero and its upper limit is below the effect; and
        'inconclusive' otherwise.
    """

    if summary.lower > effect: return 'above the minimum detectable effect'
    if summary.lower > 0: return 'detected, size unresolved' if summary.upper >= effect else 'detected, below the minimum detectable effect'
    if summary.upper < 0: return 'harm'
    if summary.upper < effect: return 'no effect as large as the minimum detectable effect'

    return 'inconclusive'

def summarise(
    replicates: Replicates,
    columns: collections.abc.Sequence[int]
) -> Summary:

    """Summarises the mean over some primary diseases of a map source's averages, or of a contrast.

    A disease without pairs in a replicate drops out of that replicate's mean,
    and a replicate without pairs of any of the diseases drops out of the
    summary. Without any replicate left, as for a small subgroup or a disease
    that lacks positives or negatives, the summary is NaN throughout.

    Args:
        replicates: Averages of a map source, or a difference of two.
        columns: Indices of the diseases in cxrgaze.labels.DISEASES.

    Returns:
        The summary.
    """

    both = _macro(replicates.both, columns)

    if not both.size: return Summary(estimate = math.nan, lower = math.nan, upper = math.nan, error = math.nan, patients = math.nan, seeds = math.nan)

    limits = numpy.percentile(both, ((1 - COVERAGE) * 50, (1 + COVERAGE) * 50))

    return Summary(estimate = float(_macro(replicates.estimate, columns)[0]), lower = float(limits[0]), upper = float(limits[1]), error = float(numpy.std(both, ddof = 1)), patients = float(numpy.std(_macro(replicates.patients, columns), ddof = 1)), seeds = float(numpy.std(_macro(replicates.seeds, columns), ddof = 1)))

def detect(
    replicates: Replicates,
    columns: collections.abc.Sequence[int],
    scales: collections.abc.Sequence[float]
) -> Detection:

    """Computes the minimum detectable effect of a contrast on a test set from its validation replicates.

    The effect is the standard error times the sum of the standard normal
    quantiles at 1 - (1 - COVERAGE) / 2 and at POWER, about 2.8 (Bloom,
    Evaluation Review 1995). The part of the error from the patients comes
    from the replicates with only patients drawn: each disease's deviations
    are scaled by the square root of its pairs on validation over those on
    the test set, since the standard error of a mean falls with the square
    root of its count, before the mean over the diseases. The part from the
    seeds stays as on validation, since the test set is scored with the same
    seeds. Replicates without pairs of one of the diseases are left out.

    Args:
        replicates: Validation averages of the contrast (see difference).
        columns: Indices in cxrgaze.labels.DISEASES of the diseases that both sets have pairs of.
        scales: Square root of the validation pairs over the test pairs of each of those diseases.

    Returns:
        The minimum detectable effect.
    """

    selected = replicates.patients[:, list(columns)]
    kept = selected[~numpy.isnan(selected).any(axis = 1)]
    patients = float(numpy.std(((kept - kept.mean(axis = 0)) * numpy.array(scales)).mean(axis = 1), ddof = 1))

    seeds = float(numpy.std(_macro(replicates.seeds, columns), ddof = 1))
    error = math.hypot(patients, seeds)
    normal = statistics.NormalDist()

    return Detection(effect = (normal.inv_cdf(1 - (1 - COVERAGE) / 2) + normal.inv_cdf(POWER)) * error, error = error, patients = patients, seeds = seeds)

def _combine(
    values: numpy.typing.NDArray[numpy.float64],
    seeds: numpy.typing.NDArray[numpy.int64]
) -> numpy.typing.NDArray[numpy.float64]:

    return (values * seeds[:, :, numpy.newaxis]).sum(axis = 1) / seeds.sum(axis = 1)[:, numpy.newaxis]

def _macro(
    values: numpy.typing.NDArray[numpy.float64],
    columns: collections.abc.Sequence[int]
) -> numpy.typing.NDArray[numpy.float64]:

    selected = values[:, list(columns)]

    return numpy.nanmean(selected[~numpy.isnan(selected).all(axis = 1)], axis = 1)
