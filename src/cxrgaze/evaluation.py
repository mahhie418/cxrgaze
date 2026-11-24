# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Images and positive pairs of an evaluation set, the lesion priors that score them, and the averages of their scores."""

import collections
import collections.abc
import dataclasses
import math

import numpy
import numpy.typing

import cxrgaze.labels
import cxrgaze.localisation
import cxrgaze.reflacx

# Chance under the pixel AUCs (cxrgaze.localisation.auc): a map that is constant over the image scores
# it under both, and a map of location alone scores it on average under the primary metric.
CHANCE = 0.5

# Categories of the result of a map on a pair, by whether its maximum lies in the mask and whether it
# scores above CHANCE under the primary metric or, with the maximum outside, under the plain AUC:
# correct; in the mask but no better than the lesion prior, a typical location that the primary
# metric discounts; covering the lesion with the maximum elsewhere; and missed.
CATEGORIES = ('correct', 'typical', 'covered', 'missed')

class EvaluationError(Exception):

    """Raised when an evaluation cannot run or be analysed: a checkpoint, the validation thresholds, the minimum detectable effect or the rows of an evaluation are missing, or a test set was evaluated before."""

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Sample:

    """One image of an evaluation set.

    Attributes:
        sample: REFLACX reading or VinDr-CXR image identifier.
        patient: Patient identifier; the image identifier for VinDr-CXR, which has none.
        labels: Whether each primary disease is present, in the order of cxrgaze.labels.DISEASES.
    """

    sample: str
    patient: str
    labels: tuple[bool, ...]

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Pair:

    """One image of an evaluation set and one primary disease present in it.

    Attributes:
        sample: Index of the image among the samples of the set.
        disease: Primary disease.
        certainty: Smallest REFLACX certainty of the label and of the mask's
                   ellipses; None for VinDr-CXR, which has no certainty.
        mask: Reference mask on the square grid.
        region: Pixels of the grid on the image (cxrgaze.geometry.region).
        priors: Lesion priors of the disease by name (see weigh).
        frequency: Pixel frequency of the disease's masks.
    """

    sample: int
    disease: str
    certainty: int | None
    mask: numpy.typing.NDArray[numpy.bool]
    region: numpy.typing.NDArray[numpy.bool]
    priors: dict[str, numpy.typing.NDArray[numpy.float64]]
    frequency: numpy.typing.NDArray[numpy.float64]

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Lesions:

    """Lesion priors of the primary diseases, drawn from the training data.

    Attributes:
        means: Mean normalised masks (cxrgaze.priors.lesion) by smallest REFLACX certainty.
        frequencies: Pixel frequencies (cxrgaze.priors.lesion without
                     normalisation) by smallest REFLACX certainty.
        alternatives: Further mean normalised masks by name, used at the
                      primary certainty only, such as one from the training
                      readings of PA images.
    """

    means: dict[int, dict[str, numpy.typing.NDArray[numpy.float64]]]
    frequencies: dict[int, dict[str, numpy.typing.NDArray[numpy.float64]]]
    alternatives: dict[str, dict[str, numpy.typing.NDArray[numpy.float64]]]

def agree(
    readings: collections.abc.Sequence[cxrgaze.reflacx.Reading],
    label: str,
    certainty: int
) -> bool:

    """Decides whether the readings of one image make it positive for a primary disease.

    The image is positive when more than half of its readings give the
    disease at least the certainty: a majority vote, as the VinDr-CXR authors
    count their training labels over three readers (Nguyen et al., Sci Data 2022).

    Args:
        readings: Readings of one image, one by each radiologist.
        label: Primary disease.
        certainty: Smallest certainty that counts.

    Returns:
        Whether the image is positive.
    """

    return sum((reading.certainties[label] or 0) >= certainty for reading in readings) * 2 > len(readings)

def weigh(
    lesions: Lesions,
    disease: str,
    certainty: int | None
) -> tuple[dict[str, numpy.typing.NDArray[numpy.float64]], numpy.typing.NDArray[numpy.float64]]:

    """Picks the lesion priors that score a pair.

    Args:
        lesions: Lesion priors of the primary diseases.
        disease: Primary disease of the pair.
        certainty: Certainty of the pair; None for VinDr-CXR, which takes the
                   priors of the primary certainty.

    Returns:
        The priors by name, auc for the mean normalised mask at the pair's
        certainty and the alternatives at the primary certainty, and the pixel
        frequency at the pair's certainty.
    """

    level = cxrgaze.labels.THRESHOLD if certainty is None else certainty
    priors = {'auc': lesions.means[level][disease]}

    if level == cxrgaze.labels.THRESHOLD: priors |= {name: prior[disease] for name, prior in lesions.alternatives.items()}

    return priors, lesions.frequencies[level][disease]

def measure(
    pairs: collections.abc.Sequence[Pair],
    explanations: numpy.typing.NDArray[numpy.floating],
    *,
    support: bool = False
) -> list[dict[str, float]]:

    """Scores one map of each pair with cxrgaze.localisation.score.

    Args:
        pairs: Pairs to score, such as a chunk that a process pool sends to a
               worker; pairs that share a disease share their priors, which then
               travel once.
        explanations: Map of each pair, with shape (pairs, size, size).
        support: Whether to add the shares of the map outside the support of
                 the pair's lesion prior, where no training mask fell and its
                 pixel frequency is zero (cxrgaze.localisation.spill).

    Returns:
        The scores of each pair.
    """

    return [cxrgaze.localisation.score(explanation, pair.mask, pair.region, pair.priors, pair.frequency) | (cxrgaze.localisation.spill(explanation, pair.frequency > 0) if support else {}) for pair, explanation in zip(pairs, explanations, strict = True)]

def cross(
    pairs: collections.abc.Sequence[Pair],
    patients: collections.abc.Sequence[str]
) -> list[numpy.typing.NDArray[numpy.float64] | None]:

    """Draws the cross-fitted lesion prior of each pair from the masks of its own set.

    The prior of a pair is the mean, over the pairs of the same disease and
    certainty from other patients, of their masks scaled to sum to 1. The
    shuffled AUC draws its negatives from the fixations on the other images
    of the same set (Bylinskii et al., TPAMI 2019); leaving out the whole
    patient also keeps out the lesions of the patient's other images, which
    tend to lie where the pair's own lesion does. A map of location alone then
    scores about 0.5 on the set as its own lesions lie, where the training
    prior promises it only for lesions that lie as the training ones do.

    Args:
        pairs: Pairs of an evaluation set.
        patients: Patient of each pair.

    Returns:
        The size by size prior of each pair, with rows first; None for a pair
        whose disease and certainty no other patient has.
    """

    keys = [(pair.disease, pair.certainty, patient) for pair, patient in zip(pairs, patients, strict = True)]

    totals = {}
    owned: dict[tuple[str, int | None, str], numpy.typing.NDArray[numpy.float64]] = {}

    for (disease, certainty, patient), pair in zip(keys, pairs, strict = True):

        share = pair.mask / pair.mask.sum()
        totals[disease, certainty] = totals.get((disease, certainty), numpy.zeros(share.shape)) + share
        owned[disease, certainty, patient] = owned.get((disease, certainty, patient), numpy.zeros(share.shape)) + share

    groups = collections.Counter(key[:2] for key in owned)

    return [(rest := numpy.maximum(totals[key[:2]] - owned[key], 0.)) / rest.sum() if groups[key[:2]] > 1 else None for key in keys]

def describe(
    mask: numpy.typing.NDArray[numpy.bool],
    region: numpy.typing.NDArray[numpy.bool],
    prior: numpy.typing.NDArray[numpy.float64],
    *,
    members: int | None = None
) -> tuple[float, float]:

    """Describes a reference mask by its size and by how typical its location is.

    The size is the share of the image region that the mask covers. The
    typicality is the mean of the disease's lesion prior inside the mask. When
    the mask is one of those the prior averages, its own share is first taken
    out, so that a training mask is described as a held-out one would be: a
    prior scores its own masks higher than new ones.

    Args:
        mask: Reference mask on the square grid.
        region: Pixels of the grid on the image (cxrgaze.geometry.region).
        prior: Mean normalised mask of the disease (cxrgaze.priors.lesion).
        members: Number of masks that the prior averages when the mask is one
                 of them; None when it is not.

    Returns:
        The size and the typicality.
    """

    if members is not None: prior = (prior * members - mask / mask.sum()) / (members - 1)

    return float(mask.sum() / region.sum()), float(prior[mask].mean())

def categorise(
    scores: collections.abc.Mapping[str, float]
) -> tuple[float, float, float, float]:

    """Shares the result of a map on a pair among CATEGORIES.

    The hit is the chance that a maximum taken at random lies in the mask
    (cxrgaze.localisation.hit), so a map with tied maxima in and out of the
    mask splits between the first two categories and the last two.

    Args:
        scores: Scores of the map on the pair (cxrgaze.localisation.score),
                with auc, plain and hit.

    Returns:
        The share of each category, in the order of CATEGORIES, summing to 1.
    """

    hit = scores['hit']
    ahead, covering = scores['auc'] > CHANCE, scores['plain'] > CHANCE

    return hit * ahead, hit * (not ahead), (1 - hit) * covering, (1 - hit) * (not covering)

def merge[Key](
    pairs: collections.abc.Sequence[Pair],
    scores: collections.abc.Mapping[Key, collections.abc.Sequence[collections.abc.Mapping[str, float]]]
) -> tuple[list[Pair], dict[Key, list[dict[str, float]]]]:

    """Averages the scores of the pairs that share an image, a disease and a certainty.

    On the multi-reader phases each radiologist who marked a disease gives a
    pair with their own mask, and the mean over them scores a map against the
    readers. On the other sets every pair stands alone and keeps its scores.

    Args:
        pairs: Pairs of the evaluation set.
        scores: Scores of each pair (see measure) for each map source.

    Returns:
        The first pair of each group, and the mean scores of each group for
        each map source, in the order of the groups' first pairs.
    """

    keys = [(pair.sample, pair.disease, pair.certainty) for pair in pairs]
    groups = [[index for index, key in enumerate(keys) if key == group] for group in dict.fromkeys(keys)]

    return [pairs[group[0]] for group in groups], {source: [{name: _mean([values[member][name] for member in group]) for name in values[group[0]]} for group in groups] for source, values in scores.items()}

def collect(
    indices: collections.abc.Sequence[int],
    scores: collections.abc.Sequence[collections.abc.Mapping[str, float]],
    count: int
) -> list[dict[str, float]]:

    """Averages the scores of several maps of each pair, such as the gaze heatmaps of the other readers of its image.

    Args:
        indices: Index of the pair of each map.
        scores: Scores of each map against its pair (see measure).
        count: Number of pairs.

    Returns:
        The mean scores of each pair, by the names that its maps have, such
        as no pa at certainty 4; every name with NaN for a pair without maps.
    """

    names = list(dict.fromkeys(name for score in scores for name in score))
    owned = {index: list(score) for index, score in zip(indices, scores, strict = True)}
    totals = numpy.bincount(indices, minlength = count)
    means = {name: numpy.divide(numpy.bincount(indices, weights = [score.get(name, math.nan) for score in scores], minlength = count), totals, out = numpy.full(count, numpy.nan), where = totals > 0) for name in names}

    return [{name: float(means[name][position]) for name in owned.get(position, names)} for position in range(count)]

def average(
    pairs: collections.abc.Sequence[Pair],
    scores: collections.abc.Sequence[collections.abc.Mapping[str, float]],
    certainty: int | None
) -> dict[str, dict[str, float]]:

    """Averages the scores of one map source over the pairs of each primary disease.

    Args:
        pairs: Pairs of the evaluation set.
        scores: Scores of each pair (see measure).
        certainty: Certainty of the pairs to average.

    Returns:
        The mean of each score by disease; a disease without pairs is left out.
    """

    groups = {label: [index for index, pair in enumerate(pairs) if pair.disease == label and pair.certainty == certainty] for label in cxrgaze.labels.DISEASES}

    return {label: {name: float(numpy.mean([scores[index][name] for index in indices])) for name in scores[indices[0]]} for label, indices in groups.items() if indices}

def choose(
    pairs: collections.abc.Sequence[Pair],
    sources: collections.abc.Iterable[collections.abc.Sequence[collections.abc.Mapping[str, float]]],
    certainty: int | None
) -> dict[str, float]:

    """Chooses the IoU threshold of each primary disease.

    As in CheXlocalize (Saporta et al., Nat Mach Intell 2022), the threshold
    is the one of cxrgaze.localisation.THRESHOLDS with the largest mean IoU
    over the pairs of the disease, here pooled over the map sources given.
    Among equal means the lowest threshold wins.

    Args:
        pairs: Pairs of the evaluation set.
        sources: Scores of each pair (see measure) for each map source.
        certainty: Certainty of the pairs to pool.

    Returns:
        The threshold by disease, for the diseases with pairs.
    """

    means = [average(pairs, source, certainty) for source in sources]
    pooled = {label: [numpy.mean([mean[label][f'iou {threshold:g}'] for mean in means]) for threshold in cxrgaze.localisation.THRESHOLDS] for label in means[0]}

    return {label: cxrgaze.localisation.THRESHOLDS[int(numpy.argmax(values))] for label, values in pooled.items()}

def _mean(
    values: collections.abc.Sequence[float]
) -> float:

    kept = [value for value in values if not math.isnan(value)]

    return float(numpy.mean(kept)) if kept else math.nan
