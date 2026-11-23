# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import dataclasses

import numpy
import numpy.typing
import pytest

import cxrgaze.evaluation
import cxrgaze.labels
import cxrgaze.reflacx

CERTAINTIES = [
    (3, ['auc', 'pa'], 3),
    (4, ['auc'], 4),
    (None, ['auc', 'pa'], 3)
]

MAJORITIES = [[5, 4, 3, 0, 0], [3]]
MINORITIES = [[5, 4, 0, 0], [2, 2, 2]]

RESULTS = [
    ({'auc': 0.7, 'plain': 0.9, 'hit': 1.}, (1., 0., 0., 0.)),
    ({'auc': 0.5, 'plain': 0.9, 'hit': 1.}, (0., 1., 0., 0.)),
    ({'auc': 0.4, 'plain': 0.6, 'hit': 0.}, (0., 0., 1., 0.)),
    ({'auc': 0.6, 'plain': 0.5, 'hit': 0.}, (0., 0., 0., 1.)),
    ({'auc': 0.5, 'plain': 0.5, 'hit': 0.25}, (0., 0.25, 0., 0.75))
]

def prior(
    value: float
) -> numpy.typing.NDArray[numpy.float64]:

    return numpy.full((4, 4), value)

def lesions() -> cxrgaze.evaluation.Lesions:

    means = {certainty: {label: prior(certainty) for label in cxrgaze.labels.DISEASES} for certainty in (3, 4)}
    frequencies = {certainty: {label: prior(certainty * 10) for label in cxrgaze.labels.DISEASES} for certainty in (3, 4)}

    return cxrgaze.evaluation.Lesions(means = means, frequencies = frequencies, alternatives = {'pa': {label: prior(1) for label in cxrgaze.labels.DISEASES}})

def reading(
    certainty: int
) -> cxrgaze.reflacx.Reading:

    return cxrgaze.reflacx.Reading(reading = 'xxx', phase = 1, patient = 'xxx', study = 'sxxx', image = 'xxx', width = 4, height = 4, partition = 'train', gaze = True, certainties = {'Atelectasis': certainty})

def pair(
    disease: str,
    certainty: int | None
) -> cxrgaze.evaluation.Pair:

    mask = numpy.zeros((4, 4), dtype = numpy.bool)
    mask[1, 1] = True
    priors, frequency = cxrgaze.evaluation.weigh(lesions(), disease, certainty)

    return cxrgaze.evaluation.Pair(sample = 0, disease = disease, certainty = certainty, mask = mask, region = numpy.ones((4, 4), dtype = numpy.bool), priors = priors, frequency = frequency)

@pytest.mark.parametrize(('certainty', 'names', 'level'), CERTAINTIES)
def test_evaluation_prior_choice(
    certainty: int | None,
    names: list[str],
    level: int
) -> None:

    priors, frequency = cxrgaze.evaluation.weigh(lesions(), 'Atelectasis', certainty)

    assert list(priors) == names
    assert priors['auc'][0, 0] == level
    assert frequency[0, 0] == level * 10

def test_evaluation_map_scores() -> None:

    pairs = [pair('Atelectasis', 3), pair('Pneumothorax', 4)]
    explanations = numpy.zeros((2, 4, 4))
    explanations[:, 1, 1] = 1.

    scores = cxrgaze.evaluation.measure(pairs, explanations)

    assert [list(score)[:2] for score in scores] == [['auc', 'pa'], ['auc', 'outside']]
    assert [score['hit'] for score in scores] == [1., 1.]

def test_evaluation_support_shares() -> None:

    frequency = numpy.ones((4, 4))
    frequency[1, 1] = 0.

    pairs = [dataclasses.replace(pair('Atelectasis', 3), frequency = frequency)]

    explanations = numpy.zeros((1, 4, 4))
    explanations[:, 1, 1] = 1.

    scores = cxrgaze.evaluation.measure(pairs, explanations, support = True)

    assert 'mass' not in cxrgaze.evaluation.measure(pairs, explanations)[0]
    assert (scores[0]['mass'], scores[0]['peak']) == (1., 1.)

def test_evaluation_score_means() -> None:

    pairs = [pair('Atelectasis', 3), pair('Atelectasis', 3), pair('Atelectasis', 4), pair('Pneumothorax', 3)]
    scores = [{'auc': 0.2}, {'auc': 0.4}, {'auc': 0.9}, {'auc': 0.7}]

    means = cxrgaze.evaluation.average(pairs, scores, 3)

    assert list(means) == ['Atelectasis', 'Pneumothorax']
    assert means['Atelectasis']['auc'] == pytest.approx(0.3)
    assert means['Pneumothorax']['auc'] == pytest.approx(0.7)

def test_evaluation_threshold_choice() -> None:

    pairs = [pair('Atelectasis', 3), pair('Pneumothorax', 3)]
    first = [{'iou 0.2': 0.1, 'iou 0.3': 0.5, 'iou 0.4': 0.5, 'iou 0.5': 0., 'iou 0.6': 0., 'iou 0.7': 0., 'iou 0.8': 0.}, {'iou 0.2': 0., 'iou 0.3': 0., 'iou 0.4': 0., 'iou 0.5': 0., 'iou 0.6': 0., 'iou 0.7': 0., 'iou 0.8': 0.2}]
    second = [{'iou 0.2': 0.1, 'iou 0.3': 0.1, 'iou 0.4': 0.3, 'iou 0.5': 0., 'iou 0.6': 0., 'iou 0.7': 0., 'iou 0.8': 0.}, {'iou 0.2': 0., 'iou 0.3': 0., 'iou 0.4': 0., 'iou 0.5': 0., 'iou 0.6': 0., 'iou 0.7': 0., 'iou 0.8': 0.}]

    assert cxrgaze.evaluation.choose(pairs, [first, second], 3) == {'Atelectasis': 0.4, 'Pneumothorax': 0.8}

@pytest.mark.parametrize('certainties', MAJORITIES)
def test_evaluation_reader_majority(
    certainties: list[int]
) -> None:

    assert cxrgaze.evaluation.agree([reading(certainty) for certainty in certainties], 'Atelectasis', 3)

@pytest.mark.parametrize('certainties', MINORITIES)
def test_evaluation_reader_minority(
    certainties: list[int]
) -> None:

    assert not cxrgaze.evaluation.agree([reading(certainty) for certainty in certainties], 'Atelectasis', 3)

def test_evaluation_pair_merging() -> None:

    pairs = [pair('Atelectasis', 3), pair('Atelectasis', 3), pair('Atelectasis', 4), pair('Pneumothorax', 3)]
    scores = {('paired', 1, 'model'): [{'auc': 0.2}, {'auc': 0.6}, {'auc': 0.9}, {'auc': 0.7}], ('centre', None, None): [{'auc': 0.5}, {'auc': 0.3}, {'auc': 0.1}, {'auc': 0.}]}

    merged, means = cxrgaze.evaluation.merge(pairs, scores)

    assert [(item.disease, item.certainty) for item in merged] == [('Atelectasis', 3), ('Atelectasis', 4), ('Pneumothorax', 3)]
    assert [mean['auc'] for mean in means['paired', 1, 'model']] == pytest.approx([0.4, 0.9, 0.7])
    assert [mean['auc'] for mean in means['centre', None, None]] == pytest.approx([0.4, 0.1, 0.])

def test_evaluation_merging_gaps() -> None:

    merged, means = cxrgaze.evaluation.merge([pair('Atelectasis', 3), pair('Atelectasis', 3), pair('Pneumothorax', 3)], {('human', None, None): [{'auc': 0.6}, {'auc': numpy.nan}, {'auc': numpy.nan}]})

    assert len(merged) == 2
    assert means['human', None, None][0]['auc'] == pytest.approx(0.6)
    assert numpy.isnan(means['human', None, None][1]['auc'])

def test_evaluation_map_collection() -> None:

    means = cxrgaze.evaluation.collect([0, 0, 2], [{'auc': 0.2, 'pa': 1.}, {'auc': 0.4, 'pa': 0.}, {'auc': 0.9}], 3)

    assert means[0] == pytest.approx({'auc': 0.3, 'pa': 0.5})
    assert means[2] == pytest.approx({'auc': 0.9})
    assert numpy.isnan(list(means[1].values())).all()

def test_evaluation_prior_crossing() -> None:

    masks = [numpy.zeros((4, 4), dtype = numpy.bool) for _ in range(4)]
    masks[0][0, 0] = True
    masks[1][1, 0:2] = True
    masks[2][3, :] = True
    masks[3][2, 2] = True

    pairs = [dataclasses.replace(pair(disease, 3), mask = mask) for disease, mask in zip(['Atelectasis'] * 3 + ['Pneumothorax'], masks, strict = True)]
    priors = cxrgaze.evaluation.cross(pairs, ['xxx1', 'xxx1', 'xxx2', 'xxx3'])

    assert priors[0] is not None
    assert priors[2] is not None
    assert numpy.allclose(priors[0], masks[2] / 4)
    assert numpy.allclose(priors[2], (masks[0] + masks[1] / 2) / 2)
    assert priors[3] is None

def test_evaluation_mask_description() -> None:

    mask = numpy.zeros((4, 4), dtype = numpy.bool)
    mask[1, 1:3] = True

    prior = numpy.full((4, 4), 1 / 16)
    prior[1, 1:3] = 0.25

    assert cxrgaze.evaluation.describe(mask, numpy.ones((4, 4), dtype = numpy.bool), prior) == pytest.approx((0.125, 0.25))
    assert cxrgaze.evaluation.describe(mask, numpy.ones((4, 4), dtype = numpy.bool), prior, members = 2) == pytest.approx((0.125, 0.))

@pytest.mark.parametrize(('scores', 'shares'), RESULTS)
def test_evaluation_failure_categories(
    scores: dict[str, float],
    shares: tuple[float, ...]
) -> None:

    assert cxrgaze.evaluation.categorise(scores) == pytest.approx(shares)
