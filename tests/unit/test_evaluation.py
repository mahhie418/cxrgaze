import numpy
import numpy.typing
import pytest

import cxrgaze.evaluation
import cxrgaze.labels

CERTAINTIES = [
    (3, ['auc', 'pa'], 3),
    (4, ['auc'], 4),
    (None, ['auc', 'pa'], 3)
]

def prior(
    value: float
) -> numpy.typing.NDArray[numpy.float64]:

    return numpy.full((4, 4), value)

def lesions() -> cxrgaze.evaluation.Lesions:

    means = {certainty: {label: prior(certainty) for label in cxrgaze.labels.DISEASES} for certainty in (3, 4)}
    frequencies = {certainty: {label: prior(certainty * 10) for label in cxrgaze.labels.DISEASES} for certainty in (3, 4)}

    return cxrgaze.evaluation.Lesions(means = means, frequencies = frequencies, alternatives = {'pa': {label: prior(1) for label in cxrgaze.labels.DISEASES}})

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
    explanations[:, 1, 1] = 1.0

    scores = cxrgaze.evaluation.measure(pairs, explanations)

    assert [list(item)[:2] for item in scores] == [['auc', 'pa'], ['auc', 'outside']]
    assert [item['hit'] for item in scores] == [1.0, 1.0]

def test_evaluation_score_means() -> None:

    pairs = [pair('Atelectasis', 3), pair('Atelectasis', 3), pair('Atelectasis', 4), pair('Pneumothorax', 3)]
    scores = [{'auc': 0.2}, {'auc': 0.4}, {'auc': 0.9}, {'auc': 0.7}]

    means = cxrgaze.evaluation.average(pairs, scores, 3)

    assert list(means) == ['Atelectasis', 'Pneumothorax']
    assert means['Atelectasis']['auc'] == pytest.approx(0.3)
    assert means['Pneumothorax']['auc'] == pytest.approx(0.7)

def test_evaluation_threshold_choice() -> None:

    pairs = [pair('Atelectasis', 3), pair('Pneumothorax', 3)]
    first = [{'iou 0.2': 0.1, 'iou 0.3': 0.5, 'iou 0.4': 0.5, 'iou 0.5': 0.0, 'iou 0.6': 0.0, 'iou 0.7': 0.0}, {'iou 0.2': 0.0, 'iou 0.3': 0.0, 'iou 0.4': 0.0, 'iou 0.5': 0.0, 'iou 0.6': 0.0, 'iou 0.7': 0.2}]
    second = [{'iou 0.2': 0.1, 'iou 0.3': 0.1, 'iou 0.4': 0.3, 'iou 0.5': 0.0, 'iou 0.6': 0.0, 'iou 0.7': 0.0}, {'iou 0.2': 0.0, 'iou 0.3': 0.0, 'iou 0.4': 0.0, 'iou 0.5': 0.0, 'iou 0.6': 0.0, 'iou 0.7': 0.0}]

    assert cxrgaze.evaluation.choose(pairs, [first, second], 3) == {'Atelectasis': 0.4, 'Pneumothorax': 0.7}
