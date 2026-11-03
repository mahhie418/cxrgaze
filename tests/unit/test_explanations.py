import numpy
import numpy.random
import numpy.typing
import pytest
import torch

import cxrgaze.classifier
import cxrgaze.explanations
import cxrgaze.labels
import cxrgaze.training

def test_explanations_map_shape() -> None:

    torch.manual_seed(0)

    classifier = cxrgaze.classifier.Classifier(weights = None)
    images = numpy.random.default_rng(0).integers(0, 256, (3, 224, 224), dtype = numpy.uint8)

    maps = cxrgaze.explanations.draw(classifier, images)

    assert maps.shape == (3, len(cxrgaze.labels.DISEASES), 224, 224)
    assert maps.dtype == numpy.float32
    assert maps.min() >= 0

def test_explanations_batch_independence(
    monkeypatch: pytest.MonkeyPatch
) -> None:

    torch.manual_seed(0)

    classifier = cxrgaze.classifier.Classifier(weights = None)
    images = numpy.random.default_rng(0).integers(0, 256, (3, 224, 224), dtype = numpy.uint8)

    whole = cxrgaze.explanations.draw(classifier, images)

    monkeypatch.setattr(cxrgaze.training, 'BATCH', 2)

    assert numpy.allclose(cxrgaze.explanations.draw(classifier, images), whole, rtol = 1e-4, atol = 1e-4)

def test_explanations_negative_evidence() -> None:

    torch.manual_seed(0)

    classifier = cxrgaze.classifier.Classifier(weights = None)
    images = numpy.random.default_rng(0).integers(0, 256, (2, 224, 224), dtype = numpy.uint8)

    with torch.no_grad(): classifier.head.weight.fill_(-1.0)

    assert not cxrgaze.explanations.draw(classifier, images).any()
