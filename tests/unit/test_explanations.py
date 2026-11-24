# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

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

def test_explanations_drawing_time(
    monkeypatch: pytest.MonkeyPatch
) -> None:

    monkeypatch.setattr(cxrgaze.explanations, 'DURATION', 0.01)

    measurement = cxrgaze.explanations.clock(cxrgaze.classifier.Classifier(weights = None))

    assert measurement.median > 0
    assert measurement.number_per_run * len(measurement.times) >= 1

def test_explanations_centre_map() -> None:

    centre = cxrgaze.explanations.centre(size = 4)

    assert centre.shape == (4, 4)
    assert numpy.allclose(centre, centre[::-1, ::-1])
    assert centre[1, 1] == centre.max()
    assert centre[0, 0] == centre.min()

def test_explanations_mask_coarsening() -> None:

    masks = numpy.zeros((2, 224, 224), dtype = numpy.bool)
    masks[0, 64:96, 96:128] = True
    masks[1] = True

    coarse = cxrgaze.explanations.coarsen(masks)

    row, column = numpy.unravel_index(coarse[0].argmax(), (224, 224))

    assert coarse.shape == (2, 224, 224)
    assert 79 <= row <= 80
    assert 111 <= column <= 112
    assert not coarse[0, :32].any()
    assert numpy.allclose(coarse[1], 1.)

def test_explanations_negative_evidence() -> None:

    torch.manual_seed(0)

    classifier = cxrgaze.classifier.Classifier(weights = None)
    images = numpy.random.default_rng(0).integers(0, 256, (2, 224, 224), dtype = numpy.uint8)

    with torch.no_grad(): classifier.head.weight.fill_(-1.)

    assert not cxrgaze.explanations.draw(classifier, images).any()

def test_explanations_activation_maps() -> None:

    torch.manual_seed(0)

    classifier = cxrgaze.classifier.Classifier(weights = None)
    images = numpy.random.default_rng(0).integers(0, 256, (3, 224, 224), dtype = numpy.uint8)

    activations = cxrgaze.explanations.activate(classifier, images)

    assert activations.shape == (3, len(cxrgaze.labels.DISEASES), cxrgaze.explanations.CELLS, cxrgaze.explanations.CELLS)
    assert numpy.allclose(cxrgaze.explanations.enlarge(numpy.maximum(activations[:, 0], 0)), cxrgaze.explanations.draw(classifier, images)[:, 0], rtol = 1e-4, atol = 1e-4)

def test_explanations_attention_softmax() -> None:

    maps = numpy.array([[[[0., 2.], [4., 6.]], [[0., 0.], [0., 0.]]]], dtype = numpy.float32)
    attention = cxrgaze.explanations.attend(maps)

    assert attention.shape == (1, 2, 2)
    assert attention.ravel().tolist() == pytest.approx((numpy.exp([0., 1., 2., 3.]) / numpy.exp([0., 1., 2., 3.]).sum()).tolist())
