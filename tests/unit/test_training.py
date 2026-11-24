# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import numpy
import numpy.random
import pytest
import torch
import torchvision.transforms.v2

import cxrgaze.classifier
import cxrgaze.labels
import cxrgaze.training

def test_training_prediction_batches(
    monkeypatch: pytest.MonkeyPatch
) -> None:

    torch.manual_seed(0)

    classifier = cxrgaze.classifier.Classifier(weights = None)

    images = numpy.random.default_rng(0).integers(0, 256, (3, 224, 224), dtype = numpy.uint8)

    whole = cxrgaze.training.predict(classifier, images)

    monkeypatch.setattr(cxrgaze.training, 'BATCH', 2)

    assert whole.shape == (3, len(cxrgaze.labels.DISEASES))
    assert numpy.allclose(cxrgaze.training.predict(classifier, images), whole, rtol = 1e-4, atol = 1e-4)

def test_training_augmentation_reach(
    monkeypatch: pytest.MonkeyPatch
) -> None:

    expected = numpy.ones((3, 8, 8), dtype = numpy.bool)
    expected[:, 2:6, 2:6] = False

    monkeypatch.setattr(cxrgaze.training, 'AUGMENTATION', torchvision.transforms.v2.RandomAffine(degrees = (0, 0), scale = (2., 2.)))

    assert numpy.array_equal(cxrgaze.training.push(3, size = 8), expected)
