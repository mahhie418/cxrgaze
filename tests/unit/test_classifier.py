# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import torch
import torchxrayvision

import cxrgaze.classifier
import cxrgaze.labels

def test_classifier_map_decomposition() -> None:

    classifier = cxrgaze.classifier.Classifier(weights = None).eval()
    images = torch.randn(2, 1, 224, 224, generator = torch.Generator().manual_seed(0))

    with torch.no_grad():

        logits, maps = classifier(images)

        pooled = torch.nn.functional.linear(torch.relu(classifier.features(images)).mean(dim = (2, 3)), classifier.head.weight, classifier.head.bias)

    assert logits.shape == (2, len(cxrgaze.labels.DISEASES))
    assert maps.shape == (2, len(cxrgaze.labels.DISEASES), 7, 7)
    assert torch.allclose(logits, pooled, atol = 1e-5)

def test_classifier_pretrained_head() -> None:

    torch.manual_seed(0)

    network = torchxrayvision.models.DenseNet(weights = None).eval()

    torch.manual_seed(0)

    classifier = cxrgaze.classifier.Classifier(weights = None, pretrained = True).eval()
    images = torch.randn(2, 1, 224, 224, generator = torch.Generator().manual_seed(0))
    rows = [torchxrayvision.datasets.default_pathologies.index(cxrgaze.classifier.PATHOLOGIES[label]) for label in cxrgaze.labels.DISEASES]

    with torch.no_grad():

        logits, _ = classifier(images)
        expected = network(images)[:, rows]

    assert torch.allclose(logits, expected, atol = 1e-5)

def test_classifier_operation_count() -> None:

    classifier = cxrgaze.classifier.Classifier(weights = None)

    assert cxrgaze.classifier.count(classifier) == (6953734, 2754762752)

def test_classifier_image_normalisation() -> None:

    images = torch.tensor([0, 255], dtype = torch.uint8)

    assert cxrgaze.classifier.normalise(images).tolist() == [-1024., 1024.]
