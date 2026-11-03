"""Training of the classifier, with a validation score after each epoch."""

import collections.abc
import dataclasses
import math

import numpy
import numpy.typing
import sklearn.metrics
import torch
import torchvision.transforms.v2
import torchvision.tv_tensors

import cxrgaze.alignment
import cxrgaze.classifier
import cxrgaze.geometry

# The arms of the experiment: the gaze target of each training image is its own reading's gaze,
# another patient's, another patient's with the nearest pattern of diseases, the mean over
# the training readings, or none.
ARMS = ('paired', 'shuffled', 'matched', 'averaged', 'free')

# A fixed length without early stopping, as in TorchXRayVision (Cohen et al., MIDL 2022)
# and Bigolin Lanfredi et al. (Front Radiol 2023).
EPOCHS = 50

# The most common batch size among gaze-supervised chest X-ray classifiers
# (Wang et al., TMI 2022; Saab et al., MICCAI 2021).
BATCH = 32

# Learning rate of each part of the classifier: the rate at which CheXpert (Irvin et al., AAAI 2019)
# fine-tuned DenseNet-121, and the rate at which TorchXRayVision trained it from scratch.
RATES = {'features': 1e-4, 'head': 1e-3}

# PyTorch's default decoupled weight decay (Loshchilov and Hutter, ICLR 2019).
DECAY = 0.01

# The transform TorchXRayVision's chex weights were trained with (Cohen et al., MIDL 2022, train_model.py),
# which Bigolin Lanfredi et al. (Front Radiol 2023) also applied jointly to REFLACX images and gaze.
AUGMENTATION = torchvision.transforms.v2.RandomAffine(degrees = (-45, 45), translate = (0.15, 0.15), scale = (0.85, 1.15))

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Samples:

    """Images with their gaze heatmaps and labels.

    Attributes:
        images: 8-bit images after padding and resizing, with shape (count, size, size).
        heatmaps: Gaze heatmaps on the same grid that sum to 1, with shape
                  (count, size, size); all zeros for an image without gaze.
        labels: Whether each image is positive for each primary disease,
                with shape (count, diseases).
    """

    images: numpy.typing.NDArray[numpy.uint8]
    heatmaps: numpy.typing.NDArray[numpy.float32]
    labels: numpy.typing.NDArray[numpy.bool]

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Epoch:

    """Summary of one epoch.

    Attributes:
        classification: Mean classification loss over the training batches.
        alignment: Mean gaze alignment loss over the training batches.
        aurocs: Validation AUROC of each primary disease.
        best: Whether the epoch has the best validation macro AUROC so far.
    """

    classification: float
    alignment: float
    aurocs: tuple[float, ...]
    best: bool

def train(
    classifier: cxrgaze.classifier.Classifier,
    training: Samples,
    validation: Samples,
    *,
    weight: float
) -> collections.abc.Iterator[Epoch]:

    """Trains the classifier, scoring it on the validation samples after each epoch.

    The loss is the weighted binary cross-entropy, with each disease's positives
    weighted by its ratio of negatives to positives in the training samples,
    plus the weight times the gaze alignment loss. Each training image and its
    heatmap get the same random affine transform. The order of the samples
    and the transforms come from PyTorch's global generator, which the caller seeds.

    Args:
        classifier: Classifier to train in place, on the device to train on.
        training: Training samples.
        validation: Validation samples.
        weight: Weight of the gaze alignment loss; 0 trains without gaze.

    Yields:
        The summary of each epoch. The classifier holds that epoch's weights
        until the next one starts, so the caller can save the best.
    """

    device = next(classifier.parameters()).device

    positives = training.labels.sum(axis = 0)
    ratios = torch.as_tensor((len(training.labels) - positives) / positives, dtype = torch.float32, device = device)
    groups = [{'params': classifier.features.parameters(), 'lr': RATES['features']}, {'params': classifier.head.parameters(), 'lr': RATES['head']}]

    optimiser = torch.optim.AdamW(groups, weight_decay = DECAY)
    best = -math.inf

    for _ in range(EPOCHS):

        classifier.train()

        totals = numpy.zeros(2)
        order = torch.randperm(len(training.labels)).numpy()
        batches = [order[start:start + BATCH] for start in range(0, len(order), BATCH)]

        for indices in batches:

            pairs = [AUGMENTATION(torchvision.tv_tensors.Image(torch.from_numpy(training.images[index])), torchvision.tv_tensors.Image(torch.from_numpy(training.heatmaps[index]))) for index in indices]
            images = torch.stack([image for image, _ in pairs]).to(device)
            heatmaps = torch.cat([heatmap for _, heatmap in pairs]).to(device)

            logits, maps = classifier(cxrgaze.classifier.normalise(images))
            classification = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.from_numpy(training.labels[indices]).to(device, dtype = torch.float32), pos_weight = ratios)
            alignment = cxrgaze.alignment.loss(maps, heatmaps)
            loss = classification + weight * alignment

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

            totals += [classification.item(), alignment.item()]

        aurocs = auroc(validation.labels, predict(classifier, validation.images))
        macro = float(numpy.mean(aurocs))

        yield Epoch(classification = totals[0] / len(batches), alignment = totals[1] / len(batches), aurocs = aurocs, best = macro > best)

        best = max(best, macro)

def predict(
    classifier: cxrgaze.classifier.Classifier,
    images: numpy.typing.NDArray[numpy.uint8]
) -> numpy.typing.NDArray[numpy.float32]:

    """Computes the probability of each primary disease in each image.

    Args:
        classifier: Classifier, on the device to run on.
        images: 8-bit images on the square grid, with shape (count, size, size).

    Returns:
        The probabilities, with shape (count, diseases), with the diseases in
        the order of cxrgaze.labels.DISEASES.
    """

    device = next(classifier.parameters()).device

    classifier.eval()

    with torch.no_grad():

        scores = [torch.sigmoid(classifier(cxrgaze.classifier.normalise(torch.from_numpy(images[start:start + BATCH]).unsqueeze(1).to(device)))[0]).cpu().numpy() for start in range(0, len(images), BATCH)]

    return numpy.concatenate(scores)

def auroc(
    labels: numpy.typing.NDArray[numpy.bool],
    scores: numpy.typing.NDArray[numpy.float32]
) -> tuple[float, ...]:

    """Computes the AUROC of each primary disease.

    Args:
        labels: Whether each image is positive for each primary disease,
                with shape (count, diseases).
        scores: Score of each image for each primary disease, with the same shape.

    Returns:
        The AUROC of each primary disease, from scikit-learn's roc_auc_score;
        NaN for a disease without both positives and negatives.
    """

    return tuple(float(sklearn.metrics.roc_auc_score(labels[:, column], scores[:, column])) for column in range(scores.shape[1]))

def push(
    count: int,
    *,
    size: int = cxrgaze.geometry.SIZE
) -> numpy.typing.NDArray[numpy.bool]:

    """Marks the grid pixels that draws of the augmentation push out of the frame.

    Each draw of AUGMENTATION moves the centre of every grid pixel as it moves
    key points, and a pixel leaves the frame, with the image and the heatmap
    there, when its centre lands off the grid. The draws come from PyTorch's
    global generator, which the caller seeds.

    Args:
        count: Number of draws.
        size: Side of the grid in pixels.

    Returns:
        Whether each pixel leaves the frame in each draw, with shape (count, size, size).
    """

    centres = torch.arange(size, dtype = torch.float64) + 0.5
    rows, columns = torch.meshgrid(centres, centres, indexing = 'ij')
    points = torchvision.tv_tensors.KeyPoints(torch.stack([columns, rows], dim = -1), canvas_size = (size, size))  # ty: ignore[no-matching-overload]  # pyright: ignore[reportCallIssue]
    moves = [AUGMENTATION(points) for _ in range(count)]

    return numpy.stack([((move < 0) | (move >= size)).any(dim = -1).numpy() for move in moves])
