# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Patient-level split of the main REFLACX phase into training, validation and test."""

import collections
import collections.abc
import typing

import numpy.random

import cxrgaze.labels
import cxrgaze.reflacx

type Split = typing.Literal['train', 'validation', 'test']

SPLITS = ('train', 'validation', 'test')

# Share of the non-test patients held out for validation, close to the 13.8 % of the non-test
# readings that the REFLACX authors held out (Bigolin Lanfredi et al. 2023).
FRACTION = 0.15

# Seed of the split, fixed so that every command sees the same partition.
SEED = 0

class SplitError(Exception):

    """Raised when MIMIC-CXR's test split would put one patient in two splits."""

def assign(
    readings: collections.abc.Iterable[cxrgaze.reflacx.Reading],
    *,
    generator: numpy.random.Generator
) -> dict[str, Split]:

    """Assigns each reading of the main phase to training, validation or test.

    Test is MIMIC-CXR's official test split. The other patients are divided by
    iterative stratification (Sechidis et al. 2011) over the primary diseases,
    so that every reading of a patient lands in the same split.

    Args:
        readings: Readings of every phase; only the main phase is split.
        generator: Source of random numbers for the patient order and for ties.

    Returns:
        The split of each reading of the main phase, by reading identifier.

    Raises:
        SplitError: A patient has readings both in and out of MIMIC-CXR's test split.
    """

    members = [reading for reading in readings if reading.phase == cxrgaze.reflacx.MAIN]
    tests = {reading.patient for reading in members if reading.partition == 'test'}
    patients = collections.defaultdict(set)

    for reading in members:

        if reading.partition != 'test': patients[reading.patient].update(label for label in cxrgaze.labels.DISEASES if (reading.certainties[label] or 0) >= cxrgaze.labels.THRESHOLD)

    if (crossings := tests & patients.keys()): raise SplitError(f'Patients both in and out of the test split: {len(crossings)}')

    folds = _stratify(patients, generator = generator)

    return {reading.reading: 'test' if reading.partition == 'test' else folds[reading.patient] for reading in members}

def readers(
    readings: collections.abc.Sequence[cxrgaze.reflacx.Reading],
    splits: collections.abc.Mapping[str, Split]
) -> list[cxrgaze.reflacx.Reading]:

    """Selects the readings of the phases that every radiologist read.

    Patients with a reading in training or validation are left out, so that the
    cross-reader evaluation scores no patient that a model learnt from. Patients
    of the test split stay.

    Args:
        readings: Readings of every phase.
        splits: Split of each reading of the main phase, as returned by assign.

    Returns:
        The readings of the other phases whose patients are in neither training nor validation.
    """

    patients = {reading.patient for reading in readings if splits.get(reading.reading) in ('train', 'validation')}

    return [reading for reading in readings if reading.phase != cxrgaze.reflacx.MAIN and reading.patient not in patients]

def _stratify(
    patients: collections.abc.Mapping[str, set[str]],
    *,
    generator: numpy.random.Generator
) -> dict[str, Split]:

    fractions: dict[Split, float] = {'train': 1 - FRACTION, 'validation': FRACTION}
    desired = {fold: fraction * len(patients) for fold, fraction in fractions.items()}
    counts = collections.Counter(label for labels in patients.values() for label in labels)
    quotas = {label: {fold: fraction * count for fold, fraction in fractions.items()} for label, count in counts.items()}
    pending = [str(patient) for patient in generator.permutation(sorted(patients))]

    folds = {}

    while pending:

        remaining = collections.Counter(label for patient in pending for label in patients[patient])
        label = min(sorted(remaining), key = remaining.__getitem__) if remaining else None

        for patient in [patient for patient in pending if label is None or label in patients[patient]]:

            scores = {fold: (quotas[label][fold] if label else 0, desired[fold], tie) for fold, tie in zip(fractions, generator.random(len(fractions)), strict = True)}
            fold = max(scores, key = scores.__getitem__)
            folds[patient] = fold
            desired[fold] -= 1

            for name in patients[patient]: quotas[name][fold] -= 1

        pending = [patient for patient in pending if patient not in folds]

    return folds
