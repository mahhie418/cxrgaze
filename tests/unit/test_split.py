# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import collections

import numpy.random
import pytest

import cxrgaze.labels
import cxrgaze.reflacx
import cxrgaze.split

def reading(
    identifier: str,
    patient: str,
    partition: str,
    *labels: str,
    phase: int = 3
) -> cxrgaze.reflacx.Reading:

    certainties: dict[str, int | None] = {label: 5 if label in labels else 0 for label in cxrgaze.labels.LABELS}

    return cxrgaze.reflacx.Reading(reading = identifier, phase = phase, patient = patient, study = 's1', image = identifier, width = 1, height = 1, partition = partition, gaze = True, certainties = certainties)

def test_split_test_keeping() -> None:

    readings = [reading('xxx1', '1', 'test'), reading('xxx2', '2', 'train'), reading('xxx3', '3', 'validate')]
    splits = cxrgaze.split.assign(readings, generator = numpy.random.default_rng(0))

    assert splits['xxx1'] == 'test'
    assert {splits['xxx2'], splits['xxx3']} <= {'train', 'validation'}

def test_split_patient_grouping() -> None:

    readings = [reading(f'xxx{index}', str(index // 2), 'train', 'Atelectasis' if index % 3 else 'Pneumothorax') for index in range(60)]
    splits = cxrgaze.split.assign(readings, generator = numpy.random.default_rng(0))
    patients = collections.defaultdict(set)

    for item in readings: patients[item.patient].add(splits[item.reading])

    assert all(len(names) == 1 for names in patients.values())

def test_split_validation_fraction() -> None:

    readings = [reading(f'xxx{index}', str(index), 'train') for index in range(100)]
    splits = cxrgaze.split.assign(readings, generator = numpy.random.default_rng(0))

    assert collections.Counter(splits.values()) == {'train': 85, 'validation': 15}

def test_split_label_balance() -> None:

    readings = [reading(f'xxx{index}', str(index), 'train', *(['Pneumothorax'] if index < 40 else [])) for index in range(100)]
    splits = cxrgaze.split.assign(readings, generator = numpy.random.default_rng(0))

    assert sum(splits[f'xxx{index}'] == 'validation' for index in range(40)) == 6
    assert sum(splits[f'xxx{index}'] == 'validation' for index in range(40, 100)) == 9

def test_split_phase_exclusion() -> None:

    readings = [reading('xxx1', '1', 'train', phase = 1), reading('xxx2', '2', 'train')]

    assert list(cxrgaze.split.assign(readings, generator = numpy.random.default_rng(0))) == ['xxx2']

def test_split_reader_exclusion() -> None:

    readings = [reading('xxx1', '1', 'train'), reading('xxx2', '2', 'test'), reading('xxx3', '1', 'train', phase = 1), reading('xxx4', '2', 'test', phase = 2), reading('xxx5', '3', 'train', phase = 1)]
    splits = cxrgaze.split.assign(readings, generator = numpy.random.default_rng(0))

    assert [item.reading for item in cxrgaze.split.readers(readings, splits)] == ['xxx4', 'xxx5']

def test_split_seed_reproduction() -> None:

    readings = [reading(f'xxx{index}', str(index), 'train', 'Atelectasis' if index % 4 else 'Consolidation') for index in range(50)]

    splits = cxrgaze.split.assign(readings, generator = numpy.random.default_rng(7))
    repetition = cxrgaze.split.assign(readings, generator = numpy.random.default_rng(7))

    assert splits == repetition

def test_split_patient_crossing() -> None:

    readings = [reading('xxx1', '1', 'test'), reading('xxx2', '1', 'train')]

    with pytest.raises(cxrgaze.split.SplitError, match = 'both in and out of the test split: 1'): cxrgaze.split.assign(readings, generator = numpy.random.default_rng(0))
