# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import numpy.random
import pytest

import cxrgaze.donors
import cxrgaze.labels
import cxrgaze.reflacx

def reading(
    identifier: str,
    patient: str,
    *labels: str
) -> cxrgaze.reflacx.Reading:

    certainties: dict[str, int | None] = {label: 5 if label in labels else 0 for label in cxrgaze.labels.LABELS}

    return cxrgaze.reflacx.Reading(reading = identifier, phase = 3, patient = patient, study = 's1', image = identifier, width = 1, height = 1, partition = 'train', gaze = True, certainties = certainties)

def test_donors_shuffle_permutation() -> None:

    readings = [reading(f'xxx{index}', str(index // 2)) for index in range(6)] + [reading('xxx6', '6'), reading('xxx7', '7')]
    patients = {item.reading: item.patient for item in readings}

    for seed in range(10):

        donors = cxrgaze.donors.shuffle(readings, generator = numpy.random.default_rng(seed))

        assert list(donors) == list(patients)
        assert sorted(donors.values()) == sorted(patients)
        assert all(patients[recipient] != patients[donor] for recipient, donor in donors.items())

def test_donors_shuffle_rejection() -> None:

    readings = [reading('xxx1', '1'), reading('xxx2', '1'), reading('xxx3', '2')]

    with pytest.raises(cxrgaze.donors.DonorError, match = 'more than half of the readings: 3'): cxrgaze.donors.shuffle(readings, generator = numpy.random.default_rng(0))

def test_donors_match_stratification() -> None:

    readings = [reading('xxx1', '1', 'Atelectasis'), reading('xxx2', '2', 'Atelectasis'), reading('xxx3', '3', 'Atelectasis'), reading('xxx4', '1'), reading('xxx5', '4')]
    members = {item.reading: item for item in readings}

    for seed in range(10):

        donors = cxrgaze.donors.match(readings, generator = numpy.random.default_rng(seed))

        assert sorted(donors.values()) == sorted(members)
        assert all(cxrgaze.donors.pattern(members[recipient]) == cxrgaze.donors.pattern(members[donor]) for recipient, donor in donors.items())
        assert all(members[recipient].patient != members[donor].patient for recipient, donor in donors.items())

def test_donors_match_fallback() -> None:

    readings = [reading('xxx1', '1', 'Atelectasis', 'Pleural abnormality'), reading('xxx2', '1', 'Atelectasis'), reading('xxx3', '2', 'Atelectasis'), reading('xxx4', '3')]
    assignments = [cxrgaze.donors.match(readings, generator = numpy.random.default_rng(seed)) for seed in range(20)]

    assert all(assignment['xxx1'] == 'xxx3' and assignment['xxx2'] == 'xxx3' and assignment['xxx3'] == 'xxx2' for assignment in assignments)
    assert {assignment['xxx4'] for assignment in assignments} == {'xxx2', 'xxx3'}

def test_donors_fallback_groups() -> None:

    readings = [reading('xxx1', '1', 'Atelectasis', 'Pleural abnormality'), reading('xxx2', '1', 'Atelectasis'), reading('xxx3', '2', 'Atelectasis'), reading('xxx4', '3'), reading('xxx5', '4', 'Pneumothorax'), reading('xxx6', '4', 'Pneumothorax'), reading('xxx7', '5', 'Pneumothorax')]

    assert cxrgaze.donors.fallbacks(readings) == {'xxx1', 'xxx4', 'xxx5', 'xxx6', 'xxx7'}

def test_donors_match_rejection() -> None:

    readings = [reading('xxx1', '1', 'Atelectasis'), reading('xxx2', '1')]

    with pytest.raises(cxrgaze.donors.DonorError, match = 'one patient: 2'): cxrgaze.donors.match(readings, generator = numpy.random.default_rng(0))
