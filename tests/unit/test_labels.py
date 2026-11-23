# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import pytest

import cxrgaze.labels

CERTAINTIES = ['6', '-1', '2.5', 'xxx', '']

def test_labels_phase_reading() -> None:

    row = {**dict.fromkeys(cxrgaze.labels.LABELS, '0'), 'Atelectasis': '5.0', 'Pneumothorax': '3'}
    certainties = cxrgaze.labels.read(row, 3)

    assert list(certainties) == list(cxrgaze.labels.LABELS)
    assert certainties['Atelectasis'] == 5
    assert certainties['Pneumothorax'] == 3
    assert certainties['Enlarged hilum'] == 0

def test_labels_source_merging() -> None:

    row = {**dict.fromkeys(cxrgaze.labels.columns(1), '0'), 'Mass': '2', 'Nodule': '4', 'Pleural thickening': '3'}
    certainties = cxrgaze.labels.read(row, 1)

    assert certainties['Lung nodule or mass'] == 4
    assert certainties['Pleural abnormality'] == 3
    assert certainties['Atelectasis'] == 0
    assert certainties['Enlarged hilum'] is None

def test_labels_column_listing() -> None:

    assert cxrgaze.labels.columns(1) == ('Atelectasis', 'Consolidation', 'Enlarged cardiac silhouette', 'Mass', 'Nodule', 'Pleural effusion', 'Pleural thickening', 'Pneumothorax')
    assert cxrgaze.labels.columns(2) == cxrgaze.labels.LABELS

def test_labels_source_listing() -> None:

    assert cxrgaze.labels.sources('Lung nodule or mass', 1) == ('Mass', 'Nodule')
    assert cxrgaze.labels.sources('Enlarged hilum', 1) == ()
    assert cxrgaze.labels.sources('Lung nodule or mass', 3) == ('Lung nodule or mass',)

@pytest.mark.parametrize('certainty', CERTAINTIES)
def test_labels_certainty_invalid(
    certainty: str
) -> None:

    row = {**dict.fromkeys(cxrgaze.labels.LABELS, '0'), 'Atelectasis': certainty}

    with pytest.raises(ValueError, match = 'whole numbers from 0 to 5'): cxrgaze.labels.read(row, 3)
