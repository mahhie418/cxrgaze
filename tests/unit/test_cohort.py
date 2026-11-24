# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import csv
import os
import pathlib

import cxrgaze.attributes
import cxrgaze.cohort
import cxrgaze.labels
import cxrgaze.reflacx

SPLITS = {'P300R000001': 'train', 'P300R000002': 'validation', 'P300R000003': 'test'}

def test_cohort_table_writing(
    dataset: pathlib.Path,
    tmp_path: pathlib.Path
) -> None:

    readings = cxrgaze.reflacx.read(dataset)
    path = cxrgaze.cohort.save(readings, SPLITS, cxrgaze.attributes.read(dataset, readings), tmp_path)
    expected = {'reading': 'P200R000001', 'phase': '2', 'patient': '10000002', 'study': 's50000002', 'image': 'xxx2', 'width': '30', 'height': '20', 'partition': 'test', 'gaze': 'False', 'split': '', 'view': 'AP', 'sex': 'M', 'age': '59', **dict.fromkeys(cxrgaze.labels.LABELS, '0')}

    with path.open(encoding = 'utf-8', newline = '') as file: rows = list(csv.DictReader(file))

    assert path == pathlib.Path(os.path.join(tmp_path, 'reflacx.csv'))
    assert [row['reading'] for row in rows] == [reading.reading for reading in readings]
    assert rows[1] == expected
    assert rows[0]['Lung nodule or mass'] == '4'
    assert rows[0]['Enlarged hilum'] == ''
    assert [row['split'] for row in rows] == ['', '', 'train', 'validation', 'test', '', '']
    assert [(row['sex'], row['age']) for row in rows[3:]] == [('F', '89'), ('', ''), ('', ''), ('', '')]
    assert not pathlib.Path(os.path.join(tmp_path, '.reflacx.csv')).exists()

def test_cohort_table_replacement(
    dataset: pathlib.Path,
    tmp_path: pathlib.Path
) -> None:

    readings = cxrgaze.reflacx.read(dataset)
    attributes = cxrgaze.attributes.read(dataset, readings)
    cxrgaze.cohort.save(readings, SPLITS, attributes, tmp_path)

    path = cxrgaze.cohort.save(readings[:1], SPLITS, attributes, tmp_path)

    with path.open(encoding = 'utf-8', newline = '') as file: rows = list(csv.DictReader(file))

    assert [row['reading'] for row in rows] == ['P100R000001']
