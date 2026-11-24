# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import csv
import gzip
import os
import pathlib

import pytest

import cxrgaze.attributes
import cxrgaze.reflacx

CELLS = [
    ('metadata', 'xxx3', 'StudyDate', 'xxx'),
    ('patients', '10000003', 'gender', 'xxx'),
    ('patients', '10000003', 'anchor_age', 'xxx')
]

def locate(
    dataset: pathlib.Path,
    table: str
) -> pathlib.Path:

    return pathlib.Path(os.path.join(dataset, *(cxrgaze.attributes.METADATA if table == 'metadata' else cxrgaze.attributes.PATIENTS)))

def load(
    path: pathlib.Path
) -> list[dict[str, str]]:

    with gzip.open(path, 'rt', encoding = 'utf-8', newline = '') as stream: return list(csv.DictReader(stream))

def save(
    path: pathlib.Path,
    rows: list[dict[str, str]]
) -> None:

    with gzip.open(path, 'wt', encoding = 'utf-8', newline = '') as stream:

        writer = csv.DictWriter(stream, fieldnames = list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def test_attributes_table_reading(
    dataset: pathlib.Path
) -> None:

    readings = cxrgaze.reflacx.read(dataset)
    attributes = cxrgaze.attributes.read(dataset, readings)

    assert list(attributes) == [reading.reading for reading in readings]
    assert attributes['P100R000001'] == cxrgaze.attributes.Attributes(view = 'PA', sex = 'F', age = 30)
    assert attributes['P300R000002'] == cxrgaze.attributes.Attributes(view = 'PA', sex = 'F', age = 89)
    assert attributes['P300R000003'] == cxrgaze.attributes.Attributes(view = 'AP', sex = None, age = None)

def test_attributes_band_limits() -> None:

    ages = [18, 39, 40, 59, 60, 79, 80, 91]

    assert [cxrgaze.attributes.band(age) for age in ages] == ['<40', '<40', '40-59', '40-59', '60-79', '60-79', '80+', '80+']

def test_attributes_table_missing(
    dataset: pathlib.Path
) -> None:

    readings = cxrgaze.reflacx.read(dataset)
    locate(dataset, 'patients').unlink()

    with pytest.raises(cxrgaze.attributes.MIMICError, match = r'patients\.csv\.gz is missing'): cxrgaze.attributes.read(dataset, readings)

def test_attributes_column_missing(
    dataset: pathlib.Path
) -> None:

    readings = cxrgaze.reflacx.read(dataset)
    path = locate(dataset, 'metadata')
    save(path, [{name: value for name, value in row.items() if name != 'StudyDate'} for row in load(path)])

    with pytest.raises(cxrgaze.attributes.MIMICError, match = 'lacks columns: StudyDate'): cxrgaze.attributes.read(dataset, readings)

def test_attributes_image_missing(
    dataset: pathlib.Path
) -> None:

    readings = cxrgaze.reflacx.read(dataset)
    path = locate(dataset, 'metadata')
    save(path, [row for row in load(path) if row['dicom_id'] != 'xxx5'])

    with pytest.raises(cxrgaze.attributes.MIMICError, match = 'lacks images: 1'): cxrgaze.attributes.read(dataset, readings)

@pytest.mark.parametrize(('table', 'key', 'column', 'value'), CELLS)
def test_attributes_cell_invalid(
    table: str,
    key: str,
    column: str,
    value: str,
    dataset: pathlib.Path
) -> None:

    readings = cxrgaze.reflacx.read(dataset)
    path = locate(dataset, table)
    save(path, [{**row, column: value} if key in row.values() else row for row in load(path)])

    with pytest.raises(cxrgaze.attributes.MIMICError) as exception: cxrgaze.attributes.read(dataset, readings)

    assert str(exception.value) == f'{path.name} has rows that cannot be read: 1'
