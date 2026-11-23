# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import csv
import os
import pathlib

import cv2
import numpy
import pytest

import cxrgaze.labels
import cxrgaze.reflacx

COLUMNS = ['split', 'Atelectasis']

CELLS = [
    ('split', 'xxx'),
    ('eye_tracking_data_discarded', 'xxx'),
    ('image_size_x', 'xxx'),
    ('image', 'xxx/xxx.dcm'),
    ('Atelectasis', '6')
]

def rewrite(
    dataset: pathlib.Path,
    column: str,
    value: str | None
) -> None:

    file = pathlib.Path(os.path.join(dataset, *cxrgaze.reflacx.ROOT, 'metadata_phase_3.csv'))

    with file.open(encoding = 'utf-8', newline = '') as stream: rows = list(csv.DictReader(stream))

    columns = [name for name in rows[0] if value is not None or name != column]
    rows[0][column] = value or ''

    with file.open('w', encoding = 'utf-8', newline = '') as stream:

        writer = csv.DictWriter(stream, fieldnames = columns, extrasaction = 'ignore')
        writer.writeheader()
        writer.writerows(rows)

def test_reflacx_metadata_reading(
    dataset: pathlib.Path
) -> None:

    readings = cxrgaze.reflacx.read(dataset)
    certainties: dict[str, int | None] = dict.fromkeys(cxrgaze.labels.LABELS, 0)
    expected = cxrgaze.reflacx.Reading(reading = 'P200R000001', phase = 2, patient = '10000002', study = 's50000002', image = 'xxx2', width = 30, height = 20, partition = 'test', gaze = False, certainties = certainties)

    assert [reading.phase for reading in readings] == [1, 2, 3, 3, 3, 3, 3]
    assert [reading.partition for reading in readings] == ['train', 'test', 'train', 'validate', 'test', 'train', 'train']
    assert [reading.gaze for reading in readings] == [True, False, True, True, True, True, True]
    assert readings[1] == expected
    assert readings[2].certainties['Atelectasis'] == 5
    assert readings[0].certainties['Lung nodule or mass'] == 4

def test_reflacx_image_location(
    dataset: pathlib.Path
) -> None:

    reading = cxrgaze.reflacx.read(dataset)[2]
    expected = pathlib.Path(os.path.join(dataset, *cxrgaze.reflacx.IMAGES, 'p10', 'p10000003', 's50000003', 'xxx3.jpg'))

    assert cxrgaze.reflacx.locate(dataset, reading) == expected
    assert expected.is_file()

def test_reflacx_image_loading(
    dataset: pathlib.Path
) -> None:

    reading = cxrgaze.reflacx.read(dataset)[2]
    cv2.imwrite(str(cxrgaze.reflacx.locate(dataset, reading)), numpy.full((30, 20), 255, dtype = numpy.uint8))

    image = cxrgaze.reflacx.load(dataset, reading)

    assert image.shape == (224, 224)
    assert image[112, 112] == 255
    assert not image[:, :30].any()

def test_reflacx_image_cropping(
    dataset: pathlib.Path
) -> None:

    reading = cxrgaze.reflacx.read(dataset)[2]

    cv2.imwrite(str(cxrgaze.reflacx.locate(dataset, reading)), numpy.full((30, 20), 255, dtype = numpy.uint8))

    image = cxrgaze.reflacx.load(dataset, reading, crop = True)

    assert image.shape == (224, 224)
    assert image.min() == 255

def test_reflacx_image_invalid(
    dataset: pathlib.Path
) -> None:

    reading = cxrgaze.reflacx.read(dataset)[2]

    with pytest.raises(cxrgaze.reflacx.REFLACXError, match = 'missing or unreadable'): cxrgaze.reflacx.load(dataset, reading)

    cv2.imwrite(str(cxrgaze.reflacx.locate(dataset, reading)), numpy.zeros((20, 20), dtype = numpy.uint8))

    with pytest.raises(cxrgaze.reflacx.REFLACXError, match = 'differs in size'): cxrgaze.reflacx.load(dataset, reading)

def test_reflacx_image_resizing(
    dataset: pathlib.Path,
    tmp_path: pathlib.Path
) -> None:

    reading = cxrgaze.reflacx.read(dataset)[2]

    directory = pathlib.Path(os.path.join(tmp_path, 'yyy'))
    directory.mkdir()

    cv2.imwrite(str(cxrgaze.reflacx.locate(dataset, reading)), numpy.arange(600, dtype = numpy.uint8).reshape(30, 20))
    cxrgaze.reflacx.resize(dataset, directory, reading)

    assert sorted(path.name for path in directory.iterdir()) == ['xxx3.png']
    assert numpy.array_equal(cxrgaze.reflacx.fetch(directory, reading), cxrgaze.reflacx.load(dataset, reading))

def test_reflacx_cache_invalid(
    dataset: pathlib.Path,
    tmp_path: pathlib.Path
) -> None:

    reading = cxrgaze.reflacx.read(dataset)[2]

    with pytest.raises(cxrgaze.reflacx.REFLACXError, match = 'run cxrgaze resize first'): cxrgaze.reflacx.fetch(tmp_path, reading)

    cv2.imwrite(str(pathlib.Path(os.path.join(tmp_path, 'xxx3.png'))), numpy.zeros((20, 20), dtype = numpy.uint8))

    with pytest.raises(cxrgaze.reflacx.REFLACXError, match = 'not on the grid'): cxrgaze.reflacx.fetch(tmp_path, reading)

def test_reflacx_metadata_missing(
    dataset: pathlib.Path
) -> None:

    pathlib.Path(os.path.join(dataset, *cxrgaze.reflacx.ROOT, 'metadata_phase_2.csv')).unlink()

    with pytest.raises(cxrgaze.reflacx.REFLACXError, match = r'metadata_phase_2\.csv is missing'): cxrgaze.reflacx.read(dataset)

@pytest.mark.parametrize('column', COLUMNS)
def test_reflacx_column_missing(
    column: str,
    dataset: pathlib.Path
) -> None:

    rewrite(dataset, column, None)

    with pytest.raises(cxrgaze.reflacx.REFLACXError, match = f'lacks columns: {column}'): cxrgaze.reflacx.read(dataset)

@pytest.mark.parametrize(('column', 'value'), CELLS)
def test_reflacx_cell_invalid(
    column: str,
    value: str,
    dataset: pathlib.Path
) -> None:

    rewrite(dataset, column, value)

    with pytest.raises(cxrgaze.reflacx.REFLACXError) as exception: cxrgaze.reflacx.read(dataset)

    assert str(exception.value) == 'metadata_phase_3.csv has rows that cannot be read: 1'
