# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import csv
import hashlib
import os
import pathlib

import cv2
import numpy
import pytest

import cxrgaze.labels
import cxrgaze.vindrcxr

CONVERSIONS = {image: cxrgaze.vindrcxr.Conversion(image = image, split = split, source = 'xxx', target = 'xxx', photometric = 'MONOCHROME2', bits = 12, width = 3, height = 2) for image, split in (('xxx1', 'train'), ('xxx2', 'train'), ('xxx3', 'test'))}

CELLS = [
    ('2', 'image_labels_test.csv has rows that cannot be read: 1'),
    ('xxx', 'image_labels_test.csv has rows that cannot be read: 1'),
    (None, 'image_labels_test.csv lacks columns: Pneumothorax')
]

def digest(
    path: pathlib.Path
) -> str:

    return hashlib.sha256(path.read_bytes()).hexdigest()

def test_vindrcxr_file_listing(
    dataset: pathlib.Path
) -> None:

    sources = cxrgaze.vindrcxr.scan(dataset)

    assert [(source.parent.name, source.stem) for source in sources] == [('train', 'xxx1'), ('train', 'xxx2'), ('test', 'xxx3')]

def test_vindrcxr_split_missing(
    tmp_path: pathlib.Path
) -> None:

    with pytest.raises(cxrgaze.vindrcxr.VinDrCXRError, match = 'train is missing'): cxrgaze.vindrcxr.scan(tmp_path)

def test_vindrcxr_image_rendering() -> None:

    image = cxrgaze.vindrcxr.render(numpy.array([[0., 1.], [2., 3.]]), 'MONOCHROME2')

    assert image.dtype == numpy.uint8
    assert image.tolist() == [[0, 85], [170, 255]]

def test_vindrcxr_photometric_inversion() -> None:

    assert cxrgaze.vindrcxr.render(numpy.array([[0., 1.], [2., 3.]]), 'MONOCHROME1').tolist() == [[255, 170], [85, 0]]

def test_vindrcxr_value_truncation() -> None:

    assert cxrgaze.vindrcxr.render(numpy.array([[0., 2., 1000.]]), 'MONOCHROME2').tolist() == [[0, 0, 255]]

def test_vindrcxr_image_constant() -> None:

    with pytest.raises(ValueError, match = 'single value'): cxrgaze.vindrcxr.render(numpy.full((2, 2), 7.), 'MONOCHROME2')

def test_vindrcxr_file_conversion(
    dataset: pathlib.Path,
    tmp_path: pathlib.Path
) -> None:

    source = cxrgaze.vindrcxr.scan(dataset)[1]
    target = pathlib.Path(os.path.join(tmp_path, 'xxx2.jpg'))
    conversion = cxrgaze.vindrcxr.convert(source, target)
    image = cv2.imread(str(target), cv2.IMREAD_UNCHANGED)
    expected = cxrgaze.vindrcxr.Conversion(image = 'xxx2', split = 'train', source = digest(source), target = digest(target), photometric = 'MONOCHROME1', bits = 14, width = 3, height = 2)

    assert conversion == expected
    assert image is not None
    assert image.shape == (2, 3)
    assert sorted(path.name for path in tmp_path.iterdir()) == ['xxx', 'xxx2.jpg']

def test_vindrcxr_record_writing(
    dataset: pathlib.Path,
    tmp_path: pathlib.Path
) -> None:

    conversions = [cxrgaze.vindrcxr.convert(source, pathlib.Path(os.path.join(tmp_path, f'{source.stem}.jpg'))) for source in cxrgaze.vindrcxr.scan(dataset)]
    path = cxrgaze.vindrcxr.save(tmp_path, reversed(conversions))

    with path.open(encoding = 'utf-8') as file: lines = file.read().splitlines()

    assert path == pathlib.Path(os.path.join(tmp_path, 'conversions.csv'))
    assert lines[0] == 'image,split,source,target,photometric,bits,width,height'
    assert [line.split(',')[0] for line in lines[1:]] == ['xxx1', 'xxx2', 'xxx3']
    assert cxrgaze.vindrcxr.read(tmp_path) == {conversion.image: conversion for conversion in conversions}

def test_vindrcxr_record_missing(
    tmp_path: pathlib.Path
) -> None:

    assert cxrgaze.vindrcxr.read(tmp_path) == {}

def test_vindrcxr_label_sources() -> None:

    assert tuple(cxrgaze.vindrcxr.SOURCES) == cxrgaze.labels.DISEASES

def test_vindrcxr_image_description(
    dataset: pathlib.Path
) -> None:

    images = cxrgaze.vindrcxr.describe(dataset, CONVERSIONS)
    labels = {image.image: {disease for disease, present in image.labels.items() if present} for image in images}

    assert [(image.image, image.split, image.width, image.height) for image in images] == [('xxx1', 'train', 3, 2), ('xxx2', 'train', 3, 2), ('xxx3', 'test', 3, 2)]
    assert labels == {'xxx1': {'Enlarged cardiac silhouette', 'Pleural abnormality'}, 'xxx2': set(), 'xxx3': {'Lung nodule or mass', 'Pleural abnormality'}}

def test_vindrcxr_conversion_missing(
    dataset: pathlib.Path
) -> None:

    conversions = {image: conversion for image, conversion in CONVERSIONS.items() if image != 'xxx2'}

    with pytest.raises(cxrgaze.vindrcxr.VinDrCXRError, match = r'conversions\.csv lacks images: 1; run cxrgaze convert first'): cxrgaze.vindrcxr.describe(dataset, conversions)

def test_vindrcxr_image_loading(
    tmp_path: pathlib.Path
) -> None:

    image = cxrgaze.vindrcxr.Image(image = 'xxx3', split = 'test', width = 20, height = 30, labels = {})

    folder = pathlib.Path(os.path.join(tmp_path, 'test'))
    folder.mkdir()

    cv2.imwrite(os.path.join(folder, 'xxx3.jpg'), numpy.full((30, 20), 255, dtype = numpy.uint8))

    pixels = cxrgaze.vindrcxr.load(tmp_path, image)

    assert pixels.shape == (224, 224)
    assert pixels[112, 112] == 255
    assert not pixels[:, :30].any()

def test_vindrcxr_image_cropping(
    tmp_path: pathlib.Path
) -> None:

    image = cxrgaze.vindrcxr.Image(image = 'xxx3', split = 'test', width = 20, height = 30, labels = {})

    folder = pathlib.Path(os.path.join(tmp_path, 'test'))
    folder.mkdir()

    cv2.imwrite(os.path.join(folder, 'xxx3.jpg'), numpy.full((30, 20), 255, dtype = numpy.uint8))

    pixels = cxrgaze.vindrcxr.load(tmp_path, image, crop = True)

    assert pixels.shape == (224, 224)
    assert pixels.min() == 255

def test_vindrcxr_image_invalid(
    tmp_path: pathlib.Path
) -> None:

    image = cxrgaze.vindrcxr.Image(image = 'xxx3', split = 'test', width = 20, height = 30, labels = {})

    folder = pathlib.Path(os.path.join(tmp_path, 'test'))
    folder.mkdir()

    with pytest.raises(cxrgaze.vindrcxr.VinDrCXRError, match = 'run cxrgaze convert first'): cxrgaze.vindrcxr.load(tmp_path, image)

    cv2.imwrite(os.path.join(folder, 'xxx3.jpg'), numpy.zeros((20, 20), dtype = numpy.uint8))

    with pytest.raises(cxrgaze.vindrcxr.VinDrCXRError, match = r'differs in size from conversions\.csv'): cxrgaze.vindrcxr.load(tmp_path, image)

def test_vindrcxr_image_resizing(
    tmp_path: pathlib.Path
) -> None:

    image = cxrgaze.vindrcxr.Image(image = 'xxx3', split = 'test', width = 20, height = 30, labels = {})

    folder = pathlib.Path(os.path.join(tmp_path, 'test'))
    folder.mkdir()

    cv2.imwrite(os.path.join(folder, 'xxx3.jpg'), numpy.arange(600, dtype = numpy.uint8).reshape(30, 20))
    cxrgaze.vindrcxr.resize(tmp_path, image)

    assert sorted(path.name for path in folder.iterdir()) == ['xxx3.jpg', 'xxx3.png']
    assert numpy.array_equal(cxrgaze.vindrcxr.fetch(tmp_path, image), cxrgaze.vindrcxr.load(tmp_path, image))

def test_vindrcxr_cache_invalid(
    tmp_path: pathlib.Path
) -> None:

    image = cxrgaze.vindrcxr.Image(image = 'xxx3', split = 'test', width = 20, height = 30, labels = {})

    folder = pathlib.Path(os.path.join(tmp_path, 'test'))
    folder.mkdir()

    with pytest.raises(cxrgaze.vindrcxr.VinDrCXRError, match = 'run cxrgaze resize first'): cxrgaze.vindrcxr.fetch(tmp_path, image)

    cv2.imwrite(os.path.join(folder, 'xxx3.png'), numpy.zeros((20, 20), dtype = numpy.uint8))

    with pytest.raises(cxrgaze.vindrcxr.VinDrCXRError, match = 'not on the grid'): cxrgaze.vindrcxr.fetch(tmp_path, image)

@pytest.mark.parametrize(('value', 'message'), CELLS)
def test_vindrcxr_cell_invalid(
    value: str | None,
    message: str,
    dataset: pathlib.Path
) -> None:

    path = pathlib.Path(os.path.join(dataset, *cxrgaze.vindrcxr.ROOT, cxrgaze.vindrcxr.ANNOTATIONS, 'image_labels_test.csv'))

    with path.open(encoding = 'utf-8', newline = '') as stream: rows = list(csv.DictReader(stream))

    columns = [name for name in rows[0] if value is not None or name != 'Pneumothorax']
    rows[0]['Pneumothorax'] = value or ''

    with path.open('w', encoding = 'utf-8', newline = '') as stream:

        writer = csv.DictWriter(stream, fieldnames = columns, extrasaction = 'ignore')
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(cxrgaze.vindrcxr.VinDrCXRError, match = message): cxrgaze.vindrcxr.describe(dataset, CONVERSIONS)

def test_vindrcxr_table_writing(
    dataset: pathlib.Path,
    tmp_path: pathlib.Path
) -> None:

    path = cxrgaze.vindrcxr.write(cxrgaze.vindrcxr.describe(dataset, CONVERSIONS), tmp_path)

    with path.open(encoding = 'utf-8', newline = '') as file: rows = list(csv.DictReader(file))

    assert path == pathlib.Path(os.path.join(tmp_path, 'vindr-cxr.csv'))
    assert rows[0] == {'image': 'xxx1', 'split': 'train', 'width': '3', 'height': '2', **dict.fromkeys(cxrgaze.labels.DISEASES, '0'), 'Enlarged cardiac silhouette': '1', 'Pleural abnormality': '1'}
    assert [row['split'] for row in rows] == ['train', 'train', 'test']
    assert not pathlib.Path(os.path.join(tmp_path, '.vindr-cxr.csv')).exists()
