import hashlib
import os
import pathlib

import cv2
import numpy
import pytest

import cxrgaze.vindrcxr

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

    image = cxrgaze.vindrcxr.render(numpy.array([[0.0, 1.0], [2.0, 3.0]]), 'MONOCHROME2')

    assert image.dtype == numpy.uint8
    assert image.tolist() == [[0, 85], [170, 255]]

def test_vindrcxr_photometric_inversion() -> None:

    assert cxrgaze.vindrcxr.render(numpy.array([[0.0, 1.0], [2.0, 3.0]]), 'MONOCHROME1').tolist() == [[255, 170], [85, 0]]

def test_vindrcxr_value_truncation() -> None:

    assert cxrgaze.vindrcxr.render(numpy.array([[0.0, 2.0, 1000.0]]), 'MONOCHROME2').tolist() == [[0, 0, 255]]

def test_vindrcxr_image_constant() -> None:

    with pytest.raises(ValueError, match = 'single value'): cxrgaze.vindrcxr.render(numpy.full((2, 2), 7.0), 'MONOCHROME2')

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
