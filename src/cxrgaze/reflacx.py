# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Readings of REFLACX and the MIMIC-CXR-JPG images they refer to, resized once into the cache."""

import csv
import dataclasses
import os
import pathlib
import re

import cv2
import numpy
import numpy.typing

import cxrgaze.geometry
import cxrgaze.labels

# Phases of REFLACX: in phases 1 and 2 all five radiologists read every image, and in phase 3,
# the main one, each image has one reading (Bigolin Lanfredi et al. 2022).
PHASES = (1, 2, 3)
MAIN = 3

ROOT = ('physionet.org', 'files', 'reflacx-xray-localization', '1.0.0')
READINGS = 'main_data'
IMAGES = ('physionet.org', 'files', 'mimic-cxr-jpg', '2.0.0', 'files')

# Folder of the resized images, under the cache directory.
FOLDER = 'reflacx'

PARTITIONS = ('train', 'validate', 'test')

_COLUMNS = ('id', 'split', 'eye_tracking_data_discarded', 'image', 'dicom_id', 'subject_id', 'image_size_x', 'image_size_y')
_FLAGS = {'True': True, 'False': False}

_STUDY = re.compile(r's\d+')

class REFLACXError(Exception):

    """Raised when REFLACX files do not have the expected form."""

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Reading:

    """One reading of one chest X-ray by one radiologist.

    Attributes:
        reading: REFLACX identifier of the reading.
        phase: Collection phase, from 1 to 3.
        patient: MIMIC patient identifier (subject_id).
        study: MIMIC-CXR study identifier, with its s prefix.
        image: MIMIC-CXR image identifier (dicom_id).
        width: Image width in pixels.
        height: Image height in pixels.
        partition: MIMIC-CXR's official split of the image: train, validate or test.
        gaze: Whether the reading kept its eye-tracking data.
        certainties: Certainty from 0 to 5 by label (see cxrgaze.labels);
                     None for labels that the phase does not give.
    """

    reading: str
    phase: int
    patient: str
    study: str
    image: str
    width: int
    height: int
    partition: str
    gaze: bool
    certainties: dict[str, int | None]

def read(
    dataset: pathlib.Path
) -> list[Reading]:

    """Reads the readings of every collection phase.

    Args:
        dataset: Directory that holds the physionet.org download tree.

    Returns:
        The readings in the order of the metadata tables, phase by phase.

    Raises:
        REFLACXError: A metadata table is missing, lacks a column, or has rows
                      that cannot be read. Messages give counts, never values.
    """

    readings = []

    for phase in PHASES:

        path = pathlib.Path(os.path.join(dataset, *ROOT, f'metadata_phase_{phase}.csv'))

        if not path.is_file(): raise REFLACXError(f'{path.name} is missing')

        with path.open(encoding = 'utf-8', newline = '') as file:

            reader = csv.DictReader(file)
            rows = list(reader)

        if (missing := sorted({*_COLUMNS, *cxrgaze.labels.columns(phase)} - set(reader.fieldnames or []))): raise REFLACXError(f'{path.name} lacks columns: {', '.join(missing)}')

        failures = 0

        for row in rows:

            try: readings.append(_parse(row, phase))
            except ValueError: failures += 1

        if failures: raise REFLACXError(f'{path.name} has rows that cannot be read: {failures}')

    return readings

def locate(
    dataset: pathlib.Path,
    reading: Reading
) -> pathlib.Path:

    """Returns the MIMIC-CXR-JPG file of a reading's image.

    Args:
        dataset: Directory that holds the physionet.org download tree.
        reading: Reading whose image is wanted.

    Returns:
        Path of the JPG file, whether or not it exists.
    """

    return pathlib.Path(os.path.join(dataset, *IMAGES, f'p{reading.patient[:2]}', f'p{reading.patient}', reading.study, f'{reading.image}.jpg'))

def load(
    dataset: pathlib.Path,
    reading: Reading,
    *,
    crop: bool = False
) -> numpy.typing.NDArray[numpy.uint8]:

    """Reads the image of a reading onto the square grid.

    Args:
        dataset: Directory that holds the physionet.org download tree.
        reading: Reading whose image is wanted.
        crop: Whether to crop the image to its centred square instead of padding it.

    Returns:
        The grayscale image, padded and resized by cxrgaze.geometry.resize,
        or cropped and resized by cxrgaze.geometry.crop.

    Raises:
        REFLACXError: The JPG file is missing or unreadable, or its size differs from the metadata.
    """

    if (image := cv2.imread(str(locate(dataset, reading)), cv2.IMREAD_GRAYSCALE)) is None: raise REFLACXError('A MIMIC-CXR-JPG file is missing or unreadable')
    if image.shape != (reading.height, reading.width): raise REFLACXError('A MIMIC-CXR-JPG file differs in size from the REFLACX metadata')

    return (cxrgaze.geometry.crop if crop else cxrgaze.geometry.resize)(numpy.asarray(image, dtype = numpy.uint8))

def resize(
    dataset: pathlib.Path,
    directory: pathlib.Path,
    reading: Reading
) -> None:

    """Writes the image of a reading on the square grid as a PNG file.

    PNG is lossless, so fetch returns exactly what load does. The file is
    written under a temporary name first, so an interrupted run never leaves
    a partial file under the final name.

    Args:
        dataset: Directory that holds the physionet.org download tree.
        directory: Folder of the resized images (FOLDER under the cache directory).
        reading: Reading whose image is wanted.

    Raises:
        REFLACXError: The JPG file is missing or unreadable, its size differs
                      from the metadata, or the PNG file cannot be written.
    """

    target = pathlib.Path(os.path.join(directory, f'{reading.image}.png'))
    draft = target.with_name(f'.{target.name}')

    if not cv2.imwrite(str(draft), load(dataset, reading)): raise REFLACXError('A resized image cannot be written')

    draft.replace(target)

def fetch(
    directory: pathlib.Path,
    reading: Reading
) -> numpy.typing.NDArray[numpy.uint8]:

    """Reads the image of a reading as resize wrote it.

    Args:
        directory: Folder of the resized images (FOLDER under the cache directory).
        reading: Reading whose image is wanted.

    Returns:
        The grayscale image on the square grid.

    Raises:
        REFLACXError: The PNG file is missing or unreadable, or it is not on the grid.
    """

    if (image := cv2.imread(os.path.join(directory, f'{reading.image}.png'), cv2.IMREAD_GRAYSCALE)) is None: raise REFLACXError('A resized image is missing or unreadable; run cxrgaze resize first')
    if image.shape != (cxrgaze.geometry.SIZE, cxrgaze.geometry.SIZE): raise REFLACXError('A resized image is not on the grid; run cxrgaze resize again')

    return numpy.asarray(image, dtype = numpy.uint8)

def _parse(
    row: dict[str, str],
    phase: int
) -> Reading:

    study = next((part for part in pathlib.PurePosixPath(row['image']).parts if _STUDY.fullmatch(part)), None)

    if study is None or row['split'] not in PARTITIONS or row['eye_tracking_data_discarded'] not in _FLAGS: raise ValueError

    return Reading(
        reading = row['id'],
        phase = phase,
        patient = row['subject_id'],
        study = study,
        image = row['dicom_id'],
        width = int(row['image_size_x']),
        height = int(row['image_size_y']),
        partition = row['split'],
        gaze = not _FLAGS[row['eye_tracking_data_discarded']],
        certainties = cxrgaze.labels.read(row, phase)
    )
