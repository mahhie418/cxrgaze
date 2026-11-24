# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""View position from MIMIC-CXR-JPG and sex and age from MIMIC-IV for REFLACX readings."""

import bisect
import collections.abc
import csv
import dataclasses
import gzip
import os
import pathlib
import re

import cxrgaze.reflacx

METADATA = ('physionet.org', 'files', 'mimic-cxr-jpg', '2.0.0', 'mimic-cxr-2.0.0-metadata.csv.gz')
PATIENTS = ('physionet.org', 'files', 'mimiciv', '3.1', 'hosp', 'patients.csv.gz')

SEXES = ('F', 'M')

# Age bands of 20 years, as in chest X-ray subgroup studies (Seyyed-Kalantari et al. 2021), with
# the bands under 40 merged, since MIMIC-CXR has no patients under 18.
BANDS = ('<40', '40-59', '60-79', '80+')
BOUNDARIES = (40, 60, 80)

_COLUMNS: dict[tuple[str, ...], tuple[str, ...]] = {
    METADATA: ('dicom_id', 'ViewPosition', 'StudyDate'),
    PATIENTS: ('subject_id', 'gender', 'anchor_age', 'anchor_year')
}

_DATE = re.compile(r'\d{8}')

class MIMICError(Exception):

    """Raised when the MIMIC-CXR-JPG metadata or the MIMIC-IV patients table do not have the expected form."""

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Attributes:

    """View position, sex and age of the image of one reading.

    Attributes:
        view: View position from the MIMIC-CXR-JPG metadata, such as AP or PA;
              empty when the metadata leave it blank.
        sex: Sex from MIMIC-IV, F or M; None when MIMIC-IV lacks the patient.
        age: Age in years at the study; None when MIMIC-IV lacks the patient.
    """

    view: str
    sex: str | None
    age: int | None

def read(
    dataset: pathlib.Path,
    readings: collections.abc.Collection[cxrgaze.reflacx.Reading]
) -> dict[str, Attributes]:

    """Reads the view position, sex and age of every reading's image.

    MIMIC-IV gives each patient's age in an anchor year and shifts all dates
    of a patient by the same amount, so the age at a study is the anchor age
    plus the years from the anchor year to the study. MIMIC-IV writes ages
    above 89 as 91.

    Args:
        dataset: Directory that holds the physionet.org download tree.
        readings: Readings whose attributes are wanted.

    Returns:
        The attributes, by reading identifier.

    Raises:
        MIMICError: A table is missing or lacks a column, an image is missing
                    from the MIMIC-CXR-JPG metadata, or a needed row cannot be
                    read. Messages give counts, never values.
    """

    images = _load(dataset, METADATA, {reading.image for reading in readings})
    patients = _load(dataset, PATIENTS, {reading.patient for reading in readings})

    if (absences := {reading.image for reading in readings} - images.keys()): raise MIMICError(f'{METADATA[-1]} lacks images: {len(absences)}')

    if (failures := sum(not _DATE.fullmatch(row['StudyDate']) for row in images.values())): raise MIMICError(f'{METADATA[-1]} has rows that cannot be read: {failures}')

    if (failures := sum(not _check(row) for row in patients.values())): raise MIMICError(f'{PATIENTS[-1]} has rows that cannot be read: {failures}')

    return {reading.reading: _combine(images[reading.image], patients.get(reading.patient)) for reading in readings}

def band(
    age: int
) -> str:

    """Returns the band of an age.

    Args:
        age: Age in years.

    Returns:
        One of BANDS.
    """

    return BANDS[bisect.bisect_right(BOUNDARIES, age)]

def _load(
    dataset: pathlib.Path,
    table: tuple[str, ...],
    keys: collections.abc.Container[str]
) -> dict[str, dict[str, str]]:

    path = pathlib.Path(os.path.join(dataset, *table))
    columns = _COLUMNS[table]

    if not path.is_file(): raise MIMICError(f'{path.name} is missing')

    with gzip.open(path, 'rt', encoding = 'utf-8', newline = '') as file:

        reader = csv.DictReader(file)

        if (missing := sorted(set(columns) - set(reader.fieldnames or []))): raise MIMICError(f'{path.name} lacks columns: {', '.join(missing)}')

        return {row[columns[0]]: row for row in reader if row[columns[0]] in keys}

def _check(
    row: dict[str, str]
) -> bool:

    return row['gender'] in SEXES and row['anchor_age'].isdigit() and row['anchor_year'].isdigit()

def _combine(
    image: dict[str, str],
    patient: dict[str, str] | None
) -> Attributes:

    if patient is None: return Attributes(view = image['ViewPosition'], sex = None, age = None)

    return Attributes(view = image['ViewPosition'], sex = patient['gender'], age = int(patient['anchor_age']) + int(image['StudyDate'][:4]) - int(patient['anchor_year']))
