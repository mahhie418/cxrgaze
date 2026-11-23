# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Cohort table of REFLACX readings, written outside the repository."""

import collections.abc
import csv
import dataclasses
import os
import pathlib

import cxrgaze.attributes
import cxrgaze.labels
import cxrgaze.reflacx

FILE = 'reflacx.csv'

_FIELDS = [field.name for field in dataclasses.fields(cxrgaze.reflacx.Reading) if field.name != 'certainties']

def save(
    readings: collections.abc.Iterable[cxrgaze.reflacx.Reading],
    splits: collections.abc.Mapping[str, str],
    attributes: collections.abc.Mapping[str, cxrgaze.attributes.Attributes],
    directory: pathlib.Path
) -> pathlib.Path:

    """Writes the cohort table, replacing an earlier one.

    The table holds identifiers and other case-level values, so the directory
    must stay outside the repository.

    Args:
        readings: Readings to write, one row each, with one column per label.
        splits: Split of each reading of the main phase; other readings have none.
        attributes: View position, sex and age of each reading's image.
        directory: Directory of the cohort tables.

    Returns:
        The written file.
    """

    path = pathlib.Path(os.path.join(directory, FILE))
    draft = pathlib.Path(os.path.join(directory, f'.{FILE}'))

    with draft.open('w', encoding = 'utf-8', newline = '') as file:

        writer = csv.DictWriter(file, fieldnames = [*_FIELDS, 'split', 'view', 'sex', 'age', *cxrgaze.labels.LABELS], lineterminator = '\n')
        writer.writeheader()
        writer.writerows(_row(reading, splits.get(reading.reading, ''), attributes[reading.reading]) for reading in readings)

    draft.replace(path)

    return path

def _row(
    reading: cxrgaze.reflacx.Reading,
    split: str,
    attributes: cxrgaze.attributes.Attributes
) -> dict[str, object]:

    values = {**{name: getattr(reading, name) for name in _FIELDS}, 'split': split, 'view': attributes.view, 'sex': attributes.sex or '', 'age': '' if attributes.age is None else attributes.age}

    return {**values, **{label: '' if certainty is None else certainty for label, certainty in reading.certainties.items()}}
