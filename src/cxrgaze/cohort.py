"""Cohort table of REFLACX readings, written outside the repository."""

import collections.abc
import csv
import dataclasses
import os
import pathlib

import cxrgaze.labels
import cxrgaze.reflacx

FILE = 'reflacx.csv'

_FIELDS = [field.name for field in dataclasses.fields(cxrgaze.reflacx.Reading) if field.name != 'certainties']

def save(
    readings: collections.abc.Iterable[cxrgaze.reflacx.Reading],
    splits: collections.abc.Mapping[str, str],
    directory: pathlib.Path
) -> pathlib.Path:

    """Writes the cohort table, replacing an earlier one.

    The table holds identifiers and other case-level values, so the directory
    must stay outside the repository.

    Args:
        readings: Readings to write, one row each, with one column per label.
        splits: Split of each reading of the main phase; other readings have none.
        directory: Directory of the cohort tables.

    Returns:
        The written file.
    """

    path = pathlib.Path(os.path.join(directory, FILE))
    draft = pathlib.Path(os.path.join(directory, f'.{FILE}'))

    with draft.open('w', encoding = 'utf-8', newline = '') as file:

        writer = csv.DictWriter(file, fieldnames = [*_FIELDS, 'split', *cxrgaze.labels.LABELS], lineterminator = '\n')
        writer.writeheader()
        writer.writerows(_row(reading, splits.get(reading.reading, '')) for reading in readings)

    draft.replace(path)

    return path

def _row(
    reading: cxrgaze.reflacx.Reading,
    split: str
) -> dict[str, object]:

    values = {**{name: getattr(reading, name) for name in _FIELDS}, 'split': split}

    return {**values, **{label: '' if certainty is None else certainty for label, certainty in reading.certainties.items()}}
