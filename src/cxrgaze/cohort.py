"""Cohort table of REFLACX readings, written outside the repository."""

import collections.abc
import csv
import dataclasses
import os
import pathlib

import cxrgaze.reflacx

FILE = 'reflacx.csv'

def save(
    readings: collections.abc.Iterable[cxrgaze.reflacx.Reading],
    directory: pathlib.Path
) -> pathlib.Path:

    """Writes the cohort table, replacing an earlier one.

    The table holds identifiers and other case-level values, so the directory
    must stay outside the repository.

    Args:
        readings: Readings to write, one row each.
        directory: Directory of the cohort tables.

    Returns:
        The written file.
    """

    path = pathlib.Path(os.path.join(directory, FILE))
    draft = pathlib.Path(os.path.join(directory, f'.{FILE}'))

    with draft.open('w', encoding = 'utf-8', newline = '') as file:

        writer = csv.DictWriter(file, fieldnames = [field.name for field in dataclasses.fields(cxrgaze.reflacx.Reading)], lineterminator = '\n')
        writer.writeheader()
        writer.writerows(dataclasses.asdict(reading) for reading in readings)

    draft.replace(path)

    return path
