# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import csv
import os
import pathlib

import pytest

import cxrgaze.ellipses
import cxrgaze.labels
import cxrgaze.reflacx

CELLS = [
    ('certainty', 'xxx'),
    ('xmax', '0'),
    ('Atelectasis', 'xxx')
]

MASK = [[False] * 4, [True] * 4, [True] * 4, [False] * 4]

def reading(
    width: int,
    height: int
) -> cxrgaze.reflacx.Reading:

    certainties: dict[str, int | None] = dict.fromkeys(cxrgaze.labels.LABELS, 0)

    return cxrgaze.reflacx.Reading(reading = 'xxx', phase = 3, patient = '1', study = 's1', image = 'xxx', width = width, height = height, partition = 'train', gaze = True, certainties = certainties)

def ellipse(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    label: str = 'Atelectasis'
) -> cxrgaze.ellipses.Ellipse:

    return cxrgaze.ellipses.Ellipse(xmin = xmin, ymin = ymin, xmax = xmax, ymax = ymax, certainty = 5, labels = frozenset({label}))

def rewrite(
    dataset: pathlib.Path,
    column: str,
    value: str | None
) -> None:

    file = pathlib.Path(os.path.join(dataset, *cxrgaze.reflacx.ROOT, cxrgaze.reflacx.READINGS, 'P300R000001', cxrgaze.ellipses.FILE))

    with file.open(encoding = 'utf-8', newline = '') as stream: rows = list(csv.DictReader(stream))

    columns = [name for name in rows[0] if value is not None or name != column]
    rows[0][column] = value or ''

    with file.open('w', encoding = 'utf-8', newline = '') as stream:

        writer = csv.DictWriter(stream, fieldnames = columns, extrasaction = 'ignore')
        writer.writeheader()
        writer.writerows(rows)

def test_ellipses_file_reading(
    dataset: pathlib.Path
) -> None:

    readings = cxrgaze.reflacx.read(dataset)
    ellipses = cxrgaze.ellipses.read(dataset, readings[0])
    expected = cxrgaze.ellipses.Ellipse(xmin = 2., ymin = 2., xmax = 12., ymax = 10., certainty = 4, labels = frozenset({'Lung nodule or mass'}))

    assert ellipses[0] == expected
    assert [ellipse.labels for ellipse in ellipses[1:]] == [{'Pleural abnormality'}, {'Lung nodule or mass'}, set()]
    assert cxrgaze.ellipses.read(dataset, readings[2])[0].certainty == 5
    assert cxrgaze.ellipses.read(dataset, readings[1]) == []

def test_ellipses_file_missing(
    dataset: pathlib.Path
) -> None:

    reading = cxrgaze.reflacx.read(dataset)[2]
    pathlib.Path(os.path.join(dataset, *cxrgaze.reflacx.ROOT, cxrgaze.reflacx.READINGS, 'P300R000001', cxrgaze.ellipses.FILE)).unlink()

    with pytest.raises(cxrgaze.reflacx.REFLACXError, match = r'anomaly_location_ellipses\.csv is missing'): cxrgaze.ellipses.read(dataset, reading)

def test_ellipses_column_missing(
    dataset: pathlib.Path
) -> None:

    reading = cxrgaze.reflacx.read(dataset)[2]
    rewrite(dataset, 'certainty', None)

    with pytest.raises(cxrgaze.reflacx.REFLACXError, match = 'lacks columns: certainty'): cxrgaze.ellipses.read(dataset, reading)

@pytest.mark.parametrize(('column', 'value'), CELLS)
def test_ellipses_cell_invalid(
    column: str,
    value: str,
    dataset: pathlib.Path
) -> None:

    reading = cxrgaze.reflacx.read(dataset)[2]
    rewrite(dataset, column, value)

    with pytest.raises(cxrgaze.reflacx.REFLACXError) as exception: cxrgaze.ellipses.read(dataset, reading)

    assert str(exception.value) == 'anomaly_location_ellipses.csv has rows that cannot be read: 1'

def test_ellipses_mask_drawing() -> None:

    mask = cxrgaze.ellipses.draw([ellipse(0, 0, 32, 16)], 'Atelectasis', reading(32, 16), size = 4)

    assert mask.dtype == bool
    assert mask.tolist() == MASK

def test_ellipses_padding_exclusion() -> None:

    mask = cxrgaze.ellipses.draw([ellipse(-16, -8, 48, 24)], 'Atelectasis', reading(32, 16), size = 4)

    assert mask.tolist() == MASK

def test_ellipses_label_union() -> None:

    ellipses = [ellipse(0, 0, 8, 16), ellipse(24, 0, 32, 16), ellipse(8, 0, 24, 16, 'Consolidation')]
    mask = cxrgaze.ellipses.draw(ellipses, 'Atelectasis', reading(32, 16), size = 4)

    assert mask.tolist() == [[False] * 4, [True, False, False, True], [True, False, False, True], [False] * 4]

def test_ellipses_certainty_threshold() -> None:

    ellipses = [cxrgaze.ellipses.Ellipse(xmin = 0, ymin = 0, xmax = 32, ymax = 16, certainty = 3, labels = frozenset({'Atelectasis'}))]

    assert cxrgaze.ellipses.draw(ellipses, 'Atelectasis', reading(32, 16), size = 4).any()
    assert not cxrgaze.ellipses.draw(ellipses, 'Atelectasis', reading(32, 16), certainty = 4, size = 4).any()

def test_ellipses_target_union() -> None:

    ellipses = [ellipse(0, 0, 8, 16), ellipse(24, 0, 32, 16, 'Consolidation')]
    target = cxrgaze.ellipses.union(ellipses, reading(32, 16), size = 4)

    assert target.sum() == pytest.approx(1.)
    assert (target > 0).tolist() == [[False] * 4, [True, False, False, True], [True, False, False, True], [False] * 4]

def test_ellipses_target_absence() -> None:

    assert not cxrgaze.ellipses.union([ellipse(0, 0, 8, 16, 'Fibrosis')], reading(32, 16), size = 4).any()
