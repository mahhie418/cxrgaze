# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import csv
import math
import os
import pathlib

import numpy
import pytest

import cxrgaze.fixations
import cxrgaze.labels
import cxrgaze.reflacx

CELLS = [
    ('x_position', 'xxx'),
    ('angular_resolution_y_pixels_per_degree', '0'),
    ('timestamp_end_fixation', '-1')
]

def reading(
    width: int,
    height: int
) -> cxrgaze.reflacx.Reading:

    certainties: dict[str, int | None] = dict.fromkeys(cxrgaze.labels.LABELS, 0)

    return cxrgaze.reflacx.Reading(reading = 'xxx', phase = 3, patient = '1', study = 's1', image = 'xxx', width = width, height = height, partition = 'train', gaze = True, certainties = certainties)

def fixation(
    x: float,
    y: float,
    resolution: float,
    *,
    duration: float = 1.,
    display: tuple[float, float, float, float] = (0., 0., 32., 32.)
) -> cxrgaze.fixations.Fixation:

    return cxrgaze.fixations.Fixation(x = x, y = y, duration = duration, resolution = (resolution, resolution), display = display)

def cumulate(
    value: float
) -> float:

    return (1 + math.erf(value / math.sqrt(2))) / 2

def rewrite(
    dataset: pathlib.Path,
    column: str,
    value: str | None
) -> None:

    file = pathlib.Path(os.path.join(dataset, *cxrgaze.reflacx.ROOT, cxrgaze.reflacx.READINGS, 'P300R000001', cxrgaze.fixations.FILE))

    with file.open(encoding = 'utf-8', newline = '') as stream: rows = list(csv.DictReader(stream))

    columns = [name for name in rows[0] if value is not None or name != column]
    rows[0][column] = value or ''

    with file.open('w', encoding = 'utf-8', newline = '') as stream:

        writer = csv.DictWriter(stream, fieldnames = columns, extrasaction = 'ignore')
        writer.writeheader()
        writer.writerows(rows)

def test_fixations_file_reading(
    dataset: pathlib.Path
) -> None:

    readings = cxrgaze.reflacx.read(dataset)
    fixations = cxrgaze.fixations.read(dataset, readings[2])
    expected = cxrgaze.fixations.Fixation(x = 10., y = 20., duration = 0.75, resolution = (2., 2.), display = (0., 10., 20., 30.))

    assert len(fixations) == 2
    assert fixations[1] == expected
    assert len(cxrgaze.fixations.read(dataset, readings[0])) == 2

def test_fixations_file_missing(
    dataset: pathlib.Path
) -> None:

    reading = cxrgaze.reflacx.read(dataset)[1]

    with pytest.raises(cxrgaze.reflacx.REFLACXError, match = r'fixations\.csv is missing'): cxrgaze.fixations.read(dataset, reading)

def test_fixations_column_missing(
    dataset: pathlib.Path
) -> None:

    reading = cxrgaze.reflacx.read(dataset)[2]
    rewrite(dataset, 'x_position', None)

    with pytest.raises(cxrgaze.reflacx.REFLACXError, match = 'lacks columns: x_position'): cxrgaze.fixations.read(dataset, reading)

@pytest.mark.parametrize(('column', 'value'), CELLS)
def test_fixations_cell_invalid(
    column: str,
    value: str,
    dataset: pathlib.Path
) -> None:

    reading = cxrgaze.reflacx.read(dataset)[2]
    rewrite(dataset, column, value)

    with pytest.raises(cxrgaze.reflacx.REFLACXError) as exception: cxrgaze.fixations.read(dataset, reading)

    assert str(exception.value) == 'fixations.csv has rows that cannot be read: 1'

def test_fixations_gaussian_integration() -> None:

    heatmap = cxrgaze.fixations.draw([fixation(16, 16, 8)], reading(32, 32), size = 4)
    masses = numpy.array([cumulate(edge + 1) - cumulate(edge) for edge in (-2, -1, 0, 1)])

    assert heatmap.dtype == numpy.float64
    assert math.isclose(heatmap.sum(), 1)
    assert numpy.allclose(heatmap.sum(axis = 0), masses / masses.sum())
    assert numpy.allclose(heatmap, numpy.outer(masses, masses) / masses.sum() ** 2)

def test_fixations_padding_exclusion() -> None:

    heatmap = cxrgaze.fixations.draw([fixation(16, 8, 64, display = (0, 0, 32, 16))], reading(32, 16), size = 4)

    assert heatmap[[0, 3]].tolist() == [[0.] * 4, [0.] * 4]
    assert (heatmap[1:3] > 0).all()
    assert math.isclose(heatmap.sum(), 1)

def test_fixations_display_clipping() -> None:

    heatmap = cxrgaze.fixations.draw([fixation(24, 16, 8, display = (0, 0, 16, 32))], reading(32, 32), size = 4)

    assert heatmap[:, 2:].tolist() == [[0.] * 2] * 4
    assert (heatmap[:, :2] > 0).all()
    assert math.isclose(heatmap.sum(), 1)

def test_fixations_duration_weighting() -> None:

    heatmap = cxrgaze.fixations.draw([fixation(4, 4, 0.8), fixation(28, 28, 0.8, duration = 3)], reading(32, 32), size = 4)

    assert numpy.isclose(heatmap[0, 0], 0.25)
    assert numpy.isclose(heatmap[3, 3], 0.75)

def test_fixations_screen_share() -> None:

    shares = [cxrgaze.fixations.visible(fixation(16, 16, 8, display = display), reading(32, 16)) for display in [(-8, -4, 40, 20), (0, 0, 16, 16), (8, 4, 24, 12), (40, 0, 48, 16)]]

    assert shares == [1., 0.5, 0.25, 0.]

def test_fixations_heatmap_empty() -> None:

    heatmaps = [cxrgaze.fixations.draw([], reading(32, 32), size = 4), cxrgaze.fixations.draw([fixation(16, 16, 8, duration = 0)], reading(32, 32), size = 4)]

    assert [heatmap.tolist() for heatmap in heatmaps] == [[[0.] * 4] * 4] * 2
