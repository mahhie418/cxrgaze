# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import os
import pathlib

import pytest

import cxrgaze.boxes
import cxrgaze.labels
import cxrgaze.vindrcxr

MASK = [[False] * 4, [True] * 4, [True] * 4, [False] * 4]

def image(
    width: int,
    height: int
) -> cxrgaze.vindrcxr.Image:

    return cxrgaze.vindrcxr.Image(image = 'xxx', split = 'test', width = width, height = height, labels = dict.fromkeys(cxrgaze.labels.DISEASES, True))

def box(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    label: str = 'Atelectasis'
) -> cxrgaze.boxes.Box:

    return cxrgaze.boxes.Box(xmin = xmin, ymin = ymin, xmax = xmax, ymax = ymax, labels = frozenset({label}), reader = '')

def test_boxes_file_reading(
    dataset: pathlib.Path
) -> None:

    boxes = cxrgaze.boxes.read(dataset, 'test')

    assert list(boxes) == ['xxx3']
    assert boxes['xxx3'][0] == cxrgaze.boxes.Box(xmin = 0., ymin = 0., xmax = 1., ymax = 1., labels = frozenset({'Lung nodule or mass'}), reader = '')
    assert [item.labels for item in boxes['xxx3'][1:]] == [{'Pleural abnormality'}, set()]

def test_boxes_reader_identifiers(
    dataset: pathlib.Path
) -> None:

    boxes = cxrgaze.boxes.read(dataset, 'train')

    assert list(boxes) == ['xxx1', 'xxx2']
    assert [item.reader for item in boxes['xxx1']] == ['R1', 'R1', 'R2', 'R2']
    assert boxes['xxx1'][1].labels == {'Pleural abnormality'}

def test_boxes_reader_groups(
    dataset: pathlib.Path
) -> None:

    boxes = cxrgaze.boxes.read(dataset, 'train')['xxx1']
    groups = cxrgaze.boxes.group(boxes)

    assert groups == {'R1': boxes[:2], 'R2': boxes[2:]}

def test_boxes_file_missing(
    dataset: pathlib.Path
) -> None:

    pathlib.Path(os.path.join(dataset, *cxrgaze.vindrcxr.ROOT, cxrgaze.vindrcxr.ANNOTATIONS, cxrgaze.boxes.FILES['test'])).unlink()

    with pytest.raises(cxrgaze.vindrcxr.VinDrCXRError, match = r'annotations_test\.csv is missing'): cxrgaze.boxes.read(dataset, 'test')

def test_boxes_cell_invalid(
    dataset: pathlib.Path
) -> None:

    path = pathlib.Path(os.path.join(dataset, *cxrgaze.vindrcxr.ROOT, cxrgaze.vindrcxr.ANNOTATIONS, cxrgaze.boxes.FILES['test']))
    path.write_text(path.read_text(encoding = 'utf-8').replace('xxx3,Nodule/Mass,0,0,1,1', 'xxx3,Nodule/Mass,1,0,0,1'), encoding = 'utf-8')

    with pytest.raises(cxrgaze.vindrcxr.VinDrCXRError, match = r'annotations_test\.csv has rows that cannot be read: 1'): cxrgaze.boxes.read(dataset, 'test')

def test_boxes_mask_drawing() -> None:

    mask = cxrgaze.boxes.draw([box(0, 0, 32, 16)], 'Atelectasis', image(32, 16), size = 4)

    assert mask.dtype == bool
    assert mask.tolist() == MASK

def test_boxes_padding_exclusion() -> None:

    assert cxrgaze.boxes.draw([box(-16, -8, 48, 24)], 'Atelectasis', image(32, 16), size = 4).tolist() == MASK

def test_boxes_label_union() -> None:

    boxes = [box(0, 0, 8, 16), box(24, 0, 32, 16), box(8, 0, 24, 16, 'Consolidation')]
    mask = cxrgaze.boxes.draw(boxes, 'Atelectasis', image(32, 16), size = 4)

    assert mask.tolist() == [[False] * 4, [True, False, False, True], [True, False, False, True], [False] * 4]
