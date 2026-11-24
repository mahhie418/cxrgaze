# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import os
import pathlib

import cxrgaze.export

def test_export_aggregate_copies(
    tmp_path: pathlib.Path
) -> None:

    folder = pathlib.Path(os.path.join(tmp_path, 'evaluation', 'test', 'rows'))
    folder.mkdir(parents = True)

    pathlib.Path(os.path.join(folder.parent, 'localisation.csv')).write_text('xxx', encoding = 'utf-8')
    pathlib.Path(os.path.join(folder, 'pairs.csv')).write_text('xxx', encoding = 'utf-8')

    copies = cxrgaze.export.collect(tmp_path)

    assert [copy.relative_to(tmp_path).as_posix() for copy in copies] == ['export/evaluation/test/localisation.csv']
    assert pathlib.Path(os.path.join(tmp_path, 'export', 'README.md')).read_text(encoding = 'utf-8') == cxrgaze.export.README

def test_export_rows_exclusion(
    tmp_path: pathlib.Path
) -> None:

    folder = pathlib.Path(os.path.join(tmp_path, 'analysis', 'external', 'rows'))
    folder.mkdir(parents = True)

    pathlib.Path(os.path.join(folder, 'pairs.csv')).write_text('xxx', encoding = 'utf-8')

    assert cxrgaze.export.collect(tmp_path) == []
    assert not pathlib.Path(os.path.join(tmp_path, 'export', 'analysis')).exists()
