# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import os
import pathlib
import tomllib

import cxrgaze.product

PYPROJECT = pathlib.Path(os.path.join(pathlib.Path(__file__).parents[2], 'pyproject.toml'))
CONTENT = tomllib.loads(PYPROJECT.read_text(encoding = 'utf-8'))['project']

def test_product_pyproject_metadata() -> None:

    assert CONTENT['name'] == cxrgaze.product.NAME
    assert CONTENT['description'] == cxrgaze.product.SUMMARY
    assert CONTENT['version'] == cxrgaze.product.VERSION
    assert cxrgaze.product.COMMAND in CONTENT['scripts']
