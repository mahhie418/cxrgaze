# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import os
import pathlib

import pytest

import commit

VERBOSE = (
    'feat: xxx\n'
    '\n'
    '# xxx\n'
    '# ------------------------ >8 ------------------------\n'
    '# xxx\n'
    'diff --git a/xxx b/xxx\n'
    '+xxx\n'
)

ACCEPTANCES = [
    'feat: xxx\n', 'feat!: xxx\n',
    f'{'feat: ' + 'x' * (commit.LENGTH - len('feat: '))}\n',
    'feat: xxxthe axxx\n', 'feat: xxx\n# xxx\n', VERBOSE,
    'Merge xxx\n\nxxx\n', 'Revert "xxx"\n\nxxx\n',
    'fixup! xxx\n', 'squash! xxx\n', 'amend! xxx\n'
]

REJECTIONS = [
    ('xxx\n', '"type: summary"'),
    ('feature: xxx\n', 'Unknown type "feature"'),
    ('feat(xxx): xxx\n', 'Remove the scope (xxx)'),
    ('feat: xxx the xxx\n', 'Remove the articles: the'),
    ('feat: An xxx\n', 'Remove the articles: An'),
    ('feat: xxx a xxx the xxx\n', 'Remove the articles: a, the'),
    ('feat: XXX\n', 'lower-case letter'),
    (f'{'feat: ' + 'x' * (commit.LENGTH - len('feat: '))}xxx\n', 'Shorten the subject'),
    ('feat: xxx\n\nxxx\n', 'Remove the body'),
    ('feat: xxx\n\nCo-Authored-By: xxx <xxx@xxx.xxx>\n', 'Remove the body'),
    ('# xxx\n', 'empty')
]

@pytest.mark.parametrize('message', ACCEPTANCES)
def test_commit_messages_valid(
    message: str
) -> None:

    assert commit.find(message) == []

@pytest.mark.parametrize(('message', 'expected'), REJECTIONS)
def test_commit_messages_invalid(
    message: str,
    expected: str
) -> None:

    problems = commit.find(message)

    assert any(expected in problem for problem in problems)

def test_commit_error_report() -> None:

    subject = 'feature(xxx): The ' + 'x' * commit.LENGTH
    problems = commit.find(f'{subject}\n\nxxx\n')

    assert len(problems) == 6

def test_commit_hook_acceptance(
    tmp_path: pathlib.Path
) -> None:

    file = pathlib.Path(os.path.join(tmp_path, 'COMMIT_EDITMSG'))
    file.write_text('feat: xxx\n', encoding = 'utf-8')

    assert commit.main([str(file)]) == 0

def test_commit_hook_rejection(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str]
) -> None:

    file = pathlib.Path(os.path.join(tmp_path, 'COMMIT_EDITMSG'))
    file.write_text('feat(xxx): xxx\n', encoding = 'utf-8')

    assert commit.main([str(file)]) == 1
    assert 'Remove the scope (xxx)' in capsys.readouterr().err

def test_commit_hook_argparse(
    capsys: pytest.CaptureFixture[str]
) -> None:

    with pytest.raises(SystemExit) as exception: commit.main([])

    assert exception.value.code == 2
    assert 'required: message' in capsys.readouterr().err
