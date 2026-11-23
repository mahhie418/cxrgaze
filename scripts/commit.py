# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Checks that a commit message follows the conventions of this project."""

import argparse
import pathlib
import re
import sys
import typing

# Same as the type-enum rule of @commitlint/config-conventional:
# https://github.com/conventional-changelog/commitlint/tree/master/%40commitlint/config-conventional
CATEGORIES = ('build', 'chore', 'ci', 'docs', 'feat', 'fix', 'perf', 'refactor', 'revert', 'style', 'test')

# GitHub truncates longer subjects with an ellipsis.
LENGTH = 72

# `git commit --verbose` writes the diff below this line; it is not part of the message.
SCISSORS = '# ------------------------ >8 ------------------------'
PREFIXES = ('Merge ', 'Revert "', 'amend! ', 'fixup! ', 'squash! ')
SUBJECT = re.compile(r'(?P<type>\w+)(?P<scope>\([^)]*\))?!?: (?P<summary>\S.*)')
ARTICLES = re.compile(r'\b(?:a|an|the)\b', re.IGNORECASE)

def find(
    message: str
) -> list[str]:

    """Lists every convention that a commit message breaks.

    Args:
        message: Contents of the commit message file as Git wrote it,
                 including comment lines and any diff below the scissors line.

    Returns:
        One explanation for each broken convention;
        empty when the message is valid.
    """

    if not (lines := _extract(message)): return ['The commit message is empty']
    if lines[0].startswith(PREFIXES): return []

    return [*_verify(lines, mode = 'subject'), *_verify(lines, mode = 'body')]

def main(
    arguments: list[str] | None = None
) -> int:

    """Checks the commit message file that pre-commit passes.

    Args:
        arguments: Command-line arguments without the program name.
                   When None, the arguments of the current process are used.

    Returns:
        The exit status of the command.

    Raises:
        SystemExit: argparse handled the arguments itself:
                    it printed help (status 0) or a usage error (status 2).
    """

    parser = argparse.ArgumentParser(description = 'Check a commit message against the project conventions.')
    parser.add_argument('message', type = pathlib.Path, help = 'file that holds the message')

    namespace = parser.parse_args(arguments)
    message = typing.cast(pathlib.Path, namespace.message).read_text(encoding = 'utf-8')

    for problem in (problems := find(message)): sys.stderr.write(f'{problem}\n')

    return 1 if problems else 0

def _extract(
    message: str
) -> list[str]:

    lines: list[str] = []

    for line in message.splitlines():

        if line == SCISSORS: break
        if not line.startswith('#'): lines.append(line.rstrip())

    while lines and not lines[0]: del lines[0]
    while lines and not lines[-1]: del lines[-1]

    return lines

def _verify(
    lines: list[str],
    *,
    mode: typing.Literal['subject', 'body']
) -> list[str]:

    match mode:

        case 'subject':

            subject = lines[0]

            if (match := SUBJECT.fullmatch(subject)) is None: return ['Write the subject as "type: summary", such as "feat: add gaze heatmaps"']

            category, scope, summary = match.group('type', 'scope', 'summary')
            problems: list[str] = []

            if len(subject) > LENGTH: problems.append(f'Shorten the subject to {LENGTH} characters or fewer')
            if category not in CATEGORIES: problems.append(f'Unknown type "{category}"; use {', '.join(CATEGORIES)}')
            if scope: problems.append(f'Remove the scope {scope}; scopes are not used')
            if summary[0].isupper(): problems.append('Start the summary with a lower-case letter')
            if (articles := ARTICLES.findall(summary)): problems.append(f'Remove the articles: {', '.join(articles)}')

            return problems

        case 'body':

            if any(lines[1:]): return ['Remove the body and trailers; only the subject is used']

            return []

if __name__ == '__main__':

    raise SystemExit(main())
