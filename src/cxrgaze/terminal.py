"""Command-line entry point."""

import argparse
import collections
import collections.abc
import sys

import rich.console
import rich.progress

import cxrgaze.cohort
import cxrgaze.configuration
import cxrgaze.labels
import cxrgaze.product
import cxrgaze.reflacx

def main(
    arguments: list[str] | None = None
) -> int:

    """Runs the command.

    Args:
        arguments: Command-line arguments without the program name.
                   When None, the arguments of the current process are used.

    Returns:
        The exit status of the command.

    Raises:
        SystemExit: argparse handled the arguments itself:
                    it printed help or the version (status 0), or a usage error (status 2).
    """

    parser = _build()
    namespace = parser.parse_args(arguments)

    return namespace.handler(namespace)

def _build() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(prog = cxrgaze.product.COMMAND, description = cxrgaze.product.SUMMARY)
    parser.add_argument('--version', action = 'version', version = f'%(prog)s {cxrgaze.product.VERSION}')

    commands = parser.add_subparsers(title = 'commands', metavar = '<command>', required = True)
    cohort = commands.add_parser('cohort', help = 'write the REFLACX cohort table')
    cohort.set_defaults(handler = _cohort)

    return parser

def _cohort(
    _: argparse.Namespace
) -> int:

    try:

        settings = cxrgaze.configuration.load()
        readings = cxrgaze.reflacx.read(settings.cxrgaze_dataset_directory)

    except (cxrgaze.configuration.ConfigurationError, cxrgaze.reflacx.REFLACXError) as error:

        print(f'ERROR: {error}', file = sys.stderr)

        return 1

    path = cxrgaze.cohort.save(readings, settings.cxrgaze_cohort_directory)
    phases = collections.Counter(reading.phase for reading in readings)
    positives = {label: sum((reading.certainties[label] or 0) >= cxrgaze.labels.THRESHOLD for reading in readings if reading.phase == cxrgaze.reflacx.MAIN) for label in cxrgaze.labels.DISEASES}
    absences = {reading.image for reading in _track(readings, 'Checking files') if not cxrgaze.reflacx.locate(settings.cxrgaze_dataset_directory, reading).is_file()}

    print(f'{path.name}: {len(readings)} readings ({', '.join(f'phase {phase}: {count}' for phase, count in sorted(phases.items()))})')
    print(f'patients: {len({reading.patient for reading in readings})}, images: {len({reading.image for reading in readings})}, missing JPG files: {len(absences)}')
    print()
    print(f'phase {cxrgaze.reflacx.MAIN} positives (certainty >= {cxrgaze.labels.THRESHOLD}): {', '.join(f'{label} {count}' for label, count in positives.items())}')

    return 0

def _track(
    readings: collections.abc.Sequence[cxrgaze.reflacx.Reading],
    description: str
) -> collections.abc.Iterable[cxrgaze.reflacx.Reading]:

    console = rich.console.Console(stderr = True)

    return rich.progress.track(readings, description = description, console = console, transient = True, disable = not console.is_terminal)
