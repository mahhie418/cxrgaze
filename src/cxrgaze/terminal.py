"""Command-line entry point."""

import argparse
import collections
import collections.abc
import sys

import numpy.random
import rich.console
import rich.progress

import cxrgaze.attributes
import cxrgaze.cohort
import cxrgaze.configuration
import cxrgaze.ellipses
import cxrgaze.fixations
import cxrgaze.labels
import cxrgaze.product
import cxrgaze.reflacx
import cxrgaze.split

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
        splits = cxrgaze.split.assign(readings, generator = numpy.random.default_rng(cxrgaze.split.SEED))
        ellipses = {reading.reading: cxrgaze.ellipses.read(settings.cxrgaze_dataset_directory, reading) for reading in _track(readings, 'Reading ellipses')}
        fixations = {reading.reading: cxrgaze.fixations.read(settings.cxrgaze_dataset_directory, reading) for reading in _track(readings, 'Reading fixations') if reading.gaze}
        attributes = cxrgaze.attributes.read(settings.cxrgaze_dataset_directory, readings)

    except (cxrgaze.configuration.ConfigurationError, cxrgaze.reflacx.REFLACXError, cxrgaze.split.SplitError, cxrgaze.attributes.MIMICError) as error:

        print(f'ERROR: {error}', file = sys.stderr)

        return 1

    path = cxrgaze.cohort.save(readings, splits, attributes, settings.cxrgaze_cohort_directory)
    phases = collections.Counter(reading.phase for reading in readings)
    groups = {name: [reading for reading in readings if splits.get(reading.reading) == name] for name in cxrgaze.split.SPLITS}
    absences = {reading.image for reading in _track(readings, 'Checking files') if not cxrgaze.reflacx.locate(settings.cxrgaze_dataset_directory, reading).is_file()}
    masks = [not cxrgaze.ellipses.draw(ellipses[reading.reading], label, reading).any() for reading in _track(readings, 'Drawing masks') for label in cxrgaze.labels.DISEASES if (reading.certainties[label] or 0) >= cxrgaze.labels.THRESHOLD]
    heatmaps = [not cxrgaze.fixations.draw(fixations[reading.reading], reading).any() for reading in _track(readings, 'Drawing heatmaps') if reading.gaze]
    images = {reading.image: attributes[reading.reading] for reading in readings}.values()
    views = collections.Counter(image.view or 'unknown' for image in images)
    sexes = collections.Counter(image.sex or 'unknown' for image in images)
    bands = collections.Counter('unknown' if image.age is None else cxrgaze.attributes.band(image.age) for image in images)

    print(f'{path.name}: {len(readings)} readings ({', '.join(f'phase {phase}: {count}' for phase, count in sorted(phases.items()))})')
    print(f'patients: {len({reading.patient for reading in readings})}, images: {len({reading.image for reading in readings})}, missing JPG files: {len(absences)}')
    print()
    print(f'images by view: {', '.join(f'{name} {count}' for name, count in sorted(views.items()))}')
    print(f'images by sex: {', '.join(f'{name} {sexes[name]}' for name in (*cxrgaze.attributes.SEXES, 'unknown'))}')
    print(f'images by age band: {', '.join(f'{name} {bands[name]}' for name in (*cxrgaze.attributes.BANDS, 'unknown'))}')
    print()
    print(f'phase {cxrgaze.reflacx.MAIN} readings (patients): {', '.join(f'{name} {len(members)} ({len({reading.patient for reading in members})})' for name, members in groups.items())}')
    print()

    for label in cxrgaze.labels.DISEASES: print(f'{label} positives (certainty >= {cxrgaze.labels.THRESHOLD}): {', '.join(f'{name} {sum((reading.certainties[label] or 0) >= cxrgaze.labels.THRESHOLD for reading in members)}' for name, members in groups.items())}')

    print()
    print(f'ellipses: {sum(map(len, ellipses.values()))} in {len(ellipses)} readings, masks: {len(masks)} (primary positives, certainty >= {cxrgaze.labels.THRESHOLD}), empty: {sum(masks)}')
    print(f'fixations: {sum(map(len, fixations.values()))} in {len(fixations)} readings, heatmaps: {len(heatmaps)}, empty: {sum(heatmaps)}')

    return 0

def _track(
    readings: collections.abc.Sequence[cxrgaze.reflacx.Reading],
    description: str
) -> collections.abc.Iterable[cxrgaze.reflacx.Reading]:

    console = rich.console.Console(stderr = True)

    return rich.progress.track(readings, description = description, console = console, transient = True, disable = not console.is_terminal)
