"""Command-line entry point."""

import argparse
import collections
import collections.abc
import concurrent.futures
import json
import os
import pathlib
import sys

import numpy
import numpy.random
import numpy.typing
import pydicom.errors
import rich.console
import rich.progress
import torch

import cxrgaze.attributes
import cxrgaze.boxes
import cxrgaze.classifier
import cxrgaze.cohort
import cxrgaze.configuration
import cxrgaze.donors
import cxrgaze.ellipses
import cxrgaze.fixations
import cxrgaze.geometry
import cxrgaze.labels
import cxrgaze.priors
import cxrgaze.product
import cxrgaze.reflacx
import cxrgaze.split
import cxrgaze.training
import cxrgaze.vindrcxr

# Conversions between two saves of the record, so that a stopped run loses little.
_BATCH = 500

# Seed of the donors that the cohort command reports; training draws them with each model's seed.
_SEED = 0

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
    cohort = commands.add_parser('cohort', help = 'write the REFLACX and VinDr-CXR cohort tables')
    cohort.set_defaults(handler = _cohort)
    conversion = commands.add_parser('convert', help = 'convert the VinDr-CXR DICOM files to JPG')
    conversion.set_defaults(handler = _convert)
    resizing = commands.add_parser('resize', help = 'pad and resize the REFLACX and VinDr-CXR images once')
    resizing.set_defaults(handler = _resize)
    training = commands.add_parser('train', help = 'train the classifier in one arm with one seed')
    training.add_argument('--arm', choices = cxrgaze.training.ARMS, required = True, help = 'gaze target of the training images')
    training.add_argument('--seed', type = int, required = True, help = 'seed of the initialisation, the order, the augmentation and the donors')
    training.add_argument('--weight', type = float, help = 'weight of the gaze alignment loss, for every arm but free')
    training.set_defaults(handler = _train)

    return parser

def _centre(
    prior: numpy.typing.NDArray[numpy.float64]
) -> str:

    if not prior.any(): return ''

    rows, columns = numpy.indices(prior.shape) + 0.5

    return f', centre ({(prior * columns).sum():.1f}, {(prior * rows).sum():.1f})'

def _cohort(
    _: argparse.Namespace
) -> int:

    try:

        settings = cxrgaze.configuration.load()
        readings = cxrgaze.reflacx.read(settings.cxrgaze_dataset_directory)
        splits = cxrgaze.split.assign(readings, generator = numpy.random.default_rng(cxrgaze.split.SEED))
        members = [reading for reading in readings if splits.get(reading.reading) == 'train' and reading.gaze]
        shuffled = cxrgaze.donors.shuffle(members, generator = numpy.random.default_rng(_SEED))
        matched = cxrgaze.donors.match(members, generator = numpy.random.default_rng(_SEED))
        ellipses = {reading.reading: cxrgaze.ellipses.read(settings.cxrgaze_dataset_directory, reading) for reading in _track(readings, 'Reading ellipses')}
        fixations = {reading.reading: cxrgaze.fixations.read(settings.cxrgaze_dataset_directory, reading) for reading in _track(readings, 'Reading fixations') if reading.gaze}
        attributes = cxrgaze.attributes.read(settings.cxrgaze_dataset_directory, readings)
        conversions = cxrgaze.vindrcxr.read(pathlib.Path(os.path.join(settings.cxrgaze_cache_directory, cxrgaze.vindrcxr.FOLDER)))
        radiographs = cxrgaze.vindrcxr.describe(settings.cxrgaze_dataset_directory, conversions)
        boxes = cxrgaze.boxes.read(settings.cxrgaze_dataset_directory, 'test')
        annotations = cxrgaze.boxes.read(settings.cxrgaze_dataset_directory, 'train')

    except (cxrgaze.configuration.ConfigurationError, cxrgaze.reflacx.REFLACXError, cxrgaze.split.SplitError, cxrgaze.donors.DonorError, cxrgaze.attributes.MIMICError, cxrgaze.vindrcxr.VinDrCXRError) as error:

        print(f'ERROR: {error}', file = sys.stderr)

        return 1

    path = cxrgaze.cohort.save(readings, splits, attributes, settings.cxrgaze_cohort_directory)
    table = cxrgaze.vindrcxr.write(radiographs, settings.cxrgaze_cohort_directory)
    phases = collections.Counter(reading.phase for reading in readings)
    groups = {name: [reading for reading in readings if splits.get(reading.reading) == name] for name in cxrgaze.split.SPLITS}
    absences = {reading.image for reading in _track(readings, 'Checking files') if not cxrgaze.reflacx.locate(settings.cxrgaze_dataset_directory, reading).is_file()}
    masks = [not cxrgaze.ellipses.draw(ellipses[reading.reading], label, reading).any() for reading in _track(readings, 'Drawing masks') for label in cxrgaze.labels.DISEASES if (reading.certainties[label] or 0) >= cxrgaze.labels.THRESHOLD]
    heatmaps = [not cxrgaze.fixations.draw(fixations[reading.reading], reading).any() for reading in _track(readings, 'Drawing heatmaps') if reading.gaze]
    images = {reading.image: attributes[reading.reading] for reading in readings}.values()
    views = collections.Counter(image.view or 'unknown' for image in images)
    sexes = collections.Counter(image.sex or 'unknown' for image in images)
    bands = collections.Counter('unknown' if image.age is None else cxrgaze.attributes.band(image.age) for image in images)
    outlines = [not cxrgaze.boxes.draw(boxes.get(radiograph.image, []), label, radiograph).any() for radiograph in _track(radiographs, 'Drawing box masks') if radiograph.split == 'test' for label in cxrgaze.labels.DISEASES if radiograph.labels[label]]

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
    print()
    print(f'{table.name}: {len(radiographs)} images ({', '.join(f'{split}: {sum(radiograph.split == split for radiograph in radiographs)}' for split in cxrgaze.vindrcxr.SPLITS)})')
    print()

    for label in cxrgaze.labels.DISEASES: print(f'{label} positives ({cxrgaze.vindrcxr.QUORUM} or more of 3 readers in train): {', '.join(f'{split} {sum(radiograph.labels[label] for radiograph in radiographs if radiograph.split == split)}' for split in cxrgaze.vindrcxr.SPLITS)}')

    print()
    print(f'boxes: {sum(map(len, boxes.values()))} in {len(boxes)} test images, masks: {len(outlines)} (test positives), empty: {sum(outlines)}')

    _priors(groups['train'], ellipses, fixations, radiographs, annotations)
    _donors(members, shuffled, matched)

    return 0

def _convert(
    _: argparse.Namespace
) -> int:

    try:

        settings = cxrgaze.configuration.load()
        sources = cxrgaze.vindrcxr.scan(settings.cxrgaze_dataset_directory)

    except (cxrgaze.configuration.ConfigurationError, cxrgaze.vindrcxr.VinDrCXRError) as error:

        print(f'ERROR: {error}', file = sys.stderr)

        return 1

    directory = pathlib.Path(os.path.join(settings.cxrgaze_cache_directory, cxrgaze.vindrcxr.FOLDER))
    conversions = cxrgaze.vindrcxr.read(directory)
    pending = [source for source in sources if source.stem not in conversions or not cxrgaze.vindrcxr.locate(directory, source).is_file()]
    failures = collections.Counter()

    for split in cxrgaze.vindrcxr.SPLITS: pathlib.Path(os.path.join(directory, split)).mkdir(parents = True, exist_ok = True)

    with concurrent.futures.ProcessPoolExecutor() as executor:

        futures = [executor.submit(cxrgaze.vindrcxr.convert, source, cxrgaze.vindrcxr.locate(directory, source)) for source in pending]

        for index, future in enumerate(_track(concurrent.futures.as_completed(futures), 'Converting files', total = len(futures)), start = 1):

            try:

                conversion = future.result()

            except (AttributeError, NotImplementedError, OSError, RuntimeError, ValueError, pydicom.errors.InvalidDicomError) as error:

                failures[type(error).__name__] += 1

                continue

            conversions[conversion.image] = conversion

            if index % _BATCH == 0: cxrgaze.vindrcxr.save(directory, conversions.values())

    path = cxrgaze.vindrcxr.save(directory, conversions.values())
    splits = collections.Counter(conversion.split for conversion in conversions.values())
    photometrics = collections.Counter(conversion.photometric for conversion in conversions.values())
    bits = collections.Counter(conversion.bits for conversion in conversions.values())

    print(f'{path.name}: {len(conversions)} images ({', '.join(f'{split}: {splits[split]}' for split in cxrgaze.vindrcxr.SPLITS)}), converted now: {len(pending) - failures.total()}')
    print()
    print(f'photometric interpretation: {', '.join(f'{name} {count}' for name, count in sorted(photometrics.items()))}')
    print(f'bits stored: {', '.join(f'{name} {count}' for name, count in sorted(bits.items()))}')

    if not failures: return 0

    print(f'ERROR: conversions failed: {', '.join(f'{name} {count}' for name, count in sorted(failures.items()))}', file = sys.stderr)

    return 1

def _donors(
    readings: list[cxrgaze.reflacx.Reading],
    shuffled: dict[str, str],
    matched: dict[str, str]
) -> None:

    patients = {reading.reading: reading.patient for reading in readings}
    patterns = {reading.reading: cxrgaze.donors.pattern(reading) for reading in readings}

    print()
    print(f'shuffled donors (seed {_SEED}): {len(shuffled)} train readings, same patient: {sum(patients[recipient] == patients[donor] for recipient, donor in shuffled.items())}')
    print(f'matched donors (seed {_SEED}): {len(matched)} train readings in {len(set(patterns.values()))} patterns, exact: {sum(patterns[recipient] == patterns[donor] for recipient, donor in matched.items())}, same patient: {sum(patients[recipient] == patients[donor] for recipient, donor in matched.items())}')

def _priors(
    readings: list[cxrgaze.reflacx.Reading],
    ellipses: dict[str, list[cxrgaze.ellipses.Ellipse]],
    fixations: dict[str, list[cxrgaze.fixations.Fixation]],
    radiographs: list[cxrgaze.vindrcxr.Image],
    annotations: dict[str, list[cxrgaze.boxes.Box]]
) -> None:

    lesions = cxrgaze.priors.lesion(readings, ellipses)
    images = [radiograph for radiograph in radiographs if radiograph.split == 'train']
    boxes = cxrgaze.priors.box(images, annotations)
    overall, specific = cxrgaze.priors.gaze(_track([reading for reading in readings if reading.gaze], 'Drawing gaze priors'), fixations)

    print()

    for label in cxrgaze.labels.DISEASES: print(f'{label} lesion prior: {sum((reading.certainties[label] or 0) >= cxrgaze.labels.THRESHOLD for reading in readings)} train readings{_centre(lesions[label])}')

    print()

    for label in cxrgaze.labels.DISEASES: print(f'{label} lesion prior (VinDr-CXR boxes): {sum(image.labels[label] for image in images)} train images{_centre(boxes[label])}')

    print()

    for label in cxrgaze.labels.DISEASES: print(f'{label} gaze prior: {sum((reading.certainties[label] or 0) >= cxrgaze.labels.THRESHOLD for reading in readings if reading.gaze)} train readings{_centre(specific[label])}')

    print(f'global gaze prior: {sum(reading.gaze for reading in readings)} train readings{_centre(overall)}')

def _resize(
    _: argparse.Namespace
) -> int:

    try:

        settings = cxrgaze.configuration.load()
        readings = cxrgaze.reflacx.read(settings.cxrgaze_dataset_directory)
        folder = pathlib.Path(os.path.join(settings.cxrgaze_cache_directory, cxrgaze.vindrcxr.FOLDER))
        radiographs = cxrgaze.vindrcxr.describe(settings.cxrgaze_dataset_directory, cxrgaze.vindrcxr.read(folder))

    except (cxrgaze.configuration.ConfigurationError, cxrgaze.reflacx.REFLACXError, cxrgaze.vindrcxr.VinDrCXRError) as error:

        print(f'ERROR: {error}', file = sys.stderr)

        return 1

    directory = pathlib.Path(os.path.join(settings.cxrgaze_cache_directory, cxrgaze.reflacx.FOLDER))
    images = {reading.image: reading for reading in readings}
    failures: list[tuple[str, str]] = []

    directory.mkdir(parents = True, exist_ok = True)

    with concurrent.futures.ProcessPoolExecutor() as executor:

        futures = {executor.submit(cxrgaze.reflacx.resize, settings.cxrgaze_dataset_directory, directory, reading): directory.name for reading in images.values()} | {executor.submit(cxrgaze.vindrcxr.resize, folder, radiograph): folder.name for radiograph in radiographs}

        for future in _track(concurrent.futures.as_completed(futures), 'Resizing images', total = len(futures)):

            try: future.result()
            except (cxrgaze.reflacx.REFLACXError, cxrgaze.vindrcxr.VinDrCXRError) as error: failures.append((futures[future], str(error)))

    for name, total in collections.Counter(futures.values()).items(): print(f'{name}: {total - sum(source == name for source, _ in failures)} of {total} images resized')

    if not failures: return 0

    for message, count in collections.Counter(message for _, message in sorted(failures)).items(): print(f'ERROR: {message}: {count}', file = sys.stderr)

    return 1

def _train(
    namespace: argparse.Namespace
) -> int:

    if (namespace.arm == 'free') != (namespace.weight is None):

        print('ERROR: Give --weight for the paired, shuffled, matched and averaged arms, and not for the free arm', file = sys.stderr)

        return 2

    weight = namespace.weight or 0.0

    try:

        settings = cxrgaze.configuration.load()
        readings = cxrgaze.reflacx.read(settings.cxrgaze_dataset_directory)
        splits = cxrgaze.split.assign(readings, generator = numpy.random.default_rng(cxrgaze.split.SEED))
        groups = {name: [reading for reading in readings if splits.get(reading.reading) == name] for name in ('train', 'validation')}
        members = [reading for reading in groups['train'] if reading.gaze]
        donors = _assign(namespace.arm, members, namespace.seed)
        fixations = {reading.reading: cxrgaze.fixations.read(settings.cxrgaze_dataset_directory, reading) for reading in _track(members, 'Reading fixations')}
        cache = pathlib.Path(os.path.join(settings.cxrgaze_cache_directory, cxrgaze.reflacx.FOLDER))
        images = {reading.reading: cxrgaze.reflacx.fetch(cache, reading) for reading in _track([*groups['train'], *groups['validation']], 'Reading images')}

    except (cxrgaze.configuration.ConfigurationError, cxrgaze.reflacx.REFLACXError, cxrgaze.split.SplitError, cxrgaze.donors.DonorError) as error:

        print(f'ERROR: {error}', file = sys.stderr)

        return 1

    heatmaps = _draw(namespace.arm, members, fixations, donors)
    blank = numpy.zeros((cxrgaze.geometry.SIZE, cxrgaze.geometry.SIZE))

    samples = {
        name: cxrgaze.training.Samples(
            images = numpy.stack([images[reading.reading] for reading in group]),
            heatmaps = numpy.stack([heatmaps.get(reading.reading, blank) for reading in group]).astype(numpy.float32),
            labels = numpy.array([[(reading.certainties[label] or 0) >= cxrgaze.labels.THRESHOLD for label in cxrgaze.labels.DISEASES] for reading in group])
        )
        for name, group in groups.items()
    }

    # Seeded and deterministic as the PyTorch notes on reproducibility advise;
    # cuBLAS reads its workspace setting when CUDA starts.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(mode = True, warn_only = True)
    torch.manual_seed(namespace.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    classifier = cxrgaze.classifier.Classifier().to(device)

    folder = pathlib.Path(os.path.join('classifier', namespace.arm, f'{weight:g}', str(namespace.seed)))
    directory = pathlib.Path(os.path.join(settings.cxrgaze_output_directory, folder))
    directory.mkdir(parents = True, exist_ok = True)

    epochs: list[cxrgaze.training.Epoch] = []

    for epoch in _track(cxrgaze.training.train(classifier, samples['train'], samples['validation'], weight = weight), 'Training', total = cxrgaze.training.EPOCHS):

        if epoch.best: torch.save(classifier.state_dict(), os.path.join(directory, 'model.pt'))

        epochs.append(epoch)

    torch.save(classifier.state_dict(), os.path.join(directory, 'last.pt'))

    history = [{'classification': epoch.classification, 'alignment': epoch.alignment, 'aurocs': dict(zip(cxrgaze.labels.DISEASES, epoch.aurocs, strict = True)), 'best': epoch.best} for epoch in epochs]
    best = max(index for index, epoch in enumerate(epochs) if epoch.best)

    pathlib.Path(os.path.join(directory, 'history.json')).write_text(json.dumps({'arm': namespace.arm, 'weight': weight, 'seed': namespace.seed, 'epochs': history}, indent = 2), encoding = 'utf-8')

    print(f'{folder.as_posix()}: arm {namespace.arm}, weight {weight:g}, seed {namespace.seed}, device {device.type}')
    print(f'readings: train {len(groups['train'])}, validation {len(groups['validation'])}, with gaze heatmaps {len(heatmaps)}')
    print()
    print(f'best epoch: {best + 1} of {len(epochs)}, validation macro AUROC: {numpy.mean(epochs[best].aurocs):.3f}')

    for label, value in zip(cxrgaze.labels.DISEASES, epochs[best].aurocs, strict = True): print(f'{label} validation AUROC: {value:.3f}')

    return 0

def _assign(
    arm: str,
    readings: list[cxrgaze.reflacx.Reading],
    seed: int
) -> dict[str, str]:

    if arm == 'shuffled': return cxrgaze.donors.shuffle(readings, generator = numpy.random.default_rng(seed))
    if arm == 'matched': return cxrgaze.donors.match(readings, generator = numpy.random.default_rng(seed))

    return {reading.reading: reading.reading for reading in readings}

def _draw(
    arm: str,
    readings: list[cxrgaze.reflacx.Reading],
    fixations: dict[str, list[cxrgaze.fixations.Fixation]],
    donors: dict[str, str]
) -> dict[str, numpy.typing.NDArray[numpy.float64]]:

    if arm == 'averaged': return dict.fromkeys(donors, cxrgaze.priors.gaze(_track(readings, 'Drawing heatmaps'), fixations)[0])

    owners = {reading.reading: reading for reading in readings}

    return {recipient: cxrgaze.fixations.draw(fixations[donor], owners[donor]) for recipient, donor in _track(donors.items(), 'Drawing heatmaps', total = len(donors))}

def _track[Item](
    items: collections.abc.Iterable[Item],
    description: str,
    *,
    total: int | None = None
) -> collections.abc.Iterable[Item]:

    console = rich.console.Console(stderr = True)

    return rich.progress.track(items, description = description, total = total, console = console, transient = True, disable = not console.is_terminal)
