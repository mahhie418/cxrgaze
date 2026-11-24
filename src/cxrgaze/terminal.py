# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Command-line entry point."""

import argparse
import bisect
import collections
import collections.abc
import concurrent.futures
import csv
import dataclasses
import datetime
import functools
import itertools
import json
import math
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
import cxrgaze.bootstrap
import cxrgaze.boxes
import cxrgaze.classification
import cxrgaze.classifier
import cxrgaze.cohort
import cxrgaze.configuration
import cxrgaze.diagnosis
import cxrgaze.donors
import cxrgaze.ellipses
import cxrgaze.evaluation
import cxrgaze.explanations
import cxrgaze.export
import cxrgaze.fixations
import cxrgaze.geometry
import cxrgaze.labels
import cxrgaze.localisation
import cxrgaze.priors
import cxrgaze.product
import cxrgaze.reflacx
import cxrgaze.split
import cxrgaze.training
import cxrgaze.vindrcxr

# Conversions between two saves of the record, so that a stopped run loses little.
_BATCH = 500

# Seed of the donors that the cohort command reports, of the augmentation that the check command
# draws and of the draws of the analyse command; training draws the first two with each model's
# seed.
_SEED = 0

# Gaze weight and seeds of the main runs: the weight fixed from the pilot, and seeds 1 to 10
# (seed 0 served only the pilot).
_WEIGHT = 0.3
_SEEDS = tuple(range(1, 11))

# Checkpoints of each run: the best validation epoch and the last epoch.
_CHECKPOINTS = ('model', 'last')

# The provisional model whose classification AUROC on VinDr-CXR train checks the preprocessing
# before the external test: the arm, the weight and the seed of a pilot run.
_PROVISIONAL = ('paired', _WEIGHT, 0)

# Sets that the evaluate command scores: REFLACX validation, the REFLACX test, the VinDr-CXR test
# and the images of the REFLACX phases that every radiologist read, without the patients of
# training and validation. The two test sets each get their own minimum detectable effect.
_TARGETS = ('validation', 'test', 'external', 'readers')
_TESTS = ('test', 'external')

# Folder of the evaluations under the output directory, its folder of per-image rows, which
# never leave the server, and the thresholds that validation chooses for the test sets.
_EVALUATION = 'evaluation'
_ROWS = 'rows'
_THRESHOLDS = 'thresholds.json'

# REFLACX certainties of the reference masks: the primary threshold and the sensitivity
# analysis at Suspicious for or Probably (about 75 %).
_CERTAINTIES = (cxrgaze.labels.THRESHOLD, 4)

# Localisation scores in the tables, by the names of cxrgaze.localisation.score.
_METRICS = ('auc', 'pa', 'box', 'outside', 'plain', *(f'iou {threshold:g}' for threshold in cxrgaze.localisation.THRESHOLDS), 'hit')

# Localisation scores in the tables of disease means, with iou at each disease's chosen IoU
# threshold, and the scores in the printed summary.
_COLUMNS = ('auc', 'pa', 'box', 'outside', 'plain', 'iou', 'hit')
_SUMMARY = ('auc', 'plain', 'iou', 'hit')

# Pairs per scoring task of the process pool, so that a task carries a few megabytes.
_CHUNK = 16

# Folder of the analyses under the output directory, and the record of the minimum detectable
# effect that the analysis of validation writes and the evaluation of each test set requires.
_ANALYSIS = 'analysis'
_EFFECT = 'mde.json'

# Folder of the diagnostics under the output directory.
_DIAGNOSIS = 'diagnosis'

# Attributes of the image that the balance command compares between each reading and its donor: the
# view position, the sex and the age band.
_TRAITS = ('view', 'sex', 'age')

# Contrasts of the diagnostics, each an arm minus another: the positive control against the gaze-free
# arm, which it should beat if the alignment can carry locations into the maps, and against the paired
# arm with the gaze on every reading or only on the readings with ellipses; then that positive paired
# arm against the gaze-free, the positive matched and the paired arms.
_COMPARISONS = (
    ('ellipse', 'free'),
    ('ellipse', 'paired'),
    ('ellipse', 'positive paired'),
    ('positive paired', 'free'),
    ('positive paired', 'positive matched'),
    ('positive paired', 'paired')
)

# Localisation scores that the probe command records for each pair, by the names of
# cxrgaze.localisation.score, and the scores that it bootstraps, with iou at each disease's IoU
# threshold from validation, each with the label of its printed summary.
_MEASURES = ('auc', 'smoothed', 'cross-fitted', 'plain', *(f'iou {threshold:g}' for threshold in cxrgaze.localisation.THRESHOLDS), 'hit', 'mass', 'peak')
_LABELS = {'auc': 'lesion-prior AUC.', 'smoothed': 'smoothed-prior AUC.', 'cross-fitted': 'cross-fitted-prior AUC.', 'plain': 'plain AUC.', 'iou': 'mIoU.', 'hit': 'hit rate', 'mass': 'mass outside the prior', 'peak': 'maxima outside the prior'}

# Hypotheses on each test set in their fixed order, each a map source minus another: the paired
# arm against the matched, the shuffled and the averaged arms. The first gives the minimum
# detectable effect.
_HYPOTHESES = (('paired', 'matched'), ('paired', 'shuffled'), ('paired', 'averaged'))

# Secondary hypothesis on each test set, set from validation before either test set was scored:
# the first hypothesis's contrast in the AUROC of this disease.
_SECONDARY = 'Lung nodule or mass'

# Subgroups of the pairs of each test set that the analyse command reports the hypotheses in:
# tertiles of the lesion size and of the lesion typicality (cxrgaze.evaluation.describe), cut on
# the REFLACX training masks of each disease, then, on REFLACX only, the view position, the sex
# and the age band.
_TERTILES = {'size': ('small', 'medium', 'large'), 'typicality': ('atypical', 'intermediate', 'typical')}

# Pairs of each test set that the failure analysis singles out beside all of them, by the mean over
# seeds at the model checkpoint: those with the lowest primary score of the paired arm, and those with
# the largest paired - matched difference in each direction.
_LOWEST = 100
_EXTREMES = 20

# Contrasts that the analyse command reports: the hypotheses, each gaze arm against the gaze-free
# arm, the paired arm against the static gaze priors, and on the multi-reader phases the human
# reference against the gaze prior of the disease.
_CONTRASTS = (
    *_HYPOTHESES,
    ('paired', 'free'),
    ('shuffled', 'free'),
    ('matched', 'free'),
    ('averaged', 'free'),
    ('paired', 'gaze prior'),
    ('paired', 'global gaze prior'),
    ('human', 'gaze prior')
)

# Diseases that the sensitivity means leave out in turn: pneumothorax, whose few positives carry
# the largest share of the sampling variance of the mean over diseases, and pleural abnormality,
# which maps different labels in the two datasets (effusion with other pleural findings in
# REFLACX, effusion with thickening in VinDr-CXR).
_EXCLUSIONS = ('Pneumothorax', 'Pleural abnormality')

# Replicates per task of the process pool that bootstraps the AUROC, so that a task takes seconds.
_PORTION = 100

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
    conversion = commands.add_parser('convert', help = 'convert the VinDr-CXR DICOM. files to JPG.')
    conversion.set_defaults(handler = _convert)
    resizing = commands.add_parser('resize', help = 'pad and resize the REFLACX and VinDr-CXR images once')
    resizing.set_defaults(handler = _resize)
    training = commands.add_parser('train', help = 'train the classifier in one arm with one seed')
    training.add_argument('--arm', choices = (*cxrgaze.training.ARMS, cxrgaze.training.CONTROL), required = True, help = 'gaze target of the training images, or ellipse for the positive control')
    training.add_argument('--seed', type = int, required = True, help = 'seed of the initialisation, the order, the augmentation and the donors')
    training.add_argument('--weight', type = float, help = 'weight of the gaze alignment loss, for every arm but free')
    training.add_argument('--positive', action = 'store_true', help = 'keep the gaze target only on the readings with an ellipse of a primary disease, for the paired and matched arms')
    training.set_defaults(handler = _train)
    checking = commands.add_parser('check', help = 'check the padding, the augmentation and a provisional model')
    checking.set_defaults(handler = _check)
    evaluation = commands.add_parser('evaluate', help = 'score the main runs and the static maps on validation or on a test set')
    evaluation.add_argument('target', choices = _TARGETS, help = 'validation, the REFLACX test (test), the VinDr-CXR test (external) or the REFLACX phases that every radiologist read (readers); each set but validation once, after the analysis of validation')
    evaluation.set_defaults(handler = _evaluate)
    analysis = commands.add_parser('analyse', help = 'bootstrap the scores of an evaluation into means and contrasts with intervals')
    analysis.add_argument('target', choices = _TARGETS, help = 'validation, the REFLACX test (test), the VinDr-CXR test (external) or the REFLACX phases that every radiologist read (readers), once evaluated')
    analysis.set_defaults(handler = _analyse)
    diagnosis = commands.add_parser('diagnose', help = 'check on validation whether the gaze reaches the maps that the evaluation scores')
    diagnosis.set_defaults(handler = _diagnose)
    probing = commands.add_parser('probe', help = 'score the main runs, the control arms and the static maps on a set again, beside its evaluation, for exploratory checks')
    probing.add_argument('target', choices = _TARGETS, help = 'validation, the REFLACX test (test), the VinDr-CXR test (external) or the REFLACX phases that every radiologist read (readers), with validation evaluated')
    probing.set_defaults(handler = _probe)
    balancing = commands.add_parser('balance', help = 'compare the donors of the shuffled and matched arms with their readings for every seed')
    balancing.set_defaults(handler = _balance)
    profiling = commands.add_parser('profile', help = 'count the parameters and multiply-accumulate operations of the classifier and time its explanation maps of one image')
    profiling.set_defaults(handler = _profile)
    exporting = commands.add_parser('export', help = 'copy the aggregates of every evaluation and analysis, without their per-image rows, into one folder')
    exporting.set_defaults(handler = _export)

    return parser

def _agreement(
    donors: dict[str, str],
    patterns: dict[str, tuple[bool, ...]],
    traits: dict[str, dict[str, str | None]]
) -> dict[str, float]:

    distances = [sum(mine != theirs for mine, theirs in zip(patterns[recipient], patterns[donor], strict = True)) for recipient, donor in donors.items()]
    agreements = {name: [traits[recipient][name] == traits[donor][name] for recipient, donor in donors.items() if traits[recipient][name] and traits[donor][name]] for name in _TRAITS}

    return {'exact': float(numpy.mean([distance == 0 for distance in distances])), 'distance': float(numpy.mean(distances)), **{name: float(numpy.mean(values)) if values else math.nan for name, values in agreements.items()}}

def _analyse(
    namespace: argparse.Namespace
) -> int:

    try:

        settings = cxrgaze.configuration.load()
        output = settings.cxrgaze_output_directory
        records = list(csv.DictReader(_read(output, namespace.target, _ROWS, 'pairs.csv').splitlines()))
        outcomes = list(csv.DictReader(_read(output, namespace.target, _ROWS, 'predictions.csv').splitlines()))
        thresholds = {str(label): float(value) for label, value in json.loads(_read(output, 'validation', _THRESHOLDS))['iou'].items()}
        tallies = {target: collections.Counter(pair.disease for pair in _gather(settings, target)[2] if pair.certainty in (cxrgaze.labels.THRESHOLD, None)) for target in _TESTS} if namespace.target == 'validation' else {}
        effects = _effect(output) if namespace.target in _TESTS else {}
        bands = _bands(settings, namespace.target) if namespace.target in _TESTS else {}

    except (cxrgaze.configuration.ConfigurationError, cxrgaze.evaluation.EvaluationError, cxrgaze.reflacx.REFLACXError, cxrgaze.split.SplitError, cxrgaze.attributes.MIMICError, cxrgaze.vindrcxr.VinDrCXRError) as error:

        print(f'ERROR: {error}', file = sys.stderr)

        return 1

    patients = sorted({row['patient'] for row in outcomes})
    draws = cxrgaze.bootstrap.draw(len(patients), len(_SEEDS), cxrgaze.bootstrap.REPLICATES, generator = numpy.random.default_rng(_SEED))
    averages = _localisation(records, patients, draws, thresholds, _COLUMNS) | _discrimination(outcomes, patients, draws)
    rows = _estimates(averages, _CONTRASTS)
    primary = str(cxrgaze.labels.THRESHOLD) if any(row['certainty'] for row in records) else ''

    directory = pathlib.Path(os.path.join(output, _ANALYSIS, namespace.target))
    directory.mkdir(parents = True, exist_ok = True)

    _write(pathlib.Path(os.path.join(directory, 'estimates.csv')), rows)

    detections = _detect(directory, averages, records, tallies) if tallies else {}
    hypotheses = _sequence(directory, averages, primary, effects[namespace.target]) if effects else []
    subgroups = _subgroups(directory, records, patients, draws, bands) if bands else []
    failures = _failures(directory, records, bands) if bands else []

    print(f'{_ANALYSIS}/{namespace.target}: {len(patients)} patients, {len(_SEEDS)} seeds, {cxrgaze.bootstrap.REPLICATES} replicates (seed {_SEED}), intervals at {cxrgaze.bootstrap.COVERAGE:.0%}')
    print()

    for estimand, checkpoint in dict.fromkeys((row['estimand'], row['checkpoint']) for row in rows if ' - ' in str(row['estimand'])):

        summaries = [f'{'AUROC.' if row['metric'] == 'auroc' else 'lesion-prior AUC.'} {row['estimate']:+.3f} ({row['lower']:+.3f} to {row['upper']:+.3f}), SE. {row['error']:.3f} (patients {row['patients']:.3f}, seeds {row['seeds']:.3f})' for row in rows if (row['estimand'], row['checkpoint']) == (estimand, checkpoint) and row['metric'] in ('auc', 'auroc') and row['certainty'] in (primary, '') and not row['disease'] and not row['excluded']]

        print(f'{estimand}{f', {checkpoint}' if checkpoint else ''}: {'; '.join(summaries)}')

    if detections:

        print()
        print(f'minimum detectable effect of {' - '.join(_HYPOTHESES[0])} at {cxrgaze.bootstrap.POWER:.0%} power: {', '.join(f'{target} {detection.effect:.3f} (SE. {detection.error:.3f}: patients {detection.patients:.3f}, seeds {detection.seeds:.3f})' for target, detection in detections.items())}')

    if hypotheses: print()

    for row in hypotheses: print(f'{row['hypothesis']} {row['contrast']}{f', {row['disease']}' if row['disease'] else ''}: {'AUROC.' if row['metric'] == 'auroc' else 'lesion-prior AUC.'} {row['estimate']:+.3f} ({row['lower']:+.3f} to {row['upper']:+.3f}), {row['status']}, {'success' if row['success'] else 'no success'}{f', {row['verdict']} ({row['effect']:.3f})' if row['verdict'] else ''}')

    if subgroups: print()

    for name in dict.fromkeys(row['subgroup'] for row in subgroups): print(f'{' - '.join(_HYPOTHESES[0])} by {name}: {', '.join(f'{row['level']} {row['estimate']:+.3f} ({row['lower']:+.3f} to {row['upper']:+.3f}; {row['pairs']} pairs)' for row in subgroups if row['subgroup'] == name and row['estimand'] == ' - '.join(_HYPOTHESES[0]))}')

    totals = [row for row in failures if not row['subgroup']]

    if totals: print()

    for selection in dict.fromkeys(row['selection'] for row in totals): print(f'failures, {selection} ({next(row['pairs'] for row in totals if row['selection'] == selection)} pairs): {'; '.join(f'{row['arm']} {', '.join(f'{category} {row[category]:.0%}' for category in cxrgaze.evaluation.CATEGORIES)}' for row in totals if row['selection'] == selection)}')

    return 0

def _balance(
    _: argparse.Namespace
) -> int:

    try:

        settings = cxrgaze.configuration.load()
        readings = cxrgaze.reflacx.read(settings.cxrgaze_dataset_directory)
        splits = cxrgaze.split.assign(readings, generator = numpy.random.default_rng(cxrgaze.split.SEED))
        members = [reading for reading in readings if splits.get(reading.reading) == 'train' and reading.gaze]
        assignments = {(arm, seed): _assign(arm, members, seed) for arm in ('shuffled', 'matched') for seed in _SEEDS}
        attributes = cxrgaze.attributes.read(settings.cxrgaze_dataset_directory, members)

    except (cxrgaze.configuration.ConfigurationError, cxrgaze.reflacx.REFLACXError, cxrgaze.split.SplitError, cxrgaze.donors.DonorError, cxrgaze.attributes.MIMICError) as error:

        print(f'ERROR: {error}', file = sys.stderr)

        return 1

    patterns = {reading.reading: cxrgaze.donors.pattern(reading) for reading in members}
    fallbacks = {'shuffled': 0, 'matched': len(cxrgaze.donors.fallbacks(members))}
    traits = {reading: {'view': attribute.view or None, 'sex': attribute.sex, 'age': None if attribute.age is None else cxrgaze.attributes.band(attribute.age)} for reading, attribute in attributes.items()}
    measures = {key: _agreement(donors, patterns, traits) for key, donors in assignments.items()}
    rows = [{'arm': arm, 'seed': seed, 'readings': len(members), 'fallbacks': fallbacks[arm], **values} for (arm, seed), values in measures.items()]

    directory = pathlib.Path(os.path.join(settings.cxrgaze_output_directory, _DIAGNOSIS, 'train'))
    directory.mkdir(parents = True, exist_ok = True)

    _write(pathlib.Path(os.path.join(directory, 'donors.csv')), rows)

    print(f'{_DIAGNOSIS}/train: {len(members)} train readings with gaze, seeds {_SEEDS[0]} to {_SEEDS[-1]}')
    print()

    for arm, count in fallbacks.items():

        means = {name: float(numpy.mean([values[name] for (source, _), values in measures.items() if source == arm])) for name in ('exact', 'distance', *_TRAITS)}

        print(f'{arm} donors: fallbacks {count}; means over seeds: same diseases {means['exact']:.1%} (Hamming distance {means['distance']:.2f}), same view {means['view']:.1%}, sex {means['sex']:.1%}, age band {means['age']:.1%}')

    return 0

def _bands(
    settings: cxrgaze.configuration.Settings,
    target: str
) -> dict[tuple[str, str, str], dict[str, str]]:

    dataset = settings.cxrgaze_dataset_directory
    readings = cxrgaze.reflacx.read(dataset)
    splits = cxrgaze.split.assign(readings, generator = numpy.random.default_rng(cxrgaze.split.SEED))
    train = [reading for reading in readings if splits.get(reading.reading) == 'train']
    ellipses = {reading.reading: cxrgaze.ellipses.read(dataset, reading) for reading in _track(train, 'Reading ellipses')}
    priors = cxrgaze.priors.lesion(train, ellipses)
    masks = {label: [(reading, mask) for reading in train if (reading.certainties[label] or 0) >= cxrgaze.labels.THRESHOLD and (mask := cxrgaze.ellipses.draw(ellipses[reading.reading], label, reading)).any()] for label in cxrgaze.labels.DISEASES}
    measures = {label: [cxrgaze.evaluation.describe(mask, cxrgaze.geometry.region(reading.width, reading.height), priors[label], members = len(items)) for reading, mask in items] for label, items in masks.items() if len(items) > 1}
    cuts = {label: [tuple(float(cut) for cut in numpy.quantile([measure[position] for measure in values], (1 / 3, 2 / 3))) for position in range(len(_TERTILES))] for label, values in measures.items()}
    gathered = _gather(settings, target)
    samples, pairs = gathered[0], gathered[2]
    attributes = cxrgaze.attributes.read(dataset, [reading for reading in readings if splits.get(reading.reading) == target]) if target == 'test' else {}

    bands = {}

    for pair in pairs:

        if pair.certainty not in (cxrgaze.labels.THRESHOLD, None) or pair.disease not in cuts: continue

        sample = samples[pair.sample].sample
        levels = {name: names[bisect.bisect_right(cuts[pair.disease][position], value)] for position, ((name, names), value) in enumerate(zip(_TERTILES.items(), cxrgaze.evaluation.describe(pair.mask, pair.region, pair.priors['auc']), strict = True))}

        if sample in attributes:

            view, sex, age = attributes[sample].view, attributes[sample].sex, attributes[sample].age
            levels |= {name: value for name, value in (('view', view), ('sex', sex), ('age', None if age is None else cxrgaze.attributes.band(age))) if value}

        bands[sample, pair.disease, '' if pair.certainty is None else str(pair.certainty)] = levels

    return bands

def _box(
    radiographs: list[cxrgaze.vindrcxr.Image],
    annotations: dict[str, list[cxrgaze.boxes.Box]]
) -> None:

    shares = {label: [] for label in cxrgaze.labels.DISEASES}

    for radiograph in _track(radiographs, 'Drawing box masks'):

        window = cxrgaze.geometry.window(radiograph.width, radiograph.height)

        for label, group in itertools.product(cxrgaze.labels.DISEASES, cxrgaze.boxes.group(annotations.get(radiograph.image, [])).values()):

            if radiograph.labels[label] and (mask := cxrgaze.boxes.draw(group, label, radiograph)).any(): shares[label].append(float((~window[mask]).mean()))

    print()

    for label in cxrgaze.labels.DISEASES: print(f'{label} box masks cut by the crop: {sum(share > 0 for share in shares[label])} of {len(shares[label])} reader masks on train positives, mean {numpy.mean(shares[label]):.1%} of each')

def _centre(
    prior: numpy.typing.NDArray[numpy.float64]
) -> str:

    if not prior.any(): return ''

    grid = numpy.indices(prior.shape) + 0.5
    rows, columns = grid[0, :, :], grid[1, :, :]

    return f', centre ({(prior * columns).sum():.1f}, {(prior * rows).sum():.1f})'

def _check(
    _: argparse.Namespace
) -> int:

    try:

        settings = cxrgaze.configuration.load()
        readings = cxrgaze.reflacx.read(settings.cxrgaze_dataset_directory)
        splits = cxrgaze.split.assign(readings, generator = numpy.random.default_rng(cxrgaze.split.SEED))
        groups = {name: [reading for reading in readings if splits.get(reading.reading) == name] for name in ('train', 'validation')}
        ellipses = {reading.reading: cxrgaze.ellipses.read(settings.cxrgaze_dataset_directory, reading) for reading in _track(groups['train'], 'Reading ellipses')}
        fixations = {reading.reading: cxrgaze.fixations.read(settings.cxrgaze_dataset_directory, reading) for reading in _track(groups['train'], 'Reading fixations') if reading.gaze}
        folder = pathlib.Path(os.path.join(settings.cxrgaze_cache_directory, cxrgaze.vindrcxr.FOLDER))
        radiographs = [radiograph for radiograph in cxrgaze.vindrcxr.describe(settings.cxrgaze_dataset_directory, cxrgaze.vindrcxr.read(folder)) if radiograph.split == 'train']
        annotations = cxrgaze.boxes.read(settings.cxrgaze_dataset_directory, 'train')
        cache = pathlib.Path(os.path.join(settings.cxrgaze_cache_directory, cxrgaze.reflacx.FOLDER))
        members = [*groups['train'], *groups['validation']]
        padded = (numpy.stack([cxrgaze.reflacx.fetch(cache, reading) for reading in _track(members, 'Reading images')]), numpy.stack([cxrgaze.vindrcxr.fetch(folder, radiograph) for radiograph in _track(radiographs, 'Reading VinDr-CXR images')]))

    except (cxrgaze.configuration.ConfigurationError, cxrgaze.reflacx.REFLACXError, cxrgaze.split.SplitError, cxrgaze.vindrcxr.VinDrCXRError) as error:

        print(f'ERROR: {error}', file = sys.stderr)

        return 1

    arm, weight, seed = _PROVISIONAL
    path = pathlib.Path(os.path.join(settings.cxrgaze_output_directory, _folder(arm, weight, seed), 'model.pt'))

    if not path.is_file():

        print(f'ERROR: The provisional model is missing; run cxrgaze train --arm {arm} --seed {seed} --weight {weight:g} first', file = sys.stderr)

        return 1

    try:

        cropped = _crop(settings.cxrgaze_dataset_directory, members, folder, radiographs)

    except (cxrgaze.reflacx.REFLACXError, cxrgaze.vindrcxr.VinDrCXRError) as error:

        print(f'ERROR: {error}', file = sys.stderr)

        return 1

    heatmaps = {reading.reading: cxrgaze.fixations.draw(fixations[reading.reading], reading) for reading in _track(groups['train'], 'Drawing heatmaps') if reading.gaze}
    masks = {reading.reading: {label: mask for label in cxrgaze.labels.DISEASES if (reading.certainties[label] or 0) >= cxrgaze.labels.THRESHOLD and (mask := cxrgaze.ellipses.draw(ellipses[reading.reading], label, reading)).any()} for reading in _track(groups['train'], 'Drawing masks')}
    references = numpy.array([[(reading.certainties[label] or 0) >= cxrgaze.labels.THRESHOLD for label in cxrgaze.labels.DISEASES] for reading in members])
    findings = numpy.array([[radiograph.labels[label] for label in cxrgaze.labels.DISEASES] for radiograph in radiographs])
    start = len(groups['train'])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pretrained = cxrgaze.classifier.Classifier(pretrained = True).to(device)
    provisional = cxrgaze.classifier.Classifier(weights = None).to(device)

    provisional.load_state_dict(torch.load(path, map_location = device, weights_only = True))

    print(f'off-the-shelf model: {cxrgaze.classifier.WEIGHTS}, provisional model: {_folder(arm, weight, seed).as_posix()}, device {device.type}')

    _classify(f'REFLACX train and validation ({len(members)} images)', references, padded[0], cropped[0], pretrained)
    _classify(f'VinDr-CXR train ({len(radiographs)} images)', findings, padded[1], cropped[1], pretrained)
    _trial({'REFLACX validation': (references[start:], padded[0][start:]), 'VinDr-CXR train': (findings, padded[1])}, provisional)
    _cut(groups['train'], fixations, heatmaps, masks)
    _box(radiographs, annotations)
    _push(groups['train'], heatmaps, masks)

    return 0

def _classification(
    values: dict[str, float] | None
) -> str:

    return '' if values is None else f', AUROC. {values['auroc']:.3f}, Brier {values['brier']:.3f}'

def _classify(
    name: str,
    labels: numpy.typing.NDArray[numpy.bool],
    padded: numpy.typing.NDArray[numpy.uint8],
    cropped: numpy.typing.NDArray[numpy.uint8],
    classifier: cxrgaze.classifier.Classifier
) -> None:

    padding = cxrgaze.classification.auroc(labels, cxrgaze.training.predict(classifier, padded))
    cropping = cxrgaze.classification.auroc(labels, cxrgaze.training.predict(classifier, cropped))

    print()

    for label, first, second in zip(cxrgaze.labels.DISEASES, padding, cropping, strict = True): print(f'{label} ({cxrgaze.classifier.PATHOLOGIES[label]}) AUROC. of the off-the-shelf model on {name}: padding {first:.3f}, crop {second:.3f}')

    print(f'macro AUROC. of the off-the-shelf model on {name}: padding {numpy.mean(padding):.3f}, crop {numpy.mean(cropping):.3f}')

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
    masks = {(reading.reading, label): bool(cxrgaze.ellipses.draw(ellipses[reading.reading], label, reading).any()) for reading in _track(readings, 'Drawing masks') for label in cxrgaze.labels.DISEASES if (reading.certainties[label] or 0) >= cxrgaze.labels.THRESHOLD}
    heatmaps = [not cxrgaze.fixations.draw(fixations[reading.reading], reading).any() for reading in _track(readings, 'Drawing heatmaps') if reading.gaze]
    images = {reading.image: attributes[reading.reading] for reading in readings}.values()
    views = collections.Counter(image.view or 'unknown' for image in images)
    sexes = collections.Counter(image.sex or 'unknown' for image in images)
    bands = collections.Counter('unknown' if image.age is None else cxrgaze.attributes.band(image.age) for image in images)
    outlines = {(radiograph.image, label): bool(cxrgaze.boxes.draw(boxes.get(radiograph.image, []), label, radiograph).any()) for radiograph in _track(radiographs, 'Drawing box masks') if radiograph.split == 'test' for label in cxrgaze.labels.DISEASES if radiograph.labels[label]}

    print(f'{path.name}: {len(readings)} readings ({', '.join(f'phase {phase}: {count}' for phase, count in sorted(phases.items()))})')
    print(f'patients: {len({reading.patient for reading in readings})}, images: {len({reading.image for reading in readings})}, missing JPG. files: {len(absences)}')
    print()
    print(f'images by view: {', '.join(f'{name} {count}' for name, count in sorted(views.items()))}')
    print(f'images by sex: {', '.join(f'{name} {sexes[name]}' for name in (*cxrgaze.attributes.SEXES, 'unknown'))}')
    print(f'images by age band: {', '.join(f'{name} {bands[name]}' for name in (*cxrgaze.attributes.BANDS, 'unknown'))}')
    print()
    print(f'phase {cxrgaze.reflacx.MAIN} readings (patients): {', '.join(f'{name} {len(group)} ({len({reading.patient for reading in group})})' for name, group in groups.items())}')
    print()

    for label in cxrgaze.labels.DISEASES: print(f'{label} positives (certainty >= {cxrgaze.labels.THRESHOLD}): {', '.join(f'{name} {sum((reading.certainties[label] or 0) >= cxrgaze.labels.THRESHOLD for reading in group)}' for name, group in groups.items())}')

    print()
    print(f'ellipses: {sum(map(len, ellipses.values()))} in {len(ellipses)} readings, masks: {len(masks)} (primary positives, certainty >= {cxrgaze.labels.THRESHOLD}), empty: {len(masks) - sum(masks.values())}')
    print(f'fixations: {sum(map(len, fixations.values()))} in {len(fixations)} readings, heatmaps: {len(heatmaps)}, empty: {sum(heatmaps)}')
    print()
    print(f'{table.name}: {len(radiographs)} images ({', '.join(f'{split}: {sum(radiograph.split == split for radiograph in radiographs)}' for split in cxrgaze.vindrcxr.SPLITS)})')
    print()

    for label in cxrgaze.labels.DISEASES: print(f'{label} positives ({cxrgaze.vindrcxr.QUORUM} or more of 3 readers in train): {', '.join(f'{split} {sum(radiograph.labels[label] for radiograph in radiographs if radiograph.split == split)}' for split in cxrgaze.vindrcxr.SPLITS)}')

    print()
    print(f'boxes: {sum(map(len, boxes.values()))} in {len(boxes)} test images, masks: {len(outlines)} (test positives), empty: {len(outlines) - sum(outlines.values())}; test images with a box mask of a primary disease: {len({image for (image, _), present in outlines.items() if present})} of {sum(radiograph.split == 'test' for radiograph in radiographs)}')

    _partitions(readings, splits, attributes, masks, fixations)
    _priors(groups['train'], ellipses, fixations, radiographs, annotations)
    _donors(members, shuffled, matched)

    return 0

def _compare(
    directory: pathlib.Path,
    samples: list[cxrgaze.evaluation.Sample],
    pairs: list[cxrgaze.evaluation.Pair],
    scores: dict[tuple[str, int, str], list[dict[str, float]]]
) -> list[dict[str, object]]:

    patients = sorted({sample.patient for sample in samples})
    indices = {patient: index for index, patient in enumerate(patients)}
    draws = cxrgaze.bootstrap.draw(len(patients), len(_SEEDS), cxrgaze.bootstrap.REPLICATES, generator = numpy.random.default_rng(_SEED))
    weights = draws.patients[:, [indices[samples[pair.sample].patient] for pair in pairs]]
    ones = numpy.ones((1, len(pairs)), dtype = numpy.int64)
    diseases = numpy.array([cxrgaze.labels.DISEASES.index(pair.disease) for pair in pairs], dtype = numpy.intp)
    scopes = [('', list(range(len(cxrgaze.labels.DISEASES)))), *((label, [index]) for index, label in enumerate(cxrgaze.labels.DISEASES))]

    rows: list[dict[str, object]] = []

    for checkpoint, metric in itertools.product(_CHECKPOINTS, ('auc', 'plain')):

        tables = {arm: numpy.array([[score[metric] for score in scores[arm, seed, checkpoint]] for seed in _SEEDS]) for arm in dict.fromkeys(arm for comparison in _COMPARISONS for arm in comparison)}
        averages = {arm: cxrgaze.bootstrap.average(cxrgaze.bootstrap.mean(table, diseases, ones), cxrgaze.bootstrap.mean(table, diseases, weights), draws.seeds) for arm, table in tables.items()}

        for first, second in _COMPARISONS:

            replicates = cxrgaze.bootstrap.difference(averages[first], averages[second])
            rows.extend({'contrast': f'{first} - {second}', 'metric': metric, 'checkpoint': checkpoint, 'disease': disease, **dataclasses.asdict(cxrgaze.bootstrap.summarise(replicates, columns))} for disease, columns in scopes if not numpy.isnan(replicates.estimate[0, columns]).all())

    _write(pathlib.Path(os.path.join(directory, 'control.csv')), rows)

    return rows

def _controls(
    output: pathlib.Path
) -> list[tuple[str, int, str, pathlib.Path]]:

    runs = [(cxrgaze.training.CONTROL, seed, checkpoint, pathlib.Path(os.path.join(output, _folder(cxrgaze.training.CONTROL, _WEIGHT, seed), f'{checkpoint}.pt'))) for seed in _SEEDS for checkpoint in _CHECKPOINTS]

    if (absences := sum(not path.is_file() for *_, path in runs)): raise cxrgaze.evaluation.EvaluationError(f'Checkpoints of the {cxrgaze.training.CONTROL} arm are missing: {absences}; run cxrgaze train --arm {cxrgaze.training.CONTROL} first')

    variants = [(f'positive {arm}', seed, checkpoint, pathlib.Path(os.path.join(output, _folder(arm, _WEIGHT, seed, positive = True), f'{checkpoint}.pt'))) for arm in cxrgaze.training.POSITIVE for seed in _SEEDS for checkpoint in _CHECKPOINTS]

    if (absences := sum(not path.is_file() for *_, path in variants)): raise cxrgaze.evaluation.EvaluationError(f'Checkpoints of the positive arms are missing: {absences}; run cxrgaze train --positive for the {' and '.join(cxrgaze.training.POSITIVE)} arms first')

    return [*runs, *variants]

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

def _crop(
    dataset: pathlib.Path,
    readings: list[cxrgaze.reflacx.Reading],
    folder: pathlib.Path,
    radiographs: list[cxrgaze.vindrcxr.Image]
) -> tuple[numpy.typing.NDArray[numpy.uint8], numpy.typing.NDArray[numpy.uint8]]:

    with concurrent.futures.ProcessPoolExecutor() as executor:

        images = list(_track(executor.map(functools.partial(cxrgaze.reflacx.load, dataset, crop = True), readings), 'Cropping images', total = len(readings)))
        pictures = list(_track(executor.map(functools.partial(cxrgaze.vindrcxr.load, folder, crop = True), radiographs), 'Cropping VinDr-CXR images', total = len(radiographs)))

    return numpy.stack(images), numpy.stack(pictures)

def _cut(
    readings: list[cxrgaze.reflacx.Reading],
    fixations: dict[str, list[cxrgaze.fixations.Fixation]],
    heatmaps: dict[str, numpy.typing.NDArray[numpy.float64]],
    masks: dict[str, dict[str, numpy.typing.NDArray[numpy.bool]]]
) -> None:

    windows = {reading.reading: cxrgaze.geometry.window(reading.width, reading.height) for reading in readings}
    squares = {reading.reading: cxrgaze.geometry.square(reading.width, reading.height) for reading in readings}
    shown = [(fixation, squares[reading.reading]) for reading in readings if reading.gaze for fixation in fixations[reading.reading] if 0 <= fixation.x < reading.width and 0 <= fixation.y < reading.height]
    outside = sum(not (left <= fixation.x < left + side and top <= fixation.y < top + side) for fixation, (left, top, side) in shown)
    losses = [float(heatmap[~windows[reading]].sum()) for reading, heatmap in heatmaps.items()]

    print()

    for label in cxrgaze.labels.DISEASES:

        shares = [float((~windows[reading][drawn[label]]).mean()) for reading, drawn in masks.items() if label in drawn]

        print(f'{label} ellipse masks cut by the crop: {sum(share > 0 for share in shares)} of {len(shares)} train positives, mean {numpy.mean(shares):.1%} of each')

    print(f'fixations cut by the crop: {outside} of {len(shown)} on the image in {len(heatmaps)} train readings, mean {numpy.mean(losses):.1%} of each gaze heatmap')

def _detect(
    directory: pathlib.Path,
    averages: dict[tuple[str, str, str, str], cxrgaze.bootstrap.Replicates],
    records: list[dict[str, str]],
    tallies: dict[str, collections.Counter[str]]
) -> dict[str, cxrgaze.bootstrap.Detection]:

    first, second = _HYPOTHESES[0]
    certainty = str(cxrgaze.labels.THRESHOLD)
    contrast = cxrgaze.bootstrap.difference(averages[first, 'model', certainty, 'auc'], averages[second, 'model', certainty, 'auc'])
    pairs = collections.Counter(disease for _, _, disease, level in dict.fromkeys((row['sample'], row['patient'], row['disease'], row['certainty']) for row in records) if level == certainty)
    summary = cxrgaze.bootstrap.summarise(contrast, [cxrgaze.labels.DISEASES.index(label) for label in pairs])
    detections = {target: cxrgaze.bootstrap.detect(contrast, [index for index, label in enumerate(cxrgaze.labels.DISEASES) if counts[label] and pairs[label]], [math.sqrt(pairs[label] / counts[label]) for label in cxrgaze.labels.DISEASES if counts[label] and pairs[label]]) for target, counts in tallies.items()}

    record = {
        'time': datetime.datetime.now(datetime.UTC).astimezone().isoformat(timespec = 'seconds'),
        'contrast': f'{first} - {second}',
        'metric': 'auc',
        'checkpoint': 'model',
        'certainty': certainty,
        'coverage': cxrgaze.bootstrap.COVERAGE,
        'power': cxrgaze.bootstrap.POWER,
        'validation': {'pairs': dict(pairs), 'error': summary.error, 'patients': summary.patients, 'seeds': summary.seeds},
        **{target: {'pairs': dict(tallies[target]), **dataclasses.asdict(detection)} for target, detection in detections.items()}
    }

    pathlib.Path(os.path.join(directory, _EFFECT)).write_text(json.dumps(record, indent = 2), encoding = 'utf-8')

    return detections

def _diagnose(
    _: argparse.Namespace
) -> int:

    try:

        settings = cxrgaze.configuration.load()
        output = settings.cxrgaze_output_directory
        runs = [*_runs(output), *_controls(output)]
        thresholds = {str(label): float(value) for label, value in json.loads(_read(output, 'validation', _THRESHOLDS))['iou'].items()}
        samples, images, pairs = _gather(settings, 'validation')[:3]
        heatmaps = cxrgaze.diagnosis.pool(_heatmaps(settings.cxrgaze_dataset_directory, samples))

    except (cxrgaze.configuration.ConfigurationError, cxrgaze.evaluation.EvaluationError, cxrgaze.reflacx.REFLACXError, cxrgaze.split.SplitError, cxrgaze.attributes.MIMICError, cxrgaze.vindrcxr.VinDrCXRError) as error:

        print(f'ERROR: {error}', file = sys.stderr)

        return 1

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    primary = [pair for pair in pairs if pair.certainty == cxrgaze.labels.THRESHOLD]
    counts = collections.Counter(pair.disease for pair in primary)
    gazed = [index for index in range(len(samples)) if heatmaps[index, :, :].any()]
    positions = [pair.sample for pair in primary]
    columns = [cxrgaze.labels.DISEASES.index(pair.disease) for pair in primary]

    maps = []
    reaches = []
    summary: dict[tuple[str, str, str], list[float]] = {}
    scores: dict[tuple[str, int, str], list[dict[str, float]]] = {}

    with concurrent.futures.ProcessPoolExecutor() as executor:

        for arm, seed, checkpoint, path in _track(runs, 'Diagnosing checkpoints'):

            classifier = cxrgaze.classifier.Classifier(weights = None).to(device)

            classifier.load_state_dict(torch.load(path, map_location = device, weights_only = True))

            activations = cxrgaze.explanations.activate(classifier, images)
            attention = cxrgaze.explanations.attend(activations)
            rectified = numpy.maximum(activations, 0)
            run = {'arm': arm, 'seed': seed, 'checkpoint': checkpoint}
            coarse = {'disease': rectified[positions, columns], 'mean': rectified.mean(axis = 1)[positions], 'attention': attention[positions]}

            for name, explanations in coarse.items():

                values = _score(executor, primary, cxrgaze.explanations.enlarge(explanations))
                means = cxrgaze.evaluation.average(primary, values, cxrgaze.labels.THRESHOLD)
                maps.extend(run | {'map': name, 'disease': label, 'pairs': counts[label], 'auc': means[label]['auc'], 'plain': means[label]['plain'], 'iou': means[label][f'iou {thresholds[label]:g}'], 'hit': means[label]['hit']} for label in means)
                summary.setdefault((arm, checkpoint, name), []).append(float(numpy.mean([means[label]['auc'] for label in means])))

                if name == 'disease': scores[arm, seed, checkpoint] = values

            members = {label: [pair.sample for pair in primary if pair.disease == label and pair.sample in gazed] for label in cxrgaze.labels.DISEASES}
            correlations = {label: cxrgaze.diagnosis.reach(rectified[indices, cxrgaze.labels.DISEASES.index(label)], heatmaps[indices]) for label, indices in members.items() if indices}

            overall = cxrgaze.diagnosis.reach(attention[gazed], heatmaps[gazed])

            reaches.append(run | {'map': 'attention', 'disease': '', 'pairs': len(gazed), 'correlation': overall})
            reaches.extend(run | {'map': 'disease', 'disease': label, 'pairs': len(members[label]), 'correlation': value} for label, value in correlations.items())
            summary.setdefault((arm, checkpoint, 'attention reach'), []).append(overall)
            summary.setdefault((arm, checkpoint, 'disease reach'), []).append(float(numpy.nanmean(list(correlations.values()))))

    directory = pathlib.Path(os.path.join(output, _DIAGNOSIS, 'validation'))
    directory.mkdir(parents = True, exist_ok = True)

    _write(pathlib.Path(os.path.join(directory, 'maps.csv')), maps)
    _write(pathlib.Path(os.path.join(directory, 'reach.csv')), reaches)

    contrasts = _compare(directory, samples, primary, scores)

    print(f'{_DIAGNOSIS}/validation: {len(samples)} images ({len(gazed)} with gaze), pairs: {len(primary)} at certainty >= {cxrgaze.labels.THRESHOLD}, checkpoints: {len(runs)}, device {device.type}')
    print()

    for arm, checkpoint in dict.fromkeys((arm, checkpoint) for arm, _, checkpoint, _ in runs): print(f'{arm}, {checkpoint}: lesion-prior AUC. of the disease maps {numpy.mean(summary[arm, checkpoint, 'disease']):.3f}, of the mean map {numpy.mean(summary[arm, checkpoint, 'mean']):.3f}, of the attention {numpy.mean(summary[arm, checkpoint, 'attention']):.3f}; correlation with the gaze {numpy.mean(summary[arm, checkpoint, 'attention reach']):.2f} in the attention, {numpy.mean(summary[arm, checkpoint, 'disease reach']):.2f} in the disease maps')

    print()

    for contrast, checkpoint in dict.fromkeys((row['contrast'], row['checkpoint']) for row in contrasts): print(f'{contrast}, {checkpoint}: {'; '.join(f'{'lesion-prior AUC.' if row['metric'] == 'auc' else 'plain AUC.'} {row['estimate']:+.3f} ({row['lower']:+.3f} to {row['upper']:+.3f})' for row in contrasts if (row['contrast'], row['checkpoint']) == (contrast, checkpoint) and not row['disease'])}')

    return 0

def _discrimination(
    outcomes: list[dict[str, str]],
    patients: list[str],
    draws: cxrgaze.bootstrap.Draws
) -> dict[tuple[str, str, str, str], cxrgaze.bootstrap.Replicates]:

    images = list(dict.fromkeys((row['sample'], row['patient']) for row in outcomes))
    positions = {image: index for index, image in enumerate(images)}
    indices = {patient: index for index, patient in enumerate(patients)}
    labels = numpy.zeros((len(images), len(cxrgaze.labels.DISEASES)), dtype = numpy.bool)

    scores = {}

    for row in outcomes:

        position, column = positions[row['sample'], row['patient']], cxrgaze.labels.DISEASES.index(row['disease'])
        labels[position, column] = row['label'] == '1'
        scores.setdefault((row['arm'], row['checkpoint']), numpy.zeros((len(_SEEDS), len(images), len(cxrgaze.labels.DISEASES)), dtype = numpy.float32))[_SEEDS.index(int(row['seed'])), position, column] = float(row['probability'])

    weights = draws.patients[:, [indices[patient] for _, patient in images]]
    ones = numpy.ones((1, len(images)), dtype = numpy.int64)

    averages = {}

    with concurrent.futures.ProcessPoolExecutor() as executor:

        futures = {key: [executor.submit(cxrgaze.bootstrap.auroc, labels, values, weights[start:start + _PORTION]) for start in range(0, len(weights), _PORTION)] for key, values in scores.items()}

        for (arm, checkpoint), values in _track(scores.items(), 'Bootstrapping AUROC.', total = len(scores)): averages[arm, checkpoint, '', 'auroc'] = cxrgaze.bootstrap.average(cxrgaze.bootstrap.auroc(labels, values, ones), numpy.concatenate([future.result() for future in futures[arm, checkpoint]]), draws.seeds)

    return averages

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

def _effect(
    output: pathlib.Path
) -> dict[str, float]:

    path = pathlib.Path(os.path.join(output, _ANALYSIS, 'validation', _EFFECT))

    if not path.is_file(): raise cxrgaze.evaluation.EvaluationError(f'{_ANALYSIS}/validation/{_EFFECT} is missing; run cxrgaze analyse validation first')

    record = json.loads(path.read_text(encoding = 'utf-8'))

    return {target: float(record[target]['effect']) for target in _TESTS}

def _estimates(
    averages: dict[tuple[str, str, str, str], cxrgaze.bootstrap.Replicates],
    contrasts: tuple[tuple[str, str], ...]
) -> list[dict[str, object]]:

    estimands = dict(averages)

    for first, second in contrasts:

        for (source, checkpoint, certainty, metric), replicates in averages.items():

            if source == first and (baseline := averages.get((second, checkpoint, certainty, metric)) or averages.get((second, '', certainty, metric))): estimands[f'{first} - {second}', checkpoint, certainty, metric] = cxrgaze.bootstrap.difference(replicates, baseline)

    scopes = [(disease, excluded, [index for index, label in enumerate(cxrgaze.labels.DISEASES) if (label == disease if disease else label != excluded)]) for disease, excluded in [('', ''), *(('', label) for label in _EXCLUSIONS), *((label, '') for label in cxrgaze.labels.DISEASES)]]

    return [{'estimand': estimand, 'metric': metric, 'checkpoint': checkpoint, 'certainty': certainty, 'disease': disease, 'excluded': excluded, **dataclasses.asdict(cxrgaze.bootstrap.summarise(replicates, columns))} for (estimand, checkpoint, certainty, metric), replicates in estimands.items() for disease, excluded, columns in scopes if not numpy.isnan(replicates.estimate[0, columns]).all()]

def _evaluate(
    namespace: argparse.Namespace
) -> int:

    try:

        settings = cxrgaze.configuration.load()
        limits = _limits(settings.cxrgaze_output_directory, namespace.target)
        runs = _runs(settings.cxrgaze_output_directory)

        samples, images, pairs, statics, humans = _gather(settings, namespace.target)

    except (cxrgaze.configuration.ConfigurationError, cxrgaze.reflacx.REFLACXError, cxrgaze.split.SplitError, cxrgaze.attributes.MIMICError, cxrgaze.vindrcxr.VinDrCXRError, cxrgaze.evaluation.EvaluationError) as error:

        print(f'ERROR: {error}', file = sys.stderr)

        return 1

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    positions = sorted({pair.sample for pair in pairs})
    rows = [positions.index(pair.sample) for pair in pairs]
    columns = [cxrgaze.labels.DISEASES.index(pair.disease) for pair in pairs]

    scores: dict[tuple[str, int | None, str | None], list[dict[str, float]]] = {}
    predictions: dict[tuple[str, int, str], numpy.typing.NDArray[numpy.float32]] = {}

    with concurrent.futures.ProcessPoolExecutor() as executor:

        for arm, seed, checkpoint, path in _track(runs, 'Scoring checkpoints'):

            classifier = cxrgaze.classifier.Classifier(weights = None).to(device)

            classifier.load_state_dict(torch.load(path, map_location = device, weights_only = True))

            predictions[arm, seed, checkpoint] = cxrgaze.training.predict(classifier, images)
            scores[arm, seed, checkpoint] = _score(executor, pairs, cxrgaze.explanations.draw(classifier, images[positions])[rows, columns])

        for name, explanations in _track(statics.items(), 'Scoring static maps', total = len(statics)): scores[name, None, None] = _score(executor, pairs, explanations)
        for name, (indices, explanations) in _track(humans.items(), 'Scoring reader heatmaps', total = len(humans)): scores[name, None, None] = cxrgaze.evaluation.collect(indices, _score(executor, [pairs[index] for index in indices], explanations), len(pairs))

    pairs, scores = cxrgaze.evaluation.merge(pairs, scores)

    directory = pathlib.Path(os.path.join(settings.cxrgaze_output_directory, _EVALUATION, namespace.target))
    _record(directory, samples, pairs, scores, _METRICS)

    thresholds, localisation = _localise(directory, pairs, scores, limits)
    operations, classification = _grade(directory, samples, predictions, limits)

    if limits is None: pathlib.Path(os.path.join(directory, _THRESHOLDS)).write_text(json.dumps({'iou': thresholds, 'youden': operations}, indent = 2), encoding = 'utf-8')

    print(f'{_EVALUATION}/{namespace.target}: {len(samples)} images ({len({sample.patient for sample in samples})} patients), pairs: {', '.join(f'{count}' if certainty is None else f'{count} at certainty >= {certainty}' for certainty, count in collections.Counter(pair.certainty for pair in pairs).items())}, checkpoints: {len(runs)}, static maps: {len(statics)}, device {device.type}')
    print(f'IoU. thresholds ({'chosen on' if limits is None else 'from'} validation): {', '.join(f'{label} {value:g}' for label, value in thresholds.items())}')
    print()

    for (source, checkpoint), values in localisation.items(): print(f'{source}{'' if checkpoint is None else f', {checkpoint}'}: lesion-prior AUC. {values['auc']:.3f}, plain AUC. {values['plain']:.3f}, mIoU. {values['iou']:.3f}, hit rate {values['hit']:.3f}{_classification(classification.get((source, checkpoint)))}')

    return 0

def _export(
    _: argparse.Namespace
) -> int:

    try:

        settings = cxrgaze.configuration.load()

    except cxrgaze.configuration.ConfigurationError as error:

        print(f'ERROR: {error}', file = sys.stderr)

        return 1

    copies = cxrgaze.export.collect(settings.cxrgaze_output_directory)
    counts = collections.Counter(f'{copy.parent.parent.name}/{copy.parent.name}' for copy in copies)

    print(f'{cxrgaze.export.FOLDER}: {', '.join(f'{name} {count}' for name, count in counts.items()) or 'no aggregates'}, and README.md')

    return 0

def _failures(
    directory: pathlib.Path,
    records: list[dict[str, str]],
    bands: dict[tuple[str, str, str], dict[str, str]]
) -> list[dict[str, object]]:

    first, second = _HYPOTHESES[0]
    keys = list(bands)
    positions = {key: index for index, key in enumerate(keys)}
    shares = {arm: numpy.zeros((len(_SEEDS), len(keys), len(cxrgaze.evaluation.CATEGORIES))) for arm in (first, second, 'free')}
    scores = {arm: numpy.zeros((len(_SEEDS), len(keys))) for arm in shares}

    for row in records:

        if row['source'] not in shares or row['checkpoint'] != 'model' or (key := (row['sample'], row['disease'], row['certainty'])) not in positions: continue

        seed, position = _SEEDS.index(int(row['seed'])), positions[key]
        shares[row['source']][seed, position, :] = cxrgaze.evaluation.categorise({name: float(row[name]) for name in ('auc', 'plain', 'hit')})
        scores[row['source']][seed, position] = float(row['auc'])

    means = {arm: values.mean(axis = 0) for arm, values in scores.items()}
    differences = means[first] - means[second]

    selections = {
        'all': list(range(len(keys))),
        'lowest': [int(index) for index in numpy.argsort(means[first], kind = 'stable')[:_LOWEST]],
        'gain': [int(index) for index in numpy.argsort(-differences, kind = 'stable')[:_EXTREMES]],
        'loss': [int(index) for index in numpy.argsort(differences, kind = 'stable')[:_EXTREMES]]
    }

    levels = [('', ''), *(('disease', label) for label in cxrgaze.labels.DISEASES), *((name, level) for name, names in _TERTILES.items() for level in names)]

    rows = []

    for (selection, indices), (name, level) in itertools.product(selections.items(), levels):

        members = [index for index in indices if not name or (keys[index][1] if name == 'disease' else bands[keys[index]].get(name)) == level]

        if members: rows.extend({'selection': selection, 'subgroup': name, 'level': level, 'arm': arm, 'pairs': len(members), **dict(zip(cxrgaze.evaluation.CATEGORIES, values[:, members, :].mean(axis = (0, 1)).tolist(), strict = True))} for arm, values in shares.items())

    _write(pathlib.Path(os.path.join(directory, 'failures.csv')), rows)

    return rows

def _folder(
    arm: str,
    weight: float,
    seed: int,
    *,
    positive: bool = False
) -> pathlib.Path:

    return pathlib.Path(os.path.join('classifier', *(['positive'] if positive else []), arm, f'{weight:g}', str(seed)))

def _gather(
    settings: cxrgaze.configuration.Settings,
    target: str
) -> tuple[list[cxrgaze.evaluation.Sample], numpy.typing.NDArray[numpy.uint8], list[cxrgaze.evaluation.Pair], dict[str, numpy.typing.NDArray[numpy.floating]], dict[str, tuple[list[int], numpy.typing.NDArray[numpy.float32]]]]:

    dataset = settings.cxrgaze_dataset_directory
    readings = cxrgaze.reflacx.read(dataset)
    splits = cxrgaze.split.assign(readings, generator = numpy.random.default_rng(cxrgaze.split.SEED))
    train = [reading for reading in readings if splits.get(reading.reading) == 'train']
    members = cxrgaze.split.readers(readings, splits) if target == 'readers' else [reading for reading in readings if splits.get(reading.reading) == target]
    ellipses = {reading.reading: cxrgaze.ellipses.read(dataset, reading) for reading in _track([*train, *members], 'Reading ellipses')}
    fixations = {reading.reading: cxrgaze.fixations.read(dataset, reading) for reading in _track(train, 'Reading fixations') if reading.gaze}
    attributes = cxrgaze.attributes.read(dataset, train)
    alternatives = {'pa': cxrgaze.priors.lesion([reading for reading in train if attributes[reading.reading].view == 'PA'], ellipses)}
    folder = pathlib.Path(os.path.join(settings.cxrgaze_cache_directory, cxrgaze.vindrcxr.FOLDER))

    humans = {}

    if target == 'external':

        radiographs = cxrgaze.vindrcxr.describe(dataset, cxrgaze.vindrcxr.read(folder))
        alternatives['box'] = cxrgaze.priors.box([radiograph for radiograph in radiographs if radiograph.split == 'train'], cxrgaze.boxes.read(dataset, 'train'))
        samples, images, pairs = _vindrcxr(folder, [radiograph for radiograph in radiographs if radiograph.split == 'test'], cxrgaze.boxes.read(dataset, 'test'), _lesions(train, ellipses, alternatives))

    elif target == 'readers':

        samples, images, pairs, owners = _readers(pathlib.Path(os.path.join(settings.cxrgaze_cache_directory, cxrgaze.reflacx.FOLDER)), members, ellipses, _lesions(train, ellipses, alternatives))
        humans = _humans(dataset, members, owners)

    else:

        samples, images, pairs = _reflacx(pathlib.Path(os.path.join(settings.cxrgaze_cache_directory, cxrgaze.reflacx.FOLDER)), members, ellipses, _lesions(train, ellipses, alternatives))

    if not pairs: raise cxrgaze.evaluation.EvaluationError(f'The {target} set has no image with a primary disease to score')

    overall, specific = cxrgaze.priors.gaze(_track([reading for reading in train if reading.gaze], 'Drawing gaze priors'), fixations)

    return samples, images, pairs, _statics(pairs, overall, specific), humans

def _grade(
    directory: pathlib.Path,
    samples: list[cxrgaze.evaluation.Sample],
    predictions: dict[tuple[str, int, str], numpy.typing.NDArray[numpy.float32]],
    limits: tuple[dict[str, float], dict[tuple[str, int, str], tuple[float, ...]]] | None
) -> tuple[list[dict[str, object]], dict[tuple[str, str | None], dict[str, float]]]:

    labels = numpy.array([sample.labels for sample in samples])

    rows = []
    curves = []
    operations: list[dict[str, object]] = []
    results = {}

    for (arm, seed, checkpoint), probabilities in predictions.items():

        thresholds = limits[1][arm, seed, checkpoint] if limits else cxrgaze.classification.youden(labels, probabilities)
        results[arm, seed, checkpoint] = (cxrgaze.classification.auroc(labels, probabilities), cxrgaze.classification.brier(labels, probabilities))
        measures = zip(cxrgaze.labels.DISEASES, *results[arm, seed, checkpoint], thresholds, cxrgaze.classification.rates(labels, probabilities, thresholds), strict = True)

        rows.extend({'arm': arm, 'seed': seed, 'checkpoint': checkpoint, 'disease': label, 'samples': len(samples), 'positives': int(labels[:, index].sum()), 'auroc': auroc, 'brier': brier, 'threshold': threshold, 'sensitivity': sensitivity, 'specificity': specificity} for index, (label, auroc, brier, threshold, (sensitivity, specificity)) in enumerate(measures))
        curves.extend({'arm': arm, 'seed': seed, 'checkpoint': checkpoint, 'disease': label, 'bin': index + 1, 'predicted': float(predicted), 'observed': float(observed)} for label, (means, shares) in zip(cxrgaze.labels.DISEASES, cxrgaze.classification.calibration(labels, probabilities), strict = True) for index, (predicted, observed) in enumerate(zip(means, shares, strict = True)))
        operations.append({'arm': arm, 'seed': seed, 'checkpoint': checkpoint, 'thresholds': dict(zip(cxrgaze.labels.DISEASES, thresholds, strict = True))})

    _write(pathlib.Path(os.path.join(directory, 'classification.csv')), rows)
    _write(pathlib.Path(os.path.join(directory, 'calibration.csv')), curves)
    _write(pathlib.Path(os.path.join(directory, _ROWS, 'predictions.csv')), [{'sample': sample.sample, 'patient': sample.patient, 'disease': label, 'label': int(present), 'arm': arm, 'seed': seed, 'checkpoint': checkpoint, 'probability': float(probability)} for (arm, seed, checkpoint), probabilities in predictions.items() for sample, row in zip(samples, probabilities.tolist(), strict = True) for label, present, probability in zip(cxrgaze.labels.DISEASES, sample.labels, row, strict = True)])

    summary: dict[tuple[str, str | None], dict[str, float]] = {(arm, checkpoint): {name: float(numpy.mean([values[position] for key, values in results.items() if key[0] == arm and key[2] == checkpoint])) for position, name in enumerate(('auroc', 'brier'))} for arm, _, checkpoint in results}

    return operations, summary

def _heatmaps(
    dataset: pathlib.Path,
    samples: list[cxrgaze.evaluation.Sample]
) -> numpy.typing.NDArray[numpy.float64]:

    readings = {reading.reading: reading for reading in cxrgaze.reflacx.read(dataset)}

    return numpy.stack([cxrgaze.fixations.draw(cxrgaze.fixations.read(dataset, readings[sample.sample]), readings[sample.sample]) if readings[sample.sample].gaze else numpy.zeros((cxrgaze.geometry.SIZE, cxrgaze.geometry.SIZE)) for sample in _track(samples, 'Drawing heatmaps')])

def _humans(
    dataset: pathlib.Path,
    readings: list[cxrgaze.reflacx.Reading],
    owners: list[cxrgaze.reflacx.Reading]
) -> dict[str, tuple[list[int], numpy.typing.NDArray[numpy.float32]]]:

    heatmaps = {reading.reading: cxrgaze.fixations.draw(cxrgaze.fixations.read(dataset, reading), reading) for reading in _track(readings, 'Drawing reader heatmaps') if reading.gaze}
    links = [(index, reading.reading) for index, owner in enumerate(owners) for reading in readings if reading.image == owner.image and reading.reading != owner.reading and reading.reading in heatmaps]

    if not links: return {}

    indices = [index for index, _ in links]
    maps = numpy.stack([heatmaps[reading] for _, reading in links]).astype(numpy.float32)

    return {'human': (indices, maps), 'human ceiling': (indices, cxrgaze.explanations.coarsen(maps))}

def _lesions(
    readings: list[cxrgaze.reflacx.Reading],
    ellipses: dict[str, list[cxrgaze.ellipses.Ellipse]],
    alternatives: dict[str, dict[str, numpy.typing.NDArray[numpy.float64]]]
) -> cxrgaze.evaluation.Lesions:

    means = {certainty: cxrgaze.priors.lesion(readings, ellipses, certainty = certainty) for certainty in _CERTAINTIES}
    frequencies = {certainty: cxrgaze.priors.lesion(readings, ellipses, normalise = False, certainty = certainty) for certainty in _CERTAINTIES}

    return cxrgaze.evaluation.Lesions(means = means, frequencies = frequencies, alternatives = alternatives)

def _limits(
    output: pathlib.Path,
    target: str
) -> tuple[dict[str, float], dict[tuple[str, int, str], tuple[float, ...]]] | None:

    if target == 'validation': return None

    if pathlib.Path(os.path.join(output, _EVALUATION, target)).exists(): raise cxrgaze.evaluation.EvaluationError(f'{_EVALUATION}/{target} exists, and each test set is evaluated once')

    path = pathlib.Path(os.path.join(output, _EVALUATION, 'validation', _THRESHOLDS))

    if not path.is_file(): raise cxrgaze.evaluation.EvaluationError(f'{_THRESHOLDS} of the validation is missing; run cxrgaze evaluate validation first')
    _effect(output)

    record = json.loads(path.read_text(encoding = 'utf-8'))
    thresholds = {label: float(value) for label, value in record['iou'].items()}
    operations = {(entry['arm'], int(entry['seed']), entry['checkpoint']): tuple(float(entry['thresholds'][label]) for label in cxrgaze.labels.DISEASES) for entry in record['youden']}

    return thresholds, operations

def _localisation(
    records: list[dict[str, str]],
    patients: list[str],
    draws: cxrgaze.bootstrap.Draws,
    thresholds: dict[str, float],
    columns: tuple[str, ...]
) -> dict[tuple[str, str, str, str], cxrgaze.bootstrap.Replicates]:

    keys = list(dict.fromkeys((row['sample'], row['patient'], row['disease'], row['certainty']) for row in records))
    positions = {key: index for index, key in enumerate(keys)}
    indices = {patient: index for index, patient in enumerate(patients)}
    seeded = {row['source'] for row in records if row['seed']}

    tables = {}

    for row in records:

        table = tables.setdefault((row['source'], row['checkpoint']), numpy.full((len(_SEEDS) if row['seed'] else 1, len(keys), len(columns)), numpy.nan))
        table[_SEEDS.index(int(row['seed'])) if row['seed'] else 0, positions[row['sample'], row['patient'], row['disease'], row['certainty']], :] = [float(value) if (value := row[f'iou {thresholds[row['disease']]:g}' if name == 'iou' else name]) else math.nan for name in columns]

    averages = {}

    for certainty in dict.fromkeys(key[3] for key in keys):

        members = [index for index, key in enumerate(keys) if key[3] == certainty]
        diseases = numpy.array([cxrgaze.labels.DISEASES.index(keys[member][2]) for member in members], dtype = numpy.intp)
        weights = draws.patients[:, [indices[keys[member][1]] for member in members]]
        ones = numpy.ones((1, len(members)), dtype = numpy.int64)

        for (source, checkpoint), table in _track(tables.items(), f'Bootstrapping localisation{f' at certainty {certainty}' if certainty else ''}', total = len(tables)):

            for position, name in enumerate(columns):

                if numpy.isnan(scores := table[:, members, position]).all(): continue

                averages[source, checkpoint, certainty, name] = cxrgaze.bootstrap.average(cxrgaze.bootstrap.mean(scores, diseases, ones), cxrgaze.bootstrap.mean(scores, diseases, weights), draws.seeds if source in seeded else None)

    return averages

def _localise(
    directory: pathlib.Path,
    pairs: list[cxrgaze.evaluation.Pair],
    scores: dict[tuple[str, int | None, str | None], list[dict[str, float]]],
    limits: tuple[dict[str, float], dict[tuple[str, int, str], tuple[float, ...]]] | None
) -> tuple[dict[str, float], dict[tuple[str, str | None], dict[str, float]]]:

    primary = None if pairs[0].certainty is None else cxrgaze.labels.THRESHOLD
    certainties = dict.fromkeys(pair.certainty for pair in pairs)
    thresholds = limits[0] if limits else cxrgaze.evaluation.choose(pairs, [values for (source, _, checkpoint), values in scores.items() if source in cxrgaze.training.ARMS and checkpoint == 'model'], primary)
    counts = collections.Counter((pair.disease, pair.certainty) for pair in pairs)
    means = {(key, certainty): cxrgaze.evaluation.average(pairs, values, certainty) for key, values in scores.items() for certainty in certainties}

    for averages in means.values():

        for label, values in averages.items(): values['iou'] = values[f'iou {thresholds[label]:g}'] if label in thresholds else math.nan

    rows = [{'source': source, 'seed': '' if seed is None else seed, 'checkpoint': checkpoint or '', 'certainty': certainty or '', 'disease': label, 'pairs': counts[label, certainty], **{name: values.get(name, '') for name in _COLUMNS}} for ((source, seed, checkpoint), certainty), averages in means.items() for label, values in averages.items()]

    summary = {}

    for source, checkpoint in dict.fromkeys((source, checkpoint) for source, _, checkpoint in scores):

        runs = [means[key, primary] for key in scores if key[0] == source and key[2] == checkpoint]
        summary[source, checkpoint] = {name: float(numpy.mean([numpy.mean([run[label][name] for run in runs]) for label in runs[0]])) for name in _SUMMARY}

    _write(pathlib.Path(os.path.join(directory, 'localisation.csv')), rows)

    return thresholds, summary

def _partitions(
    readings: list[cxrgaze.reflacx.Reading],
    splits: dict[str, cxrgaze.split.Split],
    attributes: dict[str, cxrgaze.attributes.Attributes],
    masks: dict[tuple[str, str], bool],
    fixations: dict[str, list[cxrgaze.fixations.Fixation]]
) -> None:

    members = cxrgaze.split.readers(readings, splits)
    kept = {reading.reading for reading in members}
    others = [reading for reading in readings if reading.phase != cxrgaze.reflacx.MAIN]
    left = [reading for reading in others if reading.reading not in kept]
    phases = {phase: [reading for reading in readings if reading.phase == phase] for phase in sorted({reading.phase for reading in readings})}
    groups = {**{name: [reading for reading in readings if splits.get(reading.reading) == name] for name in cxrgaze.split.SPLITS}, 'readers': members}

    print()

    for phase, group in phases.items(): print(f'phase {phase}: {len(group)} readings of {len({reading.image for reading in group})} images ({len({reading.patient for reading in group})} patients), {sum(reading.gaze for reading in group)} with gaze')

    print(f'readers: phases {' and '.join(str(phase) for phase in sorted({reading.phase for reading in others}))}, left out: {len({reading.image for reading in left})} images ({len({reading.patient for reading in left})} patients) of patients in train or validation')

    for name, group in groups.items():

        images = {reading.image: attributes[reading.reading] for reading in group}
        owners = [[reading for reading in group if reading.image == image] for image in images]
        positives = sum(any(cxrgaze.evaluation.agree(owner, label, cxrgaze.labels.THRESHOLD) and any(masks.get((reading.reading, label), False) for reading in owner) for label in cxrgaze.labels.DISEASES) for owner in owners)
        views = collections.Counter(image.view or 'unknown' for image in images.values())
        sexes = collections.Counter(image.sex or 'unknown' for image in images.values())
        bands = collections.Counter('unknown' if image.age is None else cxrgaze.attributes.band(image.age) for image in images.values())
        ages = [image.age for image in images.values() if image.age is not None]
        shares = [cxrgaze.fixations.visible(fixation, reading) for reading in group if reading.gaze for fixation in fixations[reading.reading]]
        partial = [share for share in shares if share < 1]

        print()
        print(f'{name}: {len(images)} images ({len({reading.patient for reading in group})} patients), {positives} with a mask of a primary disease')
        print(f'{name} images by view: {', '.join(f'{view} {count}' for view, count in sorted(views.items())) or 'none'}')
        print(f'{name} images by sex: {', '.join(f'{sex} {sexes[sex]}' for sex in (*cxrgaze.attributes.SEXES, 'unknown'))}')
        print(f'{name} images by age band: {', '.join(f'{band} {bands[band]}' for band in (*cxrgaze.attributes.BANDS, 'unknown'))}{_quartiles('age', ages, 'g')}')
        print(f'{name} fixations: {len(shares)} in {sum(reading.gaze for reading in group)} readings, with part of the image off screen: {len(partial)}{f' ({len(partial) / len(shares):.1%}){_quartiles('image share on screen in those', partial, '.3f')}' if partial else ''}')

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

def _probe(
    namespace: argparse.Namespace
) -> int:

    try:

        settings = cxrgaze.configuration.load()
        output = settings.cxrgaze_output_directory
        runs = [*_runs(output), *_controls(output)]
        thresholds = {str(label): float(value) for label, value in json.loads(_read(output, 'validation', _THRESHOLDS))['iou'].items()}

        samples, images, pairs, statics = _gather(settings, namespace.target)[:4]
        smoothings = _smooth(settings.cxrgaze_dataset_directory)

    except (cxrgaze.configuration.ConfigurationError, cxrgaze.evaluation.EvaluationError, cxrgaze.reflacx.REFLACXError, cxrgaze.split.SplitError, cxrgaze.attributes.MIMICError, cxrgaze.vindrcxr.VinDrCXRError) as error:

        print(f'ERROR: {error}', file = sys.stderr)

        return 1

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    crossed = cxrgaze.evaluation.cross(pairs, [samples[pair.sample].patient for pair in pairs])
    pairs = [dataclasses.replace(pair, priors = {'auc': pair.priors['auc'], **({'smoothed': smoothings[pair.disease].prior} if pair.certainty in (cxrgaze.labels.THRESHOLD, None) else {}), **({} if prior is None else {'cross-fitted': prior})}) for pair, prior in zip(pairs, crossed, strict = True)]
    positions = sorted({pair.sample for pair in pairs})
    rows = [positions.index(pair.sample) for pair in pairs]
    columns = [cxrgaze.labels.DISEASES.index(pair.disease) for pair in pairs]

    scores: dict[tuple[str, int | None, str | None], list[dict[str, float]]] = {}

    with concurrent.futures.ProcessPoolExecutor() as executor:

        for arm, seed, checkpoint, path in _track(runs, 'Probing checkpoints'):

            classifier = cxrgaze.classifier.Classifier(weights = None).to(device)

            classifier.load_state_dict(torch.load(path, map_location = device, weights_only = True))

            scores[arm, seed, checkpoint] = _score(executor, pairs, cxrgaze.explanations.draw(classifier, images[positions])[rows, columns], support = True)

        for name, explanations in _track(statics.items(), 'Probing static maps', total = len(statics)): scores[name, None, None] = _score(executor, pairs, explanations, support = True)

    pairs, scores = cxrgaze.evaluation.merge(pairs, scores)

    directory = pathlib.Path(os.path.join(output, _DIAGNOSIS, namespace.target))
    _record(directory, samples, pairs, scores, _MEASURES)

    records = list(csv.DictReader(pathlib.Path(os.path.join(directory, _ROWS, 'pairs.csv')).read_text(encoding = 'utf-8').splitlines()))
    patients = sorted({sample.patient for sample in samples})
    draws = cxrgaze.bootstrap.draw(len(patients), len(_SEEDS), cxrgaze.bootstrap.REPLICATES, generator = numpy.random.default_rng(_SEED))
    estimates = _estimates(_localisation(records, patients, draws, thresholds, tuple(_LABELS)), (*_CONTRASTS, *_COMPARISONS))
    primary = str(cxrgaze.labels.THRESHOLD) if any(row['certainty'] for row in records) else ''

    _write(pathlib.Path(os.path.join(directory, 'estimates.csv')), estimates)

    print(f'{_DIAGNOSIS}/{namespace.target}: {len(samples)} images ({len(patients)} patients), pairs: {', '.join(f'{count}' if certainty is None else f'{count} at certainty >= {certainty}' for certainty, count in collections.Counter(pair.certainty for pair in pairs).items())}, checkpoints: {len(runs)}, static maps: {len(statics)}, device {device.type}')
    print(f'{len(_SEEDS)} seeds, {cxrgaze.bootstrap.REPLICATES} replicates (seed {_SEED}), intervals at {cxrgaze.bootstrap.COVERAGE:.0%}; means over the diseases{f' at certainty >= {primary}' if primary else ''}')
    print(f'smoothed lesion priors (deviation in pixels, uniform share): {'; '.join(f'{label} {smoothing.deviation:g}, {smoothing.floor:g}' for label, smoothing in smoothings.items())}')
    print()

    for estimand, checkpoint in dict.fromkeys((row['estimand'], row['checkpoint']) for row in estimates):

        style = '+.3f' if ' - ' in str(estimand) else '.3f'
        summaries = [f'{_LABELS[str(row['metric'])]} {row['estimate']:{style}} ({row['lower']:{style}} to {row['upper']:{style}})' for row in estimates if (row['estimand'], row['checkpoint']) == (estimand, checkpoint) and row['certainty'] in (primary, '') and not row['disease'] and not row['excluded']]

        print(f'{estimand}{f', {checkpoint}' if checkpoint else ''}: {'; '.join(summaries)}')

    return 0

def _profile(
    _: argparse.Namespace
) -> int:

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    classifier = cxrgaze.classifier.Classifier(weights = None).to(device)
    parameters, operations = cxrgaze.classifier.count(classifier)
    measurement = cxrgaze.explanations.clock(classifier)
    name = f' ({torch.cuda.get_device_name(device)})' if device.type == 'cuda' else ''

    print(f'classifier: {parameters} trainable parameters, {operations / 1e9:.3f} billion multiply-accumulate operations on one image of {cxrgaze.geometry.SIZE} by {cxrgaze.geometry.SIZE} pixels')
    print(f'explanation maps of one image: median {measurement.median * 1000:.1f} ms (interquartile range {measurement.iqr * 1000:.1f} ms) over {measurement.number_per_run * len(measurement.times)} runs, device {device}{name}')

    return 0

def _push(
    readings: list[cxrgaze.reflacx.Reading],
    heatmaps: dict[str, numpy.typing.NDArray[numpy.float64]],
    masks: dict[str, dict[str, numpy.typing.NDArray[numpy.bool]]]
) -> None:

    gaze = []
    lesions = {label: [] for label in cxrgaze.labels.DISEASES}

    torch.manual_seed(_SEED)

    for reading in _track(readings, 'Drawing augmentations'):

        outside = cxrgaze.training.push(cxrgaze.training.EPOCHS)

        if reading.reading in heatmaps: gaze.extend((outside * heatmaps[reading.reading]).sum(axis = (1, 2)).tolist())

        for label, mask in masks[reading.reading].items(): lesions[label].extend(((outside & mask).sum(axis = (1, 2)) / mask.sum()).tolist())

    print()
    print(f'gaze heatmaps pushed out by the augmentation ({cxrgaze.training.EPOCHS} draws per train reading, seed {_SEED}): mean {numpy.mean(gaze):.1%}, at most {max(gaze, default = math.nan):.1%}')

    for label, shares in lesions.items(): print(f'{label} ellipse masks pushed out by the augmentation: mean {numpy.mean(shares):.1%}, wholly in {numpy.mean(numpy.array(shares) == 1):.1%} of draws')

def _quartiles(
    name: str,
    values: list[int] | list[float],
    style: str
) -> str:

    if not values: return ''

    lower, median, upper = (float(value) for value in numpy.quantile(values, (0.25, 0.5, 0.75)))

    return f'; {name}: median {median:{style}} (quartiles {lower:{style}} to {upper:{style}})'

def _read(
    output: pathlib.Path,
    target: str,
    *names: str
) -> str:

    path = pathlib.Path(os.path.join(output, _EVALUATION, target, *names))

    if not path.is_file(): raise cxrgaze.evaluation.EvaluationError(f'{'/'.join((_EVALUATION, target, *names))} is missing; run cxrgaze evaluate {target} first')

    return path.read_text(encoding = 'utf-8')

def _readers(
    cache: pathlib.Path,
    readings: list[cxrgaze.reflacx.Reading],
    ellipses: dict[str, list[cxrgaze.ellipses.Ellipse]],
    lesions: cxrgaze.evaluation.Lesions
) -> tuple[list[cxrgaze.evaluation.Sample], numpy.typing.NDArray[numpy.uint8], list[cxrgaze.evaluation.Pair], list[cxrgaze.reflacx.Reading]]:

    groups = [[reading for reading in readings if reading.image == image] for image in dict.fromkeys(reading.image for reading in readings)]
    samples = [cxrgaze.evaluation.Sample(sample = group[0].image, patient = group[0].patient, labels = tuple(cxrgaze.evaluation.agree(group, label, cxrgaze.labels.THRESHOLD) for label in cxrgaze.labels.DISEASES)) for group in groups]
    images = numpy.stack([cxrgaze.reflacx.fetch(cache, group[0]) for group in _track(groups, 'Reading images')])

    pairs = []
    owners = []

    for index, group in enumerate(_track(groups, 'Drawing masks')):

        region = cxrgaze.geometry.region(group[0].width, group[0].height)

        for certainty, label in itertools.product(_CERTAINTIES, cxrgaze.labels.DISEASES):

            if not cxrgaze.evaluation.agree(group, label, certainty): continue

            priors, frequency = cxrgaze.evaluation.weigh(lesions, label, certainty)
            masks = [(reading, mask) for reading in group if (reading.certainties[label] or 0) >= certainty and (mask := cxrgaze.ellipses.draw(ellipses[reading.reading], label, reading, certainty = certainty)).any()]
            pairs.extend(cxrgaze.evaluation.Pair(sample = index, disease = label, certainty = certainty, mask = mask, region = region, priors = priors, frequency = frequency) for _, mask in masks)
            owners.extend(reading for reading, _ in masks)

    return samples, images, pairs, owners

def _record(
    directory: pathlib.Path,
    samples: list[cxrgaze.evaluation.Sample],
    pairs: list[cxrgaze.evaluation.Pair],
    scores: dict[tuple[str, int | None, str | None], list[dict[str, float]]],
    metrics: tuple[str, ...]
) -> None:

    folder = pathlib.Path(os.path.join(directory, _ROWS))
    folder.mkdir(parents = True, exist_ok = True)

    _write(pathlib.Path(os.path.join(folder, 'pairs.csv')), [{'sample': samples[pair.sample].sample, 'patient': samples[pair.sample].patient, 'disease': pair.disease, 'certainty': pair.certainty or '', 'source': source, 'seed': '' if seed is None else seed, 'checkpoint': checkpoint or '', **{name: values.get(name, '') for name in metrics}} for (source, seed, checkpoint), rows in scores.items() for pair, values in zip(pairs, rows, strict = True)])

def _reflacx(
    cache: pathlib.Path,
    readings: list[cxrgaze.reflacx.Reading],
    ellipses: dict[str, list[cxrgaze.ellipses.Ellipse]],
    lesions: cxrgaze.evaluation.Lesions
) -> tuple[list[cxrgaze.evaluation.Sample], numpy.typing.NDArray[numpy.uint8], list[cxrgaze.evaluation.Pair]]:

    samples = [cxrgaze.evaluation.Sample(sample = reading.reading, patient = reading.patient, labels = tuple((reading.certainties[label] or 0) >= cxrgaze.labels.THRESHOLD for label in cxrgaze.labels.DISEASES)) for reading in readings]
    images = numpy.stack([cxrgaze.reflacx.fetch(cache, reading) for reading in _track(readings, 'Reading images')])

    pairs = []

    for index, reading in enumerate(_track(readings, 'Drawing masks')):

        region = cxrgaze.geometry.region(reading.width, reading.height)

        for certainty, label in itertools.product(_CERTAINTIES, cxrgaze.labels.DISEASES):

            if (reading.certainties[label] or 0) < certainty or not (mask := cxrgaze.ellipses.draw(ellipses[reading.reading], label, reading, certainty = certainty)).any(): continue

            priors, frequency = cxrgaze.evaluation.weigh(lesions, label, certainty)
            pairs.append(cxrgaze.evaluation.Pair(sample = index, disease = label, certainty = certainty, mask = mask, region = region, priors = priors, frequency = frequency))

    return samples, images, pairs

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

    failures = []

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

def _runs(
    output: pathlib.Path
) -> list[tuple[str, int, str, pathlib.Path]]:

    runs = [(arm, seed, checkpoint, pathlib.Path(os.path.join(output, _folder(arm, 0. if arm == 'free' else _WEIGHT, seed), f'{checkpoint}.pt'))) for arm in cxrgaze.training.ARMS for seed in _SEEDS for checkpoint in _CHECKPOINTS]

    if (absences := sum(not path.is_file() for *_, path in runs)): raise cxrgaze.evaluation.EvaluationError(f'Checkpoints of the main runs are missing: {absences}')

    return runs

def _score(
    executor: concurrent.futures.ProcessPoolExecutor,
    pairs: list[cxrgaze.evaluation.Pair],
    explanations: numpy.typing.NDArray[numpy.floating],
    *,
    support: bool = False
) -> list[dict[str, float]]:

    groups = [[index for index, pair in enumerate(pairs) if (pair.disease, pair.certainty) == key] for key in dict.fromkeys((pair.disease, pair.certainty) for pair in pairs)]
    chunks = [group[start:start + _CHUNK] for group in groups for start in range(0, len(group), _CHUNK)]
    results = executor.map(functools.partial(cxrgaze.evaluation.measure, support = support), [[pairs[index] for index in chunk] for chunk in chunks], [explanations[chunk] for chunk in chunks])
    scores = dict(zip(itertools.chain.from_iterable(chunks), itertools.chain.from_iterable(results), strict = True))

    return [scores[index] for index in range(len(pairs))]

def _sequence(
    directory: pathlib.Path,
    averages: dict[tuple[str, str, str, str], cxrgaze.bootstrap.Replicates],
    primary: str,
    effect: float
) -> list[dict[str, object]]:

    columns = list(range(len(cxrgaze.labels.DISEASES)))

    rows: list[dict[str, object]] = []
    confirmed = True

    for index, (first, second) in enumerate(_HYPOTHESES):

        summary = cxrgaze.bootstrap.summarise(cxrgaze.bootstrap.difference(averages[first, 'model', primary, 'auc'], averages[second, 'model', primary, 'auc']), columns)
        rows.append({'hypothesis': f'H{index + 1}', 'contrast': f'{first} - {second}', 'metric': 'auc', 'disease': '', 'estimate': summary.estimate, 'lower': summary.lower, 'upper': summary.upper, 'effect': effect, 'status': 'confirmatory' if confirmed else 'exploratory', 'success': int(summary.lower > 0), 'verdict': cxrgaze.bootstrap.judge(summary, effect)})
        confirmed = confirmed and summary.lower > 0

    first, second = _HYPOTHESES[0]
    summary = cxrgaze.bootstrap.summarise(cxrgaze.bootstrap.difference(averages[first, 'model', '', 'auroc'], averages[second, 'model', '', 'auroc']), [cxrgaze.labels.DISEASES.index(_SECONDARY)])
    rows.append({'hypothesis': 'secondary', 'contrast': f'{first} - {second}', 'metric': 'auroc', 'disease': _SECONDARY, 'estimate': summary.estimate, 'lower': summary.lower, 'upper': summary.upper, 'effect': '', 'status': 'secondary', 'success': int(summary.lower > 0), 'verdict': ''})

    _write(pathlib.Path(os.path.join(directory, 'hypotheses.csv')), rows)

    return rows

def _smooth(
    dataset: pathlib.Path
) -> dict[str, cxrgaze.priors.Smoothing]:

    readings = cxrgaze.reflacx.read(dataset)
    splits = cxrgaze.split.assign(readings, generator = numpy.random.default_rng(cxrgaze.split.SEED))
    train = [reading for reading in readings if splits.get(reading.reading) == 'train']
    ellipses = {reading.reading: cxrgaze.ellipses.read(dataset, reading) for reading in _track(train, 'Reading ellipses')}

    return cxrgaze.priors.smooth(train, ellipses)

def _statics(
    pairs: list[cxrgaze.evaluation.Pair],
    overall: numpy.typing.NDArray[numpy.float64],
    specific: dict[str, numpy.typing.NDArray[numpy.float64]]
) -> dict[str, numpy.typing.NDArray[numpy.floating]]:

    shape = (len(pairs), cxrgaze.geometry.SIZE, cxrgaze.geometry.SIZE)

    return {
        'lesion prior': numpy.stack([pair.priors['auc'] for pair in pairs]),
        'gaze prior': numpy.stack([specific[pair.disease] for pair in pairs]),
        'global gaze prior': numpy.broadcast_to(overall, shape),
        'centre': numpy.broadcast_to(cxrgaze.explanations.centre(), shape),
        'uniform': numpy.ones(shape),
        'ceiling': cxrgaze.explanations.coarsen(numpy.stack([pair.mask for pair in pairs]))
    }

def _subgroups(
    directory: pathlib.Path,
    records: list[dict[str, str]],
    patients: list[str],
    draws: cxrgaze.bootstrap.Draws,
    bands: dict[tuple[str, str, str], dict[str, str]]
) -> list[dict[str, object]]:

    keys = list(dict.fromkeys((row['sample'], row['patient'], row['disease'], row['certainty']) for row in records if (row['sample'], row['disease'], row['certainty']) in bands))
    positions = {key: index for index, key in enumerate(keys)}
    indices = {patient: index for index, patient in enumerate(patients)}
    scores = {source: numpy.full((len(_SEEDS), len(keys)), numpy.nan) for source in dict.fromkeys(source for hypothesis in _HYPOTHESES for source in hypothesis)}

    for row in records:

        if row['source'] in scores and row['checkpoint'] == 'model' and (row['sample'], row['disease'], row['certainty']) in bands: scores[row['source']][_SEEDS.index(int(row['seed'])), positions[row['sample'], row['patient'], row['disease'], row['certainty']]] = float(row['auc'])

    diseases = numpy.array([cxrgaze.labels.DISEASES.index(key[2]) for key in keys], dtype = numpy.intp)
    weights = draws.patients[:, [indices[key[1]] for key in keys]]
    values = {name: sorted({levels[name] for levels in bands.values() if name in levels}) for name in ('view', 'sex')}
    orders = [*((name, level) for name, names in _TERTILES.items() for level in names), *(('view', level) for level in values['view']), *(('sex', level) for level in values['sex']), *(('age', level) for level in cxrgaze.attributes.BANDS)]

    rows: list[dict[str, object]] = []

    for name, level in orders:

        members = [index for index, key in enumerate(keys) if bands.get((key[0], key[2], key[3]), {}).get(name) == level]

        if not members: continue

        ones = numpy.ones((1, len(members)), dtype = numpy.int64)
        averages = {source: cxrgaze.bootstrap.average(cxrgaze.bootstrap.mean(table[:, members], diseases[members], ones), cxrgaze.bootstrap.mean(table[:, members], diseases[members], weights[:, members]), draws.seeds) for source, table in scores.items()}

        for first, second in _HYPOTHESES:

            summary = cxrgaze.bootstrap.summarise(cxrgaze.bootstrap.difference(averages[first], averages[second]), list(range(len(cxrgaze.labels.DISEASES))))
            rows.append({'estimand': f'{first} - {second}', 'subgroup': name, 'level': level, 'pairs': len(members), 'patients': len({keys[member][1] for member in members}), 'estimate': summary.estimate, 'lower': summary.lower, 'upper': summary.upper, 'error': summary.error})

    if rows: _write(pathlib.Path(os.path.join(directory, 'subgroups.csv')), rows)

    return rows

def _train(
    namespace: argparse.Namespace
) -> int:

    if (namespace.arm == 'free') != (namespace.weight is None):

        print('ERROR: Give --weight for the paired, shuffled, matched, averaged and ellipse arms, and not for the free arm', file = sys.stderr)

        return 2

    if namespace.positive and namespace.arm not in cxrgaze.training.POSITIVE:

        print('ERROR: Give --positive only for the paired and matched arms', file = sys.stderr)

        return 2

    weight = namespace.weight or 0.
    control = namespace.arm == cxrgaze.training.CONTROL

    try:

        settings = cxrgaze.configuration.load()
        readings = cxrgaze.reflacx.read(settings.cxrgaze_dataset_directory)
        splits = cxrgaze.split.assign(readings, generator = numpy.random.default_rng(cxrgaze.split.SEED))
        groups = {name: [reading for reading in readings if splits.get(reading.reading) == name] for name in ('train', 'validation')}
        members = [reading for reading in groups['train'] if reading.gaze]
        donors = _assign(namespace.arm, members, namespace.seed)
        fixations = {} if control else {reading.reading: cxrgaze.fixations.read(settings.cxrgaze_dataset_directory, reading) for reading in _track(members, 'Reading fixations')}
        ellipses = {reading.reading: cxrgaze.ellipses.read(settings.cxrgaze_dataset_directory, reading) for reading in _track(members, 'Reading ellipses')} if control or namespace.positive else {}
        cache = pathlib.Path(os.path.join(settings.cxrgaze_cache_directory, cxrgaze.reflacx.FOLDER))
        images = {reading.reading: cxrgaze.reflacx.fetch(cache, reading) for reading in _track([*groups['train'], *groups['validation']], 'Reading images')}

    except (cxrgaze.configuration.ConfigurationError, cxrgaze.reflacx.REFLACXError, cxrgaze.split.SplitError, cxrgaze.donors.DonorError) as error:

        print(f'ERROR: {error}', file = sys.stderr)

        return 1

    unions = {reading.reading: cxrgaze.ellipses.union(ellipses[reading.reading], reading) for reading in members if reading.reading in ellipses}
    heatmaps = unions if control else _draw(namespace.arm, members, fixations, donors)

    if namespace.positive: heatmaps = {recipient: heatmap for recipient, heatmap in heatmaps.items() if unions[recipient].any()}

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

    folder = _folder(namespace.arm, weight, namespace.seed, positive = namespace.positive)
    directory = pathlib.Path(os.path.join(settings.cxrgaze_output_directory, folder))
    directory.mkdir(parents = True, exist_ok = True)

    epochs: list[cxrgaze.training.Epoch] = []

    for epoch in _track(cxrgaze.training.train(classifier, samples['train'], samples['validation'], weight = weight), 'Training', total = cxrgaze.training.EPOCHS):

        if epoch.best: torch.save(classifier.state_dict(), os.path.join(directory, 'model.pt'))

        epochs.append(epoch)

    torch.save(classifier.state_dict(), os.path.join(directory, 'last.pt'))

    history = [{'classification': epoch.classification, 'alignment': epoch.alignment, 'aurocs': dict(zip(cxrgaze.labels.DISEASES, epoch.aurocs, strict = True)), 'best': epoch.best} for epoch in epochs]
    best = max(index for index, epoch in enumerate(epochs) if epoch.best)

    pathlib.Path(os.path.join(directory, 'history.json')).write_text(json.dumps({'arm': namespace.arm, 'positive': namespace.positive, 'weight': weight, 'seed': namespace.seed, 'epochs': history}, indent = 2), encoding = 'utf-8')

    print(f'{folder.as_posix()}: arm {namespace.arm}, weight {weight:g}, seed {namespace.seed}, device {device.type}')
    print(f'readings: train {len(groups['train'])}, validation {len(groups['validation'])}, with {'ellipse targets' if control else 'gaze heatmaps'} {sum(bool(heatmap.any()) for heatmap in heatmaps.values())}')
    print()
    print(f'best epoch: {best + 1} of {len(epochs)}, validation macro AUROC.: {numpy.mean(epochs[best].aurocs):.3f}')

    for label, value in zip(cxrgaze.labels.DISEASES, epochs[best].aurocs, strict = True): print(f'{label} validation AUROC.: {value:.3f}')

    return 0

def _trial(
    samples: dict[str, tuple[numpy.typing.NDArray[numpy.bool], numpy.typing.NDArray[numpy.uint8]]],
    classifier: cxrgaze.classifier.Classifier
) -> None:

    aurocs = {name: cxrgaze.classification.auroc(labels, cxrgaze.training.predict(classifier, images)) for name, (labels, images) in samples.items()}

    print()

    for index, label in enumerate(cxrgaze.labels.DISEASES): print(f'{label} AUROC. of the provisional model: {', '.join(f'{name} {values[index]:.3f}' for name, values in aurocs.items())}')

    print(f'macro AUROC. of the provisional model: {', '.join(f'{name} {numpy.mean(values):.3f}' for name, values in aurocs.items())}')

def _vindrcxr(
    folder: pathlib.Path,
    radiographs: list[cxrgaze.vindrcxr.Image],
    boxes: dict[str, list[cxrgaze.boxes.Box]],
    lesions: cxrgaze.evaluation.Lesions
) -> tuple[list[cxrgaze.evaluation.Sample], numpy.typing.NDArray[numpy.uint8], list[cxrgaze.evaluation.Pair]]:

    samples = [cxrgaze.evaluation.Sample(sample = radiograph.image, patient = radiograph.image, labels = tuple(radiograph.labels[label] for label in cxrgaze.labels.DISEASES)) for radiograph in radiographs]
    images = numpy.stack([cxrgaze.vindrcxr.fetch(folder, radiograph) for radiograph in _track(radiographs, 'Reading images')])

    pairs = []

    for index, radiograph in enumerate(_track(radiographs, 'Drawing masks')):

        region = cxrgaze.geometry.region(radiograph.width, radiograph.height)

        for label in cxrgaze.labels.DISEASES:

            if not radiograph.labels[label] or not (mask := cxrgaze.boxes.draw(boxes.get(radiograph.image, []), label, radiograph)).any(): continue

            priors, frequency = cxrgaze.evaluation.weigh(lesions, label, None)
            pairs.append(cxrgaze.evaluation.Pair(sample = index, disease = label, certainty = None, mask = mask, region = region, priors = priors, frequency = frequency))

    return samples, images, pairs

def _write(
    path: pathlib.Path,
    rows: collections.abc.Sequence[collections.abc.Mapping[str, object]]
) -> None:

    with path.open('w', encoding = 'utf-8', newline = '') as file:

        writer = csv.DictWriter(file, fieldnames = list(rows[0]), lineterminator = '\n')
        writer.writeheader()
        writer.writerows(rows)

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
