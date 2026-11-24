# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import csv
import itertools
import json
import os
import pathlib

import cv2
import numpy
import pytest

import cxrgaze.bootstrap
import cxrgaze.explanations
import cxrgaze.labels
import cxrgaze.localisation
import cxrgaze.product
import cxrgaze.reflacx
import cxrgaze.terminal
import cxrgaze.training
import cxrgaze.vindrcxr

ARGUMENTS = [
    ['--arm', 'free', '--weight', '1'],
    ['--arm', 'paired'],
    ['--arm', 'averaged'],
    ['--arm', 'ellipse']
]

REJECTIONS = [
    ['--arm', 'free'],
    ['--arm', 'shuffled', '--weight', '0.3'],
    ['--arm', 'ellipse', '--weight', '0.3']
]

def record(
    directory: pathlib.Path,
    target: str
) -> None:

    samples = [f'xxx{index}' for index in range(8)]
    positives = [(sample, label) for index, sample in enumerate(samples) for column, label in enumerate(cxrgaze.labels.DISEASES) if (index + column) % 2 == 0]
    runs = [(arm, seed, checkpoint) for arm in cxrgaze.training.ARMS for seed in range(1, 11) for checkpoint in ('model', 'last')]
    statics = [(name, '', '') for name in ('lesion prior', 'gaze prior', 'global gaze prior', 'centre', 'uniform', 'ceiling')]

    folder = pathlib.Path(os.path.join(directory, 'evaluation', target, 'rows'))
    folder.mkdir(parents = True)

    with pathlib.Path(os.path.join(folder, 'pairs.csv')).open('w', encoding = 'utf-8', newline = '') as file:

        writer = csv.writer(file, lineterminator = '\n')
        writer.writerow(['sample', 'patient', 'disease', 'certainty', 'source', 'seed', 'checkpoint', 'auc', 'pa', 'box', 'outside', 'plain', *(f'iou {threshold:g}' for threshold in cxrgaze.localisation.THRESHOLDS), 'hit'])
        writer.writerows([sample, sample, label, 3, source, seed, checkpoint, 0.7 if source == 'paired' else 0.6, 0.5, '', 0.5, 0.5, *[0.5] * len(cxrgaze.localisation.THRESHOLDS), 0.5] for source, seed, checkpoint in [*runs, *statics] for sample, label in positives)

    with pathlib.Path(os.path.join(folder, 'predictions.csv')).open('w', encoding = 'utf-8', newline = '') as file:

        writer = csv.writer(file, lineterminator = '\n')
        writer.writerow(['sample', 'patient', 'disease', 'label', 'arm', 'seed', 'checkpoint', 'probability'])
        writer.writerows([sample, sample, label, int((sample, label) in positives), arm, seed, checkpoint, (index + 1) / 10] for arm, seed, checkpoint in runs for index, sample in enumerate(samples) for label in cxrgaze.labels.DISEASES)

    pathlib.Path(os.path.join(directory, 'evaluation', 'validation')).mkdir(exist_ok = True)

    pathlib.Path(os.path.join(directory, 'evaluation', 'validation', 'thresholds.json')).write_text(json.dumps({'iou': dict.fromkeys(cxrgaze.labels.DISEASES, 0.5), 'youden': []}), encoding = 'utf-8')

def test_terminal_version_option(
    capsys: pytest.CaptureFixture[str]
) -> None:

    expected = f'{cxrgaze.product.COMMAND} {cxrgaze.product.VERSION}'

    with pytest.raises(SystemExit) as exception: cxrgaze.terminal.main(['--version'])

    assert exception.value.code == 0
    assert capsys.readouterr().out.strip() == expected

def test_terminal_command_missing(
    capsys: pytest.CaptureFixture[str]
) -> None:

    with pytest.raises(SystemExit) as exception: cxrgaze.terminal.main([])

    assert exception.value.code == 2
    assert 'required: <command>' in capsys.readouterr().err

class TestTerminalCommandCohort:

    def test_table(
        self,
        dataset: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        directory = pathlib.Path(os.path.join(tmp_path, 'yyy'))
        directory.mkdir()

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(dataset))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(directory))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(directory))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(directory))

        for source in cxrgaze.vindrcxr.scan(dataset): cxrgaze.vindrcxr.locate(pathlib.Path(os.path.join(directory, cxrgaze.vindrcxr.FOLDER)), source).parent.mkdir(parents = True, exist_ok = True)

        conversions = [cxrgaze.vindrcxr.convert(source, cxrgaze.vindrcxr.locate(pathlib.Path(os.path.join(directory, cxrgaze.vindrcxr.FOLDER)), source)) for source in cxrgaze.vindrcxr.scan(dataset)]
        cxrgaze.vindrcxr.save(pathlib.Path(os.path.join(directory, cxrgaze.vindrcxr.FOLDER)), conversions)

        assert cxrgaze.terminal.main(['cohort']) == 0

        output = capsys.readouterr()

        assert output.out.startswith('reflacx.csv: 7 readings (phase 1: 1, phase 2: 1, phase 3: 5)\npatients: 6, images: 7, missing JPG. files: 0\n')
        assert '\n\nimages by view: AP 4, PA 3\nimages by sex: F 3, M 1, unknown 3\nimages by age band: <40 1, 40-59 1, 60-79 1, 80+ 1, unknown 3\n\n' in output.out
        assert '\n\nphase 3 readings (patients): train 4 (3), validation 0 (0), test 1 (1)\n\n' in output.out
        assert 'Atelectasis positives (certainty >= 3): train 3, validation 0, test 0\n' in output.out
        assert 'Consolidation positives (certainty >= 3): train 0, validation 0, test 1\n' in output.out
        assert '\n\nellipses: 10 in 7 readings, masks: 7 (primary positives, certainty >= 3), empty: 0\nfixations: 10 in 6 readings, heatmaps: 6, empty: 0\n\n' in output.out
        assert '\n\nvindr-cxr.csv: 3 images (train: 2, test: 1)\n\n' in output.out
        assert 'Enlarged cardiac silhouette positives (2 or more of 3 readers in train): train 1, test 0\n' in output.out
        assert 'Pleural abnormality positives (2 or more of 3 readers in train): train 1, test 1\n' in output.out
        assert '\n\nboxes: 3 in 1 test images, masks: 2 (test positives), empty: 0; test images with a box mask of a primary disease: 1 of 1\n\n' in output.out
        assert '\n\nphase 1: 1 readings of 1 images (1 patients), 1 with gaze\nphase 2: 1 readings of 1 images (1 patients), 0 with gaze\nphase 3: 5 readings of 5 images (4 patients), 5 with gaze\nreaders: phases 1 and 2, left out: 0 images (0 patients) of patients in train or validation\n\n' in output.out
        assert '\n\ntrain: 4 images (3 patients), 3 with a mask of a primary disease\ntrain images by view: AP 2, PA 2\ntrain images by sex: F 2, M 0, unknown 2\ntrain images by age band: <40 0, 40-59 0, 60-79 1, 80+ 1, unknown 2; age: median 84 (quartiles 81.5 to 86.5)\ntrain fixations: 5 in 4 readings, with part of the image off screen: 1 (20.0%); image share on screen in those: median 0.667 (quartiles 0.667 to 0.667)\n\n' in output.out
        assert '\n\nvalidation: 0 images (0 patients), 0 with a mask of a primary disease\nvalidation images by view: none\n' in output.out
        assert '\n\nreaders: 2 images (2 patients), 1 with a mask of a primary disease\n' in output.out
        assert 'readers images by age band: <40 1, 40-59 1, 60-79 0, 80+ 0, unknown 0; age: median 44.5 (quartiles 37.25 to 51.75)\nreaders fixations: 2 in 1 readings, with part of the image off screen: 0\n\n' in output.out
        assert '\n\nAtelectasis lesion prior: 3 train readings, centre (97.1, 74.7)\nConsolidation lesion prior: 0 train readings\n' in output.out
        assert '\n\nAtelectasis lesion prior (VinDr-CXR boxes): 0 train images\n' in output.out
        assert 'Enlarged cardiac silhouette lesion prior (VinDr-CXR boxes): 1 train images, centre (112.0, 74.5)\n' in output.out
        assert 'Pleural abnormality gaze prior: 1 train readings, centre (102.8, 121.7)\n' in output.out
        assert '\nglobal gaze prior: 4 train readings, centre (109.7, 114.4)\n\n' in output.out
        assert output.out.endswith('\n\nshuffled donors (seed 0): 4 train readings, same patient: 0\nmatched donors (seed 0): 4 train readings in 3 patterns, exact: 2, same patient: 0\n')
        assert output.err == ''
        assert pathlib.Path(os.path.join(directory, 'reflacx.csv')).is_file()
        assert pathlib.Path(os.path.join(directory, 'vindr-cxr.csv')).is_file()

    def test_absence(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv('CXRGAZE_DATASET_DIRECTORY', raising = False)
        monkeypatch.delenv('CXRGAZE_COHORT_DIRECTORY', raising = False)
        monkeypatch.delenv('CXRGAZE_CACHE_DIRECTORY', raising = False)
        monkeypatch.delenv('CXRGAZE_OUTPUT_DIRECTORY', raising = False)

        assert cxrgaze.terminal.main(['cohort']) == 1

        output = capsys.readouterr()

        assert output.out == ''
        assert 'CXRGAZE_DATASET_DIRECTORY is required' in output.err

    def test_failure(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['cohort']) == 1

        output = capsys.readouterr()

        assert output.out == ''
        assert 'metadata_phase_1.csv is missing' in output.err
        assert not pathlib.Path(os.path.join(tmp_path, 'reflacx.csv')).exists()

class TestTerminalCommandConvert:

    def test_images(
        self,
        dataset: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        directory = pathlib.Path(os.path.join(tmp_path, 'yyy'))
        directory.mkdir()

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(dataset))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(directory))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(directory))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(directory))

        assert cxrgaze.terminal.main(['convert']) == 0

        output = capsys.readouterr()

        assert output.out == 'conversions.csv: 3 images (train: 2, test: 1), converted now: 3\n\nphotometric interpretation: MONOCHROME1 1, MONOCHROME2 2\nbits stored: 12 1, 14 1, 16 1\n'
        assert output.err == ''
        assert pathlib.Path(os.path.join(directory, 'vindr-cxr', 'test', 'xxx3.jpg')).is_file()

        assert cxrgaze.terminal.main(['convert']) == 0
        assert capsys.readouterr().out.startswith('conversions.csv: 3 images (train: 2, test: 1), converted now: 0\n')

    def test_failure(
        self,
        dataset: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        pathlib.Path(os.path.join(dataset, *cxrgaze.vindrcxr.ROOT, 'train', 'xxx1.dicom')).write_bytes(b'xxx')

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(dataset))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['convert']) == 1

        output = capsys.readouterr()

        assert output.out.startswith('conversions.csv: 2 images (train: 1, test: 1), converted now: 2\n')
        assert output.err == 'ERROR: conversions failed: InvalidDicomError 1\n'

class TestTerminalCommandResize:

    def test_images(
        self,
        dataset: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        for reading in cxrgaze.reflacx.read(dataset): cv2.imwrite(str(cxrgaze.reflacx.locate(dataset, reading)), numpy.zeros((reading.height, reading.width), dtype = numpy.uint8))

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(dataset))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['convert']) == 0

        capsys.readouterr()

        assert cxrgaze.terminal.main(['resize']) == 0

        output = capsys.readouterr()

        assert output.out == 'reflacx: 7 of 7 images resized\nvindr-cxr: 3 of 3 images resized\n'
        assert output.err == ''
        assert len(list(pathlib.Path(os.path.join(tmp_path, 'reflacx')).glob('*.png'))) == 7
        assert len(list(pathlib.Path(os.path.join(tmp_path, 'vindr-cxr')).glob('*/*.png'))) == 3

    def test_failure(
        self,
        dataset: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(dataset))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['convert']) == 0

        pathlib.Path(os.path.join(tmp_path, 'vindr-cxr', 'train', 'xxx1.jpg')).unlink()
        capsys.readouterr()

        assert cxrgaze.terminal.main(['resize']) == 1

        output = capsys.readouterr()

        assert output.out == 'reflacx: 0 of 7 images resized\nvindr-cxr: 2 of 3 images resized\n'
        assert output.err == 'ERROR: A MIMIC-CXR-JPG file is missing or unreadable: 7\nERROR: A VinDr-CXR JPG. file is missing or unreadable; run cxrgaze convert first: 1\n'

    def test_conversion(
        self,
        dataset: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(dataset))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['resize']) == 1

        output = capsys.readouterr()

        assert output.out == ''
        assert output.err == 'ERROR: conversions.csv lacks images: 3; run cxrgaze convert first\n'

class TestTerminalCommandTrain:

    @pytest.mark.parametrize('arguments', ARGUMENTS)
    def test_weight(
        self,
        arguments: list[str],
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        assert cxrgaze.terminal.main(['train', '--seed', '0', *arguments]) == 2

        output = capsys.readouterr()

        assert output.out == ''
        assert 'Give --weight for the paired, shuffled, matched, averaged and ellipse arms, and not for the free arm' in output.err

    @pytest.mark.parametrize('arguments', REJECTIONS)
    def test_positive(
        self,
        arguments: list[str],
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        assert cxrgaze.terminal.main(['train', '--seed', '0', '--positive', *arguments]) == 2

        output = capsys.readouterr()

        assert output.out == ''
        assert 'Give --positive only for the paired and matched arms' in output.err

    def test_absence(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv('CXRGAZE_DATASET_DIRECTORY', raising = False)

        assert cxrgaze.terminal.main(['train', '--arm', 'paired', '--seed', '0', '--weight', '1']) == 1

        output = capsys.readouterr()

        assert output.out == ''
        assert 'CXRGAZE_DATASET_DIRECTORY is required' in output.err

class TestTerminalCommandCheck:

    def test_model(
        self,
        dataset: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        for reading in cxrgaze.reflacx.read(dataset): cv2.imwrite(str(cxrgaze.reflacx.locate(dataset, reading)), numpy.zeros((reading.height, reading.width), dtype = numpy.uint8))

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(dataset))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['convert']) == 0
        assert cxrgaze.terminal.main(['resize']) == 0

        capsys.readouterr()

        assert cxrgaze.terminal.main(['check']) == 1

        output = capsys.readouterr()

        assert output.out == ''
        assert output.err == 'ERROR: The provisional model is missing; run cxrgaze train --arm paired --seed 0 --weight 0.3 first\n'

    def test_absence(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv('CXRGAZE_DATASET_DIRECTORY', raising = False)

        assert cxrgaze.terminal.main(['check']) == 1

        output = capsys.readouterr()

        assert output.out == ''
        assert 'CXRGAZE_DATASET_DIRECTORY is required' in output.err

class TestTerminalCommandEvaluate:

    def test_checkpoints(
        self,
        dataset: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(dataset))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['evaluate', 'validation']) == 1

        output = capsys.readouterr()

        assert output.out == ''
        assert output.err == 'ERROR: Checkpoints of the main runs are missing: 100\n'

    def test_thresholds(
        self,
        dataset: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(dataset))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['evaluate', 'test']) == 1

        output = capsys.readouterr()

        assert output.out == ''
        assert output.err == 'ERROR: thresholds.json of the validation is missing; run cxrgaze evaluate validation first\n'

    def test_repetition(
        self,
        dataset: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        pathlib.Path(os.path.join(tmp_path, 'evaluation', 'external')).mkdir(parents = True)

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(dataset))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['evaluate', 'external']) == 1

        output = capsys.readouterr()

        assert output.out == ''
        assert output.err == 'ERROR: evaluation/external exists, and each test set is evaluated once\n'

    def test_effect(
        self,
        dataset: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        folder = pathlib.Path(os.path.join(tmp_path, 'evaluation', 'validation'))
        folder.mkdir(parents = True)

        pathlib.Path(os.path.join(folder, 'thresholds.json')).write_text('{}', encoding = 'utf-8')

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(dataset))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['evaluate', 'test']) == 1

        output = capsys.readouterr()

        assert output.out == ''
        assert output.err == 'ERROR: analysis/validation/mde.json is missing; run cxrgaze analyse validation first\n'

    def test_target(
        self,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        with pytest.raises(SystemExit) as exception: cxrgaze.terminal.main(['evaluate'])

        assert exception.value.code == 2
        assert 'the following arguments are required: target' in capsys.readouterr().err

class TestTerminalCommandAnalyse:

    def test_estimates(
        self,
        dataset: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        for reading in cxrgaze.reflacx.read(dataset): cv2.imwrite(str(cxrgaze.reflacx.locate(dataset, reading)), numpy.zeros((reading.height, reading.width), dtype = numpy.uint8))

        record(tmp_path, 'validation')

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(dataset))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))
        monkeypatch.setattr(cxrgaze.bootstrap, 'REPLICATES', 5)

        assert cxrgaze.terminal.main(['convert']) == 0
        assert cxrgaze.terminal.main(['resize']) == 0

        capsys.readouterr()

        assert cxrgaze.terminal.main(['analyse', 'validation']) == 0

        lines = capsys.readouterr().out.splitlines()
        effect = json.loads(pathlib.Path(os.path.join(tmp_path, 'analysis', 'validation', 'mde.json')).read_text(encoding = 'utf-8'))

        with pathlib.Path(os.path.join(tmp_path, 'analysis', 'validation', 'estimates.csv')).open(encoding = 'utf-8', newline = '') as file: rows = list(csv.DictReader(file))

        assert lines[0] == 'analysis/validation: 8 patients, 10 seeds, 5 replicates (seed 0), intervals at 95%'
        assert 'paired - matched, model: lesion-prior AUC. +0.100 (+0.100 to +0.100), SE. 0.000 (patients 0.000, seeds 0.000); AUROC. +0.000 (+0.000 to +0.000), SE. 0.000 (patients 0.000, seeds 0.000)' in lines
        assert list(rows[0]) == ['estimand', 'metric', 'checkpoint', 'certainty', 'disease', 'excluded', 'estimate', 'lower', 'upper', 'error', 'patients', 'seeds']
        assert {row['estimand'] for row in rows if row['metric'] == 'auroc'} == {*cxrgaze.training.ARMS, 'paired - matched', 'paired - shuffled', 'paired - averaged', 'paired - free', 'shuffled - free', 'matched - free', 'averaged - free'}
        assert lines[-1] == 'minimum detectable effect of paired - matched at 80% power: test 0.000 (SE. 0.000: patients 0.000, seeds 0.000), external 0.000 (SE. 0.000: patients 0.000, seeds 0.000)'
        assert effect['validation']['pairs'] == dict.fromkeys(cxrgaze.labels.DISEASES, 4)
        assert effect['test']['pairs'] == {'Consolidation': 1}
        assert effect['external']['pairs'] == {'Lung nodule or mass': 1, 'Pleural abnormality': 1}

    def test_hypotheses(
        self,
        dataset: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        for reading in cxrgaze.reflacx.read(dataset): cv2.imwrite(str(cxrgaze.reflacx.locate(dataset, reading)), numpy.zeros((reading.height, reading.width), dtype = numpy.uint8))

        record(tmp_path, 'test')

        folder = pathlib.Path(os.path.join(tmp_path, 'analysis', 'validation'))
        folder.mkdir(parents = True)

        pathlib.Path(os.path.join(folder, 'mde.json')).write_text(json.dumps({'test': {'effect': 0.05}, 'external': {'effect': 0.04}}), encoding = 'utf-8')

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(dataset))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))
        monkeypatch.setattr(cxrgaze.bootstrap, 'REPLICATES', 5)

        assert cxrgaze.terminal.main(['convert']) == 0
        assert cxrgaze.terminal.main(['resize']) == 0

        capsys.readouterr()

        assert cxrgaze.terminal.main(['analyse', 'test']) == 0

        lines = capsys.readouterr().out.splitlines()

        with pathlib.Path(os.path.join(tmp_path, 'analysis', 'test', 'hypotheses.csv')).open(encoding = 'utf-8', newline = '') as file: rows = list(csv.DictReader(file))

        assert lines[-4:] == [
            'H1 paired - matched: lesion-prior AUC. +0.100 (+0.100 to +0.100), confirmatory, success, above the minimum detectable effect (0.050)',
            'H2 paired - shuffled: lesion-prior AUC. +0.100 (+0.100 to +0.100), confirmatory, success, above the minimum detectable effect (0.050)',
            'H3 paired - averaged: lesion-prior AUC. +0.100 (+0.100 to +0.100), confirmatory, success, above the minimum detectable effect (0.050)',
            'secondary paired - matched, Lung nodule or mass: AUROC. +0.000 (+0.000 to +0.000), secondary, no success'
        ]

        assert [row['hypothesis'] for row in rows] == ['H1', 'H2', 'H3', 'secondary']

    def test_effect(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        record(tmp_path, 'external')

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['analyse', 'external']) == 1

        output = capsys.readouterr()

        assert output.out == ''
        assert output.err == 'ERROR: analysis/validation/mde.json is missing; run cxrgaze analyse validation first\n'

    def test_rows(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['analyse', 'test']) == 1

        output = capsys.readouterr()

        assert output.out == ''
        assert output.err == 'ERROR: evaluation/test/rows/pairs.csv is missing; run cxrgaze evaluate test first\n'

class TestTerminalCommandDiagnose:

    def test_checkpoints(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['diagnose']) == 1

        output = capsys.readouterr()

        assert output.out == ''
        assert output.err == 'ERROR: Checkpoints of the main runs are missing: 100\n'

    def test_controls(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        for arm, seed, checkpoint in itertools.product(cxrgaze.training.ARMS, range(1, 11), ('model', 'last')):

            folder = pathlib.Path(os.path.join(tmp_path, 'classifier', arm, '0' if arm == 'free' else '0.3', str(seed)))
            folder.mkdir(parents = True, exist_ok = True)
            pathlib.Path(os.path.join(folder, f'{checkpoint}.pt')).touch()

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['diagnose']) == 1

        output = capsys.readouterr()

        assert output.out == ''
        assert output.err == 'ERROR: Checkpoints of the ellipse arm are missing: 20; run cxrgaze train --arm ellipse first\n'

    def test_positive(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        for arm, seed, checkpoint in itertools.product((*cxrgaze.training.ARMS, cxrgaze.training.CONTROL), range(1, 11), ('model', 'last')):

            folder = pathlib.Path(os.path.join(tmp_path, 'classifier', arm, '0' if arm == 'free' else '0.3', str(seed)))
            folder.mkdir(parents = True, exist_ok = True)
            pathlib.Path(os.path.join(folder, f'{checkpoint}.pt')).touch()

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['diagnose']) == 1

        output = capsys.readouterr()

        assert output.out == ''
        assert output.err == 'ERROR: Checkpoints of the positive arms are missing: 40; run cxrgaze train --positive for the paired and matched arms first\n'

class TestTerminalCommandProbe:

    def test_checkpoints(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['probe', 'test']) == 1

        output = capsys.readouterr()

        assert output.out == ''
        assert output.err == 'ERROR: Checkpoints of the main runs are missing: 100\n'

    def test_thresholds(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        folders = [os.path.join(arm, '0' if arm == 'free' else '0.3') for arm in (*cxrgaze.training.ARMS, cxrgaze.training.CONTROL)] + [os.path.join('positive', arm, '0.3') for arm in cxrgaze.training.POSITIVE]

        for folder, seed, checkpoint in itertools.product(folders, range(1, 11), ('model', 'last')):

            path = pathlib.Path(os.path.join(tmp_path, 'classifier', folder, str(seed)))
            path.mkdir(parents = True, exist_ok = True)
            pathlib.Path(os.path.join(path, f'{checkpoint}.pt')).touch()

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['probe', 'external']) == 1

        output = capsys.readouterr()

        assert output.out == ''
        assert output.err == 'ERROR: evaluation/validation/thresholds.json is missing; run cxrgaze evaluate validation first\n'

    def test_target(
        self,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        with pytest.raises(SystemExit) as exception: cxrgaze.terminal.main(['probe'])

        assert exception.value.code == 2
        assert 'the following arguments are required: target' in capsys.readouterr().err

class TestTerminalCommandBalance:

    def test_report(
        self,
        dataset: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(dataset))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['balance']) == 0

        output = capsys.readouterr()

        with pathlib.Path(os.path.join(tmp_path, 'diagnosis', 'train', 'donors.csv')).open(encoding = 'utf-8', newline = '') as file: rows = list(csv.DictReader(file))

        assert output.out.splitlines() == [
            'diagnosis/train: 4 train readings with gaze, seeds 1 to 10',
            '',
            'shuffled donors: fallbacks 0; means over seeds: same diseases 32.5% (Hamming distance 1.00), same view 65.0%, sex nan%, age band nan%',
            'matched donors: fallbacks 2; means over seeds: same diseases 50.0% (Hamming distance 0.50), same view 50.0%, sex nan%, age band nan%'
        ]

        assert output.err == ''
        assert list(rows[0]) == ['arm', 'seed', 'readings', 'fallbacks', 'exact', 'distance', 'view', 'sex', 'age']
        assert [(row['arm'], row['seed']) for row in rows] == [(arm, str(seed)) for arm in ('shuffled', 'matched') for seed in range(1, 11)]

    def test_failure(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['balance']) == 1

        output = capsys.readouterr()

        assert output.out == ''
        assert output.err == 'ERROR: metadata_phase_1.csv is missing\n'
        assert not pathlib.Path(os.path.join(tmp_path, 'diagnosis')).exists()

class TestTerminalCommandProfile:

    def test_report(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        monkeypatch.setattr(cxrgaze.explanations, 'DURATION', 0.01)

        assert cxrgaze.terminal.main(['profile']) == 0

        output = capsys.readouterr()

        assert output.out.startswith('classifier: 6953734 trainable parameters, 2.755 billion multiply-accumulate operations on one image of 224 by 224 pixels\nexplanation maps of one image: median ')
        assert ' runs, device ' in output.out
        assert output.err == ''

class TestTerminalCommandExport:

    def test_files(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        record(tmp_path, 'test')

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_COHORT_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_CACHE_DIRECTORY', str(tmp_path))
        monkeypatch.setenv('CXRGAZE_OUTPUT_DIRECTORY', str(tmp_path))

        assert cxrgaze.terminal.main(['export']) == 0

        output = capsys.readouterr()

        assert output.out == 'export: evaluation/validation 1, and README.md\n'
        assert not pathlib.Path(os.path.join(tmp_path, 'export', 'evaluation', 'test')).exists()
