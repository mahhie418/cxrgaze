import os
import pathlib

import cv2
import numpy
import pytest

import cxrgaze.product
import cxrgaze.reflacx
import cxrgaze.terminal
import cxrgaze.vindrcxr

ARGUMENTS = [
    ['--arm', 'free', '--weight', '1'],
    ['--arm', 'paired'],
    ['--arm', 'averaged']
]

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
        assert '\n\nboxes: 3 in 1 test images, masks: 2 (test positives), empty: 0\n\n' in output.out
        assert '\n\nAtelectasis lesion prior: 3 train readings, centre (97.1, 74.7)\nConsolidation lesion prior: 0 train readings\n' in output.out
        assert '\n\nAtelectasis lesion prior (VinDr-CXR boxes): 0 train images\n' in output.out
        assert 'Enlarged cardiac silhouette lesion prior (VinDr-CXR boxes): 1 train images, centre (112.0, 74.5)\n' in output.out
        assert 'Pleural abnormality gaze prior: 1 train readings, centre (102.8, 121.7)\n' in output.out
        assert '\nglobal gaze prior: 4 train readings, centre (109.7, 114.4)\n\n' in output.out
        assert output.out.endswith('\n\nshuffled donors (seed 0): 4 train readings, same patient: 0\nmatched donors (seed 0): 4 train readings in 3 patterns, exact: 2, same patient: 0\n')
        assert output.err == ''
        assert pathlib.Path(os.path.join(directory, 'reflacx.csv')).is_file()
        assert pathlib.Path(os.path.join(directory, 'vindr-cxr.csv')).is_file()

    def test_missing(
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
        assert output.err == 'ERROR: conversions.csv lacks images, so run the convert command first: 3\n'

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
        assert 'Give --weight for the paired, shuffled, matched and averaged arms, and not for the free arm' in output.err

    def test_missing(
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

    def test_missing(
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

    def test_target(
        self,
        capsys: pytest.CaptureFixture[str]
    ) -> None:

        with pytest.raises(SystemExit) as exception: cxrgaze.terminal.main(['evaluate'])

        assert exception.value.code == 2
        assert 'the following arguments are required: target' in capsys.readouterr().err
