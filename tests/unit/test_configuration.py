import os
import pathlib

import pytest

import cxrgaze.configuration

ENVIRONMENTS = [
    {},
    {'CXRGAZE_DATASET_DIRECTORY': ''},
    {'CXRGAZE_DATASET_DIRECTORY': '  '}
]

@pytest.fixture
def workspace(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch
) -> pathlib.Path:

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('CXRGAZE_DATASET_DIRECTORY', raising = False)

    return tmp_path

def test_configuration_directory_relative(
    workspace: pathlib.Path
) -> None:

    directory = pathlib.Path(os.path.join(workspace, 'xxx'))
    directory.mkdir()

    settings = cxrgaze.configuration.load({'CXRGAZE_DATASET_DIRECTORY': 'xxx'})

    assert settings.cxrgaze_dataset_directory == directory.resolve()

@pytest.mark.parametrize('environment', ENVIRONMENTS)
def test_configuration_value_missing(
    environment: dict[str, str]
) -> None:

    with pytest.raises(cxrgaze.configuration.ConfigurationError, match = 'CXRGAZE_DATASET_DIRECTORY is required'): cxrgaze.configuration.load(environment)

def test_configuration_directory_missing(
    workspace: pathlib.Path
) -> None:

    with pytest.raises(cxrgaze.configuration.ConfigurationError) as exception: cxrgaze.configuration.load({'CXRGAZE_DATASET_DIRECTORY': 'xxx'})

    assert 'CXRGAZE_DATASET_DIRECTORY must be an existing directory' in str(exception.value)
    assert 'xxx' not in str(exception.value)
    assert not pathlib.Path(os.path.join(workspace, 'xxx')).exists()

def test_configuration_directory_file(
    workspace: pathlib.Path
) -> None:

    file = pathlib.Path(os.path.join(workspace, 'xxx'))
    file.write_text('xxx', encoding = 'utf-8')

    with pytest.raises(cxrgaze.configuration.ConfigurationError, match = 'must be an existing directory'): cxrgaze.configuration.load({'CXRGAZE_DATASET_DIRECTORY': 'xxx'})

def test_configuration_dotenv_reading(
    workspace: pathlib.Path
) -> None:

    directory = pathlib.Path(os.path.join(workspace, 'xxx'))
    directory.mkdir()

    file = pathlib.Path(os.path.join(workspace, '.env'))
    file.write_text('CXRGAZE_DATASET_DIRECTORY=xxx\n', encoding = 'utf-8')

    settings = cxrgaze.configuration.load()

    assert settings.cxrgaze_dataset_directory == directory.resolve()

def test_configuration_dotenv_override(
    workspace: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:

    directory = pathlib.Path(os.path.join(workspace, 'yyy'))
    directory.mkdir()

    file = pathlib.Path(os.path.join(workspace, '.env'))
    file.write_text('CXRGAZE_DATASET_DIRECTORY=xxx\n', encoding = 'utf-8')

    monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', 'yyy')
    settings = cxrgaze.configuration.load()

    assert settings.cxrgaze_dataset_directory == directory.resolve()

def test_configuration_dotenv_missing(
    workspace: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:

    monkeypatch.setenv('CXRGAZE_DATASET_DIRECTORY', str(workspace))
    settings = cxrgaze.configuration.load()

    assert settings.cxrgaze_dataset_directory == workspace.resolve()
