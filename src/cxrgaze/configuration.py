# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Configuration read from environment variables and an optional .env file."""

import collections.abc
import dataclasses
import os
import pathlib

import dotenv

class ConfigurationError(Exception):

    """Raised when the environment does not describe a usable configuration."""

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Settings:

    """Validated settings for one run.

    Attributes:
        cxrgaze_dataset_directory: Existing directory that holds the datasets.
        cxrgaze_cohort_directory: Existing directory for the cohort tables,
                                  which hold one row for each reading.
        cxrgaze_cache_directory: Existing directory for files made from the
                                 datasets, such as the VinDr-CXR JPGs.
        cxrgaze_output_directory: Existing directory for the outputs of training,
                                  such as the classifiers' weights.
    """

    cxrgaze_dataset_directory: pathlib.Path
    cxrgaze_cohort_directory: pathlib.Path
    cxrgaze_cache_directory: pathlib.Path
    cxrgaze_output_directory: pathlib.Path

def load(
    environment: collections.abc.Mapping[str, str] | None = None
) -> Settings:

    """Validates environment variables and builds settings from them.

    Args:
        environment: Environment variables to build the settings from.
                     When None, the process environment is used, layered over
                     a .env file in the current directory if there is one.

    Returns:
        The validated settings.

    Raises:
        ConfigurationError: A variable is missing or has an invalid value.
    """

    if environment is None: environment = _read()

    return Settings(
        cxrgaze_dataset_directory = _parse('CXRGAZE_DATASET_DIRECTORY', environment),
        cxrgaze_cohort_directory = _parse('CXRGAZE_COHORT_DIRECTORY', environment),
        cxrgaze_cache_directory = _parse('CXRGAZE_CACHE_DIRECTORY', environment),
        cxrgaze_output_directory = _parse('CXRGAZE_OUTPUT_DIRECTORY', environment)
    )

def _read() -> dict[str, str]:

    values = {key: value for key, value in dotenv.dotenv_values('.env').items() if value is not None}

    return {**values, **os.environ}

def _parse(
    name: str,
    environment: collections.abc.Mapping[str, str]
) -> pathlib.Path:

    if not (value := environment.get(name, '').strip()): raise ConfigurationError(f'{name} is required')

    directory = pathlib.Path(value).expanduser().resolve()

    if not directory.is_dir(): raise ConfigurationError(f'{name} must be an existing directory')

    return directory
