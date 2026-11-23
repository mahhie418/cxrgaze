# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Certainty labels of REFLACX readings."""

import collections.abc
import math

LABELS = (
    'Abnormal mediastinal contour', 'Acute fracture', 'Atelectasis', 'Consolidation', 'Enlarged cardiac silhouette',
    'Enlarged hilum', 'Groundglass opacity', 'Hiatal hernia', 'High lung volume / emphysema', 'Interstitial lung disease',
    'Lung nodule or mass', 'Pleural abnormality', 'Pneumothorax', 'Pulmonary edema'
)
DISEASES = ('Atelectasis', 'Consolidation', 'Enlarged cardiac silhouette', 'Lung nodule or mass', 'Pleural abnormality', 'Pneumothorax')

# Highest certainty, Consistent with (over 90 %), and the lowest certainty of a positive label,
# Possibly (about 50 %), the cut of the REFLACX authors (Bigolin Lanfredi et al. 2022).
MAXIMUM = 5
THRESHOLD = 3

# Phase 1 names some labels differently. The sources of the primary diseases follow
# CheXpert's labels and the REFLACX label hierarchy (Bigolin Lanfredi et al. 2022, Figure 5).
_SOURCES = {
    'Atelectasis': ('Atelectasis',),
    'Consolidation': ('Consolidation',),
    'Enlarged cardiac silhouette': ('Enlarged cardiac silhouette',),
    'Lung nodule or mass': ('Mass', 'Nodule'),
    'Pleural abnormality': ('Pleural effusion', 'Pleural thickening'),
    'Pneumothorax': ('Pneumothorax',)
}

def columns(
    phase: int
) -> tuple[str, ...]:

    """Lists the metadata columns that hold the certainty labels of a phase.

    Args:
        phase: Collection phase.

    Returns:
        The column names, in alphabetical order.
    """

    if phase != 1: return LABELS

    return tuple(sorted({source for sources in _SOURCES.values() for source in sources}))

def sources(
    label: str,
    phase: int
) -> tuple[str, ...]:

    """Lists the columns of a phase that a label is read from.

    Args:
        label: Label (see LABELS).
        phase: Collection phase.

    Returns:
        The column names; empty when the phase does not give the label.
    """

    if phase != 1: return (label,)

    return _SOURCES.get(label, ())

def read(
    row: collections.abc.Mapping[str, str],
    phase: int
) -> dict[str, int | None]:

    """Reads the certainty of every label from one metadata row.

    Phases 2 and 3 give every label directly. Phase 1 gives only the primary
    diseases, each as the largest certainty among its source labels; the other
    labels are None.

    Args:
        row: Metadata row, by column name.
        phase: Collection phase of the row.

    Returns:
        Certainty from 0 (not selected) to 5, by label.

    Raises:
        ValueError: A certainty is not a whole number from 0 to 5.
    """

    if phase != 1: return {label: parse(row[label]) for label in LABELS}

    return {label: max(parse(row[source]) for source in _SOURCES[label]) if label in _SOURCES else None for label in LABELS}

def parse(
    value: str
) -> int:

    """Reads one certainty as REFLACX writes it, such as 5 or 5.0.

    Args:
        value: Certainty as text.

    Returns:
        The certainty as a whole number.

    Raises:
        ValueError: The value is not a whole number from 0 to 5.
    """

    try: number = float(value)
    except ValueError: number = math.nan

    if not number.is_integer() or not 0 <= number <= MAXIMUM: raise ValueError(f'Certainties must be whole numbers from 0 to {MAXIMUM}')

    return int(number)
