# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Donors of gaze for the shuffled and matched arms."""

import collections
import collections.abc

import numpy.random

import cxrgaze.labels
import cxrgaze.reflacx

class DonorError(Exception):

    """Raised when the readings leave a reading without a donor from another patient."""

def shuffle(
    readings: collections.abc.Iterable[cxrgaze.reflacx.Reading],
    *,
    generator: numpy.random.Generator
) -> dict[str, str]:

    """Gives each reading the gaze of another patient's reading, using every reading once.

    The donors form a permutation of the readings, drawn uniformly among
    those in which no reading gets a reading of its own patient.

    Args:
        readings: Readings to shuffle, such as the training readings with gaze.
        generator: Source of random numbers, seeded with the model's seed.

    Returns:
        The donor of each reading, both by reading identifier, in the order of
        the readings.

    Raises:
        DonorError: One patient holds more than half of the readings, so no
                    such permutation exists. The message gives the count of readings.
    """

    members = list(readings)

    if (donors := _derange(members, generator = generator)) is None: raise DonorError(f'One patient holds more than half of the readings: {len(members)}')

    return donors

def match(
    readings: collections.abc.Iterable[cxrgaze.reflacx.Reading],
    *,
    generator: numpy.random.Generator
) -> dict[str, str]:

    """Gives each reading the gaze of another patient's reading with the same diseases.

    The readings are grouped by their pattern (see pattern), and within each
    group the donors form a permutation as in shuffle. A group where no such
    permutation exists, because one patient holds more than half of it, as
    in a group of one, leaves its readings to take a donor at random from the
    other patients' readings whose pattern is nearest by Hamming distance,
    their own group included. Such a donor can give its gaze more than once.

    Args:
        readings: Readings to match, such as the training readings with gaze.
        generator: Source of random numbers, seeded with the model's seed.

    Returns:
        The donor of each reading, both by reading identifier, in the order of
        the readings.

    Raises:
        DonorError: All readings come from one patient. The message gives the
                    count of readings.
    """

    members = list(readings)
    patterns = {reading.reading: pattern(reading) for reading in members}

    if len({reading.patient for reading in members}) == 1: raise DonorError(f'All readings come from one patient: {len(members)}')

    groups = collections.defaultdict(list)
    donors = {}

    for reading in members: groups[patterns[reading.reading]].append(reading)

    for group in groups.values():

        if (permutation := _derange(group, generator = generator)) is not None: donors.update(permutation)

    for reading in members:

        if reading.reading in donors: continue

        others = [other for other in members if other.patient != reading.patient]
        distances = [sum(mine != theirs for mine, theirs in zip(patterns[reading.reading], patterns[other.reading], strict = True)) for other in others]
        closest = min(distances)
        nearest = [other for other, distance in zip(others, distances, strict = True) if distance == closest]
        donors[reading.reading] = nearest[generator.integers(len(nearest))].reading

    return {reading.reading: donors[reading.reading] for reading in members}

def fallbacks(
    readings: collections.abc.Iterable[cxrgaze.reflacx.Reading]
) -> set[str]:

    """Tells which readings match gives a donor by the nearest pattern instead of within their group.

    They are the readings of the groups in which one patient holds more than
    half of the readings, so that no permutation of the group gives every
    reading another patient's; they are the same for every seed.

    Args:
        readings: Readings to match, as given to match.

    Returns:
        The identifiers of those readings.
    """

    members = list(readings)
    sizes = collections.Counter(pattern(reading) for reading in members)
    counts = collections.Counter((pattern(reading), reading.patient) for reading in members)
    crowded = {group for (group, _), count in counts.items() if count * 2 > sizes[group]}

    return {reading.reading for reading in members if pattern(reading) in crowded}

def pattern(
    reading: cxrgaze.reflacx.Reading
) -> tuple[bool, ...]:

    """Tells which primary diseases are positive in a reading.

    Args:
        reading: Reading to describe.

    Returns:
        Whether each primary disease has a certainty of THRESHOLD or more, in
        the order of cxrgaze.labels.DISEASES.
    """

    return tuple((reading.certainties[label] or 0) >= cxrgaze.labels.THRESHOLD for label in cxrgaze.labels.DISEASES)

def _derange(
    readings: list[cxrgaze.reflacx.Reading],
    *,
    generator: numpy.random.Generator
) -> dict[str, str] | None:

    # Such a permutation exists exactly when no patient holds more than half of
    # the readings (Hall's marriage theorem); rejection keeps the draw uniform.
    if max(collections.Counter(reading.patient for reading in readings).values(), default = 0) * 2 > len(readings): return None

    while True:

        order = generator.permutation(len(readings)).tolist()

        if all(reading.patient != readings[index].patient for reading, index in zip(readings, order, strict = True)): return {reading.reading: readings[index].reading for reading, index in zip(readings, order, strict = True)}
