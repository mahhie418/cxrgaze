# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Images of VinDr-CXR, their conversion from DICOM to JPG, resized once into the cache, and their primary disease labels."""

import collections
import collections.abc
import csv
import dataclasses
import hashlib
import os
import pathlib

import cv2
import numpy
import numpy.typing
import pydicom

import cxrgaze.geometry

ROOT = ('physionet.org', 'files', 'vindr-cxr', '1.0.0')
ANNOTATIONS = 'annotations'
SPLITS = ('train', 'test')

# Folder of the JPGs and their record, under the cache directory.
FOLDER = 'vindr-cxr'
RECORD = 'conversions.csv'

TABLE = 'vindr-cxr.csv'

# VinDr-CXR labels behind each primary disease, through CheXpert's labels.
SOURCES = {
    'Atelectasis': ('Atelectasis',),
    'Consolidation': ('Consolidation',),
    'Enlarged cardiac silhouette': ('Cardiomegaly',),
    'Lung nodule or mass': ('Nodule/Mass',),
    'Pleural abnormality': ('Pleural effusion', 'Pleural thickening'),
    'Pneumothorax': ('Pneumothorax',)
}

# Readers of the three who must mark a training image: the majority vote that
# the VinDr-CXR paper uses for its label counts (Nguyen et al. 2022, Table 2).
QUORUM = 2

class VinDrCXRError(Exception):

    """Raised when the VinDr-CXR files do not have the expected layout."""

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Conversion:

    """Record of one VinDr-CXR DICOM file converted to JPG.

    Attributes:
        image: VinDr-CXR image identifier, the DICOM file name without .dicom.
        split: VinDr-CXR split of the image: train or test.
        source: SHA-256 of the DICOM file.
        target: SHA-256 of the JPG file.
        photometric: PhotometricInterpretation of the DICOM file.
        bits: BitsStored of the DICOM file.
        width: Image width in pixels, the same in both files.
        height: Image height in pixels, the same in both files.
    """

    image: str
    split: str
    source: str
    target: str
    photometric: str
    bits: int
    width: int
    height: int

@dataclasses.dataclass(frozen = True, kw_only = True, slots = True)
class Image:

    """One VinDr-CXR image with its size and primary disease labels.

    Attributes:
        image: VinDr-CXR image identifier.
        split: VinDr-CXR split of the image: train or test.
        width: Image width in pixels.
        height: Image height in pixels.
        labels: Whether each primary disease (see SOURCES) is present.
    """

    image: str
    split: str
    width: int
    height: int
    labels: dict[str, bool]

def scan(
    dataset: pathlib.Path
) -> list[pathlib.Path]:

    """Lists the DICOM files of both splits.

    Args:
        dataset: Directory that holds the physionet.org download tree.

    Returns:
        The DICOM files, split by split in name order.

    Raises:
        VinDrCXRError: A split folder is missing.
    """

    sources = []

    for split in SPLITS:

        folder = pathlib.Path(os.path.join(dataset, *ROOT, split))

        if not folder.is_dir(): raise VinDrCXRError(f'{split} is missing')

        sources.extend(sorted(folder.glob('*.dicom')))

    return sources

def locate(
    directory: pathlib.Path,
    source: pathlib.Path
) -> pathlib.Path:

    """Returns the JPG file of a DICOM file.

    Args:
        directory: Folder of the JPGs (FOLDER under the cache directory).
        source: DICOM file in a split folder.

    Returns:
        Path of the JPG file, whether or not it exists.
    """

    return pathlib.Path(os.path.join(directory, source.parent.name, f'{source.stem}.jpg'))

def convert(
    source: pathlib.Path,
    target: pathlib.Path
) -> Conversion:

    """Converts one DICOM file to JPG as the MIMIC-CXR-JPG authors did.

    The image keeps its size, so box coordinates stay valid. The JPG is
    written under a temporary name first, so an interrupted run never leaves
    a partial file under the final name.

    Args:
        source: DICOM file.
        target: JPG file to write; its folder must exist.

    Returns:
        The record of the conversion.

    Raises:
        ValueError: The image has a single value.
        OSError: The JPG cannot be written.
    """

    dicom = pydicom.dcmread(source)
    image = render(numpy.asarray(dicom.pixel_array, dtype = numpy.float64), str(dicom.PhotometricInterpretation))
    draft = target.with_name(f'.{target.name}')

    if not cv2.imwrite(str(draft), image): raise OSError(f'{target.name} cannot be written')

    draft.replace(target)

    return Conversion(
        image = source.stem,
        split = source.parent.name,
        source = _digest(source),
        target = _digest(target),
        photometric = str(dicom.PhotometricInterpretation),
        bits = int(dicom.BitsStored),
        width = int(dicom.Columns),
        height = int(dicom.Rows)
    )

def render(
    pixels: numpy.typing.NDArray[numpy.float64],
    photometric: str
) -> numpy.typing.NDArray[numpy.uint8]:

    """Turns stored pixel values into the 8-bit image of MIMIC-CXR-JPG.

    Follows the function that the MIMIC-CXR-JPG authors published in
    MIT-LCP/mimic-code issue #1013, without its de-identification step: the
    stored values, with neither the modality nor the VOI lookup table, are
    shifted to start at zero, scaled to 0 to 255 and truncated to 8 bits,
    inverted for MONOCHROME1, and equalised. Writing the result with OpenCV's
    default JPEG quality (95) completes the function.

    Args:
        pixels: Stored pixel values, with rows first.
        photometric: PhotometricInterpretation of the image.

    Returns:
        The 8-bit image.

    Raises:
        ValueError: The image has a single value.
    """

    shifted = pixels - pixels.min()

    if (maximum := shifted.max()) == 0: raise ValueError('The image has a single value')

    image = (shifted / maximum * 255).astype(numpy.uint8)

    if photometric == 'MONOCHROME1': image = cv2.bitwise_not(image)

    return numpy.asarray(cv2.equalizeHist(image), dtype = numpy.uint8)

def read(
    directory: pathlib.Path
) -> dict[str, Conversion]:

    """Reads the record of earlier conversions.

    Args:
        directory: Folder of the JPGs (FOLDER under the cache directory).

    Returns:
        The conversions by image identifier; empty when there is no record yet.
    """

    path = pathlib.Path(os.path.join(directory, RECORD))

    if not path.is_file(): return {}

    with path.open(encoding = 'utf-8', newline = '') as file: rows = list(csv.DictReader(file))

    return {row['image']: _parse(row) for row in rows}

def save(
    directory: pathlib.Path,
    conversions: collections.abc.Iterable[Conversion]
) -> pathlib.Path:

    """Writes the record of conversions, replacing an earlier one.

    Args:
        directory: Folder of the JPGs (FOLDER under the cache directory).
        conversions: Conversions to write, one row each, in split and name order.

    Returns:
        The written file.
    """

    path = pathlib.Path(os.path.join(directory, RECORD))
    draft = pathlib.Path(os.path.join(directory, f'.{RECORD}'))
    rows = sorted((dataclasses.asdict(conversion) for conversion in conversions), key = lambda row: (SPLITS.index(row['split']), row['image']))

    with draft.open('w', encoding = 'utf-8', newline = '') as file:

        writer = csv.DictWriter(file, fieldnames = [field.name for field in dataclasses.fields(Conversion)], lineterminator = '\n')
        writer.writeheader()
        writer.writerows(rows)

    draft.replace(path)

    return path

def describe(
    dataset: pathlib.Path,
    conversions: collections.abc.Mapping[str, Conversion]
) -> list[Image]:

    """Reads the primary disease labels of every image, with its size from its conversion.

    A disease is present in a test image when the consensus marks one of its
    VinDr-CXR labels, and in a training image when QUORUM of the three readers
    each mark one of them.

    Args:
        dataset: Directory that holds the physionet.org download tree.
        conversions: Conversions by image identifier (see read).

    Returns:
        The images, split by split in the order of the label tables.

    Raises:
        VinDrCXRError: A label table is missing, lacks a column or has values
                       other than 0 and 1, or an image has no conversion.
                       Messages give counts, never values.
    """

    images = []
    absences = 0

    for split in SPLITS:

        quorum = QUORUM if split == 'train' else 1

        for image, votes in _count(dataset, split).items():

            if (conversion := conversions.get(image)) is None:

                absences += 1

                continue

            images.append(Image(image = image, split = split, width = conversion.width, height = conversion.height, labels = {disease: votes[disease] >= quorum for disease in SOURCES}))

    if absences: raise VinDrCXRError(f'{RECORD} lacks images: {absences}; run cxrgaze convert first')

    return images

def write(
    images: collections.abc.Iterable[Image],
    directory: pathlib.Path
) -> pathlib.Path:

    """Writes the VinDr-CXR cohort table, replacing an earlier one.

    Args:
        images: Images to write, one row each, with one column per primary disease.
        directory: Directory of the cohort tables.

    Returns:
        The written file.
    """

    path = pathlib.Path(os.path.join(directory, TABLE))
    draft = pathlib.Path(os.path.join(directory, f'.{TABLE}'))

    with draft.open('w', encoding = 'utf-8', newline = '') as file:

        writer = csv.DictWriter(file, fieldnames = ['image', 'split', 'width', 'height', *SOURCES], lineterminator = '\n')
        writer.writeheader()
        writer.writerows({'image': image.image, 'split': image.split, 'width': image.width, 'height': image.height, **{disease: int(present) for disease, present in image.labels.items()}} for image in images)

    draft.replace(path)

    return path

def load(
    directory: pathlib.Path,
    image: Image,
    *,
    crop: bool = False
) -> numpy.typing.NDArray[numpy.uint8]:

    """Reads the JPG of an image onto the square grid.

    Args:
        directory: Folder of the JPGs (FOLDER under the cache directory).
        image: Image whose JPG is wanted.
        crop: Whether to crop the image to its centred square instead of padding it.

    Returns:
        The grayscale image, padded and resized by cxrgaze.geometry.resize,
        or cropped and resized by cxrgaze.geometry.crop.

    Raises:
        VinDrCXRError: The JPG file is missing or unreadable, or its size differs from its conversion.
    """

    if (pixels := cv2.imread(os.path.join(directory, image.split, f'{image.image}.jpg'), cv2.IMREAD_GRAYSCALE)) is None: raise VinDrCXRError('A VinDr-CXR JPG. file is missing or unreadable; run cxrgaze convert first')
    if pixels.shape != (image.height, image.width): raise VinDrCXRError(f'A VinDr-CXR JPG. file differs in size from {RECORD}')

    return (cxrgaze.geometry.crop if crop else cxrgaze.geometry.resize)(numpy.asarray(pixels, dtype = numpy.uint8))

def resize(
    directory: pathlib.Path,
    image: Image
) -> None:

    """Writes the JPG of an image on the square grid as a PNG file next to it.

    PNG is lossless, so fetch returns exactly what load does. The file is
    written under a temporary name first, so an interrupted run never leaves
    a partial file under the final name.

    Args:
        directory: Folder of the JPGs (FOLDER under the cache directory).
        image: Image whose JPG is wanted.

    Raises:
        VinDrCXRError: The JPG file is missing or unreadable, its size differs
                       from its conversion, or the PNG file cannot be written.
    """

    target = pathlib.Path(os.path.join(directory, image.split, f'{image.image}.png'))
    draft = target.with_name(f'.{target.name}')

    if not cv2.imwrite(str(draft), load(directory, image)): raise VinDrCXRError('A resized VinDr-CXR image cannot be written')

    draft.replace(target)

def fetch(
    directory: pathlib.Path,
    image: Image
) -> numpy.typing.NDArray[numpy.uint8]:

    """Reads an image as resize wrote it.

    Args:
        directory: Folder of the JPGs (FOLDER under the cache directory).
        image: Image whose PNG file is wanted.

    Returns:
        The grayscale image on the square grid.

    Raises:
        VinDrCXRError: The PNG file is missing or unreadable, or it is not on the grid.
    """

    if (pixels := cv2.imread(os.path.join(directory, image.split, f'{image.image}.png'), cv2.IMREAD_GRAYSCALE)) is None: raise VinDrCXRError('A resized VinDr-CXR image is missing or unreadable; run cxrgaze resize first')
    if pixels.shape != (cxrgaze.geometry.SIZE, cxrgaze.geometry.SIZE): raise VinDrCXRError('A resized VinDr-CXR image is not on the grid; run cxrgaze resize again')

    return numpy.asarray(pixels, dtype = numpy.uint8)

def _count(
    dataset: pathlib.Path,
    split: str
) -> dict[str, collections.Counter[str]]:

    name = f'image_labels_{split}.csv'
    path = pathlib.Path(os.path.join(dataset, *ROOT, ANNOTATIONS, name))

    if not path.is_file(): raise VinDrCXRError(f'{name} is missing')

    with path.open(encoding = 'utf-8', newline = '') as file:

        reader = csv.DictReader(file)
        rows = list(reader)

    if (missing := sorted({'image_id', *(source for sources in SOURCES.values() for source in sources)} - set(reader.fieldnames or []))): raise VinDrCXRError(f'{name} lacks columns: {', '.join(missing)}')

    votes = {}
    failures = 0

    for row in rows:

        try:

            flags = {source: _flag(row[source]) for sources in SOURCES.values() for source in sources}

        except ValueError:

            failures += 1

            continue

        votes.setdefault(row['image_id'], collections.Counter()).update(disease for disease, sources in SOURCES.items() if any(flags[source] for source in sources))

    if failures: raise VinDrCXRError(f'{name} has rows that cannot be read: {failures}')

    return votes

def _flag(
    value: str
) -> bool:

    if (number := float(value)) not in (0, 1): raise ValueError

    return number == 1

def _parse(
    row: dict[str, str]
) -> Conversion:

    return Conversion(
        image = row['image'],
        split = row['split'],
        source = row['source'],
        target = row['target'],
        photometric = row['photometric'],
        bits = int(row['bits']),
        width = int(row['width']),
        height = int(row['height'])
    )

def _digest(
    path: pathlib.Path
) -> str:

    with path.open('rb') as file: return hashlib.file_digest(file, 'sha256').hexdigest()
