"""Images of VinDr-CXR and their conversion from DICOM to JPG."""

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

ROOT = ('physionet.org', 'files', 'vindr-cxr', '1.0.0')
SPLITS = ('train', 'test')

# Folder of the JPGs and their record, under the cache directory.
FOLDER = 'vindr-cxr'
RECORD = 'conversions.csv'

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
