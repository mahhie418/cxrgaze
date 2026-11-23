# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import csv
import gzip
import os
import pathlib

import numpy
import numpy.typing
import pydicom
import pydicom.dataset
import pydicom.uid
import pytest

import cxrgaze.attributes
import cxrgaze.boxes
import cxrgaze.ellipses
import cxrgaze.fixations
import cxrgaze.labels
import cxrgaze.reflacx
import cxrgaze.vindrcxr

COLUMNS = ['id', 'split', 'eye_tracking_data_discarded', 'image', 'dicom_id', 'subject_id', 'image_size_x', 'image_size_y']

LABELS = {
    1: ['Atelectasis', 'Consolidation', 'Enlarged cardiac silhouette', 'Fibrosis', 'Mass', 'Nodule', 'Pleural effusion', 'Pleural thickening', 'Pneumothorax'],
    2: list(cxrgaze.labels.LABELS),
    3: list(cxrgaze.labels.LABELS)
}

READINGS = {
    1: [
        ('P100R000001', 'train', 'False', '10000001', 's50000001', 'xxx1', '30', '20')
    ],
    2: [
        ('P200R000001', 'test', 'True', '10000002', 's50000002', 'xxx2', '30', '20')
    ],
    3: [
        ('P300R000001', 'train', 'False', '10000003', 's50000003', 'xxx3', '20', '30'),
        ('P300R000002', 'validate', 'False', '10000003', 's50000004', 'xxx4', '20', '30'),
        ('P300R000003', 'test', 'False', '11000004', 's50000005', 'xxx5', '20', '30'),
        ('P300R000004', 'train', 'False', '10000005', 's50000006', 'xxx6', '20', '30'),
        ('P300R000005', 'train', 'False', '10000006', 's50000007', 'xxx7', '20', '30')
    ]
}

CERTAINTIES = {
    'P100R000001': {'Fibrosis': '5', 'Mass': '2', 'Nodule': '4', 'Pleural effusion': '5'},
    'P300R000001': {'Atelectasis': '5.0', 'Pleural abnormality': '3'},
    'P300R000002': {'Atelectasis': '4', 'Pneumothorax': '2'},
    'P300R000003': {'Consolidation': '5'},
    'P300R000004': {'Atelectasis': '3'}
}

ELLIPSES = {
    'P100R000001': [
        ('2', '2', '12', '10', '4', 'Nodule'),
        ('14', '4', '28', '16', '5', 'Pleural effusion'),
        ('0', '0', '6', '6', '2', 'Mass'),
        ('20', '0', '30', '8', '5', 'Fibrosis')
    ],
    'P300R000001': [
        ('2', '4', '10', '12', '5.0', 'Atelectasis'),
        ('8', '10', '18', '28', '3', 'Pleural abnormality')
    ],
    'P300R000002': [
        ('4', '4', '16', '20', '4', 'Atelectasis'),
        ('0', '20', '8', '30', '2', 'Pneumothorax')
    ],
    'P300R000003': [
        ('5', '5', '15', '25', '5', 'Consolidation')
    ],
    'P300R000004': [
        ('4', '6', '12', '14', '3', 'Atelectasis')
    ]
}

IMAGES = [
    ('xxx1', '10000001', '50000001', 'PA', '21500101'),
    ('xxx2', '10000002', '50000002', 'AP', '21500101'),
    ('xxx3', '10000003', '50000003', 'AP', '21600101'),
    ('xxx4', '10000003', '50000004', 'PA', '21700101'),
    ('xxx5', '11000004', '50000005', 'AP', '21800101'),
    ('xxx6', '10000005', '50000006', 'PA', '21800101'),
    ('xxx7', '10000006', '50000007', 'AP', '21800101'),
    ('xxx9', '19999999', '59999999', 'LATERAL', '21800101')
]

PATIENTS = [
    ('10000001', 'F', '30', '2150'),
    ('10000002', 'M', '58', '2149'),
    ('10000003', 'F', '79', '2160'),
    ('19999999', 'M', '40', '2150')
]

FIXATIONS = {
    'P100R000001': [
        ('0.0', '0.5', '15', '10', '4', '4', '0', '0', '30', '20'),
        ('0.5', '0.75', '40', '10', '4', '4', '0', '0', '30', '20')
    ],
    'P300R000001': [
        ('0', '0.25', '5', '5', '2', '2', '0', '0', '20', '30'),
        ('0.25', '1', '10', '20', '2', '2', '0', '10', '20', '30')
    ],
    'P300R000002': [
        ('0', '0.4', '10', '15', '3', '3', '0', '0', '20', '30')
    ],
    'P300R000003': [
        ('0', '0.3', '10', '15', '3', '3', '0', '0', '20', '30'),
        ('0.3', '0.5', '2', '28', '3', '3', '0', '0', '20', '30'),
        ('0.5', '0.6', '18', '2', '3', '3', '0', '0', '20', '30')
    ],
    'P300R000004': [
        ('0', '0.5', '6', '10', '3', '3', '0', '0', '20', '30')
    ],
    'P300R000005': [
        ('0', '0.5', '14', '20', '3', '3', '0', '0', '20', '30')
    ]
}

DICOMS = [
    ('train', 'xxx1', 'MONOCHROME2', 12, [[0, 1000, 2000], [3000, 4000, 4095]]),
    ('train', 'xxx2', 'MONOCHROME1', 14, [[0, 100, 200], [300, 400, 500]]),
    ('test', 'xxx3', 'MONOCHROME2', 16, [[5, 6, 7], [8, 9, 10]])
]

# pydicom declares the elements of FileMetaDataset but not those of Dataset;
# declaring the ones set here lets type checkers and editors see them.
class Radiograph(pydicom.Dataset):

    SOPClassUID: pydicom.uid.UID
    SOPInstanceUID: pydicom.uid.UID
    Rows: int
    Columns: int
    SamplesPerPixel: int
    PhotometricInterpretation: str
    BitsAllocated: int
    BitsStored: int
    HighBit: int
    PixelRepresentation: int
    PixelData: bytes

def radiograph(
    pixels: numpy.typing.NDArray[numpy.uint16],
    photometric: str,
    bits: int
) -> Radiograph:

    meta = pydicom.dataset.FileMetaDataset()
    meta.MediaStorageSOPClassUID = pydicom.uid.UID('1.2.840.10008.5.1.4.1.1.1.1')
    meta.MediaStorageSOPInstanceUID = pydicom.uid.UID('1.2.3.4')
    meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian

    dicom = Radiograph()
    dicom.file_meta = meta
    dicom.SOPClassUID = meta.MediaStorageSOPClassUID
    dicom.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    dicom.Rows, dicom.Columns = pixels.shape
    dicom.SamplesPerPixel = 1
    dicom.PhotometricInterpretation = photometric
    dicom.BitsAllocated = 16
    dicom.BitsStored = bits
    dicom.HighBit = bits - 1
    dicom.PixelRepresentation = 0
    dicom.PixelData = pixels.tobytes()

    return dicom

FINDINGS = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Nodule/Mass', 'Pleural effusion', 'Pleural thickening', 'Pneumothorax', 'No finding']

MARKS = [
    ('train', 'xxx1', 'R1', {'Cardiomegaly', 'Pleural effusion'}),
    ('train', 'xxx1', 'R2', {'Cardiomegaly', 'Pleural thickening'}),
    ('train', 'xxx1', 'R3', {'No finding'}),
    ('train', 'xxx2', 'R1', {'Atelectasis'}),
    ('train', 'xxx2', 'R2', {'No finding'}),
    ('train', 'xxx2', 'R3', {'No finding'}),
    ('test', 'xxx3', '', {'Nodule/Mass', 'Pleural thickening'})
]

BOXES = [
    ('xxx3', 'Nodule/Mass', '0', '0', '1', '1'),
    ('xxx3', 'Pleural thickening', '1', '0', '3', '2'),
    ('xxx3', 'Aortic enlargement', '0', '0', '3', '2')
]

DRAWINGS = [
    ('xxx1', 'R1', 'Cardiomegaly', '0', '0', '2', '2'),
    ('xxx1', 'R1', 'Pleural effusion', '0', '1', '1', '2'),
    ('xxx1', 'R2', 'Cardiomegaly', '1', '0', '3', '2'),
    ('xxx1', 'R2', 'Pleural thickening', '2', '0', '3', '1'),
    ('xxx1', 'R3', 'No finding', '', '', '', ''),
    ('xxx2', 'R1', 'Atelectasis', '0', '0', '1', '1'),
    ('xxx2', 'R2', 'No finding', '', '', '', ''),
    ('xxx2', 'R3', 'No finding', '', '', '', '')
]

@pytest.fixture
def dataset(
    tmp_path: pathlib.Path
) -> pathlib.Path:

    directory = pathlib.Path(os.path.join(tmp_path, 'xxx'))
    reflacx = pathlib.Path(os.path.join(directory, *cxrgaze.reflacx.ROOT))
    reflacx.mkdir(parents = True)

    for phase, readings in READINGS.items():

        rows = [[reading, partition, discarded, f'physionet.org/files/mimic-cxr/2.0.0/files/p{patient[:2]}/p{patient}/{study}/{image}.dcm', image, patient, width, height, *[CERTAINTIES.get(reading, {}).get(label, '0') for label in LABELS[phase]]] for reading, partition, discarded, patient, study, image, width, height in readings]

        with pathlib.Path(os.path.join(reflacx, f'metadata_phase_{phase}.csv')).open('w', encoding = 'utf-8', newline = '') as file: csv.writer(file).writerows([[*COLUMNS, *LABELS[phase]], *rows])

        for reading in readings:

            patient, study, image = reading[3:6]
            path = pathlib.Path(os.path.join(directory, *cxrgaze.reflacx.IMAGES, f'p{patient[:2]}', f'p{patient}', study, f'{image}.jpg'))
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_bytes(b'xxx')

            folder = pathlib.Path(os.path.join(reflacx, cxrgaze.reflacx.READINGS, reading[0]))
            folder.mkdir(parents = True)
            ellipses = [[*bounds, certainty, *[str(column == name) for column in LABELS[phase]]] for *bounds, certainty, name in ELLIPSES.get(reading[0], [])]

            with pathlib.Path(os.path.join(folder, cxrgaze.ellipses.FILE)).open('w', encoding = 'utf-8', newline = '') as file: csv.writer(file).writerows([['xmin', 'ymin', 'xmax', 'ymax', 'certainty', *LABELS[phase]], *ellipses])

            if reading[0] not in FIXATIONS: continue

            with pathlib.Path(os.path.join(folder, cxrgaze.fixations.FILE)).open('w', encoding = 'utf-8', newline = '') as file: csv.writer(file).writerows([['timestamp_start_fixation', 'timestamp_end_fixation', 'x_position', 'y_position', 'angular_resolution_x_pixels_per_degree', 'angular_resolution_y_pixels_per_degree', 'xmin_shown_from_image', 'ymin_shown_from_image', 'xmax_shown_from_image', 'ymax_shown_from_image'], *FIXATIONS[reading[0]]])

    tables = [
        (cxrgaze.attributes.METADATA, [['dicom_id', 'subject_id', 'study_id', 'ViewPosition', 'StudyDate'], *IMAGES]),
        (cxrgaze.attributes.PATIENTS, [['subject_id', 'gender', 'anchor_age', 'anchor_year'], *PATIENTS])
    ]

    for table, rows in tables:

        path = pathlib.Path(os.path.join(directory, *table))
        path.parent.mkdir(parents = True, exist_ok = True)

        with gzip.open(path, 'wt', encoding = 'utf-8', newline = '') as file: csv.writer(file).writerows(rows)

    for split, image, photometric, bits, pixels in DICOMS:

        path = pathlib.Path(os.path.join(directory, *cxrgaze.vindrcxr.ROOT, split, f'{image}.dicom'))
        path.parent.mkdir(parents = True, exist_ok = True)
        radiograph(numpy.array(pixels, dtype = numpy.uint16), photometric, bits).save_as(path, enforce_file_format = True)

    annotations = pathlib.Path(os.path.join(directory, *cxrgaze.vindrcxr.ROOT, cxrgaze.vindrcxr.ANNOTATIONS))
    annotations.mkdir()

    for split in cxrgaze.vindrcxr.SPLITS:

        readers = ['rad_id'] if split == 'train' else []
        rows = [[image, *([reader] if readers else []), *[str(int(finding in findings)) for finding in FINDINGS]] for part, image, reader, findings in MARKS if part == split]

        with pathlib.Path(os.path.join(annotations, f'image_labels_{split}.csv')).open('w', encoding = 'utf-8', newline = '') as file: csv.writer(file).writerows([['image_id', *readers, *FINDINGS], *rows])

    with pathlib.Path(os.path.join(annotations, cxrgaze.boxes.FILES['train'])).open('w', encoding = 'utf-8', newline = '') as file: csv.writer(file).writerows([['image_id', 'rad_id', 'class_name', 'x_min', 'y_min', 'x_max', 'y_max'], *DRAWINGS])

    with pathlib.Path(os.path.join(annotations, cxrgaze.boxes.FILES['test'])).open('w', encoding = 'utf-8', newline = '') as file: csv.writer(file).writerows([['image_id', 'class_name', 'x_min', 'y_min', 'x_max', 'y_max'], *BOXES, ('xxx9', 'No finding', '', '', '', '')])

    return directory
