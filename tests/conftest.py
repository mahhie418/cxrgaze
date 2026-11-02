import csv
import os
import pathlib

import pytest

import cxrgaze.labels
import cxrgaze.reflacx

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
        ('P300R000003', 'test', 'False', '11000004', 's50000005', 'xxx5', '20', '30')
    ]
}

CERTAINTIES = {
    'P100R000001': {'Fibrosis': '5', 'Mass': '2', 'Nodule': '4', 'Pleural effusion': '5'},
    'P300R000001': {'Atelectasis': '5.0', 'Pleural abnormality': '3'},
    'P300R000002': {'Atelectasis': '4', 'Pneumothorax': '2'},
    'P300R000003': {'Consolidation': '5'}
}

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

    return directory
