# cxrgaze

cxrgaze trains chest X-ray classifiers whose class activation maps are aligned with radiologists' gaze, and tests whether the gain comes from the gaze recorded on each image. It trains a DenseNet-121 on REFLACX with five gaze targets that differ only in their correspondence with the image: the image's own gaze, another patient's gaze, another patient's gaze with the same findings, the average gaze of all readings, and none. It then scores the explanation maps on the REFLACX test split and on VinDr-CXR.

## Requirements

- Linux with an NVIDIA GPU for training, evaluation and the diagnostics.
- [uv](https://docs.astral.sh/uv/), which installs cxrgaze and the Python that it needs.
- Credentialed access on [PhysioNet](https://physionet.org/) to the datasets below. Their data use agreements forbid sharing the data, so this repository holds none, and the trained models are not released.

## Data

Download these projects from PhysioNet into one directory, keeping the `physionet.org/files/<project>/<version>` layout that PhysioNet's `wget` command creates:

| Project | Version | Used for |
|---|---|---|
| [REFLACX](https://physionet.org/content/reflacx-xray-localization/1.0.0/) | 1.0.0 | gaze, labels and lesion ellipses |
| [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/2.0.0/) | 2.0.0 | the REFLACX images and their metadata |
| [MIMIC-IV](https://physionet.org/content/mimiciv/3.1/) | 3.1 | `hosp/patients.csv.gz`, for sex and age |
| [VinDr-CXR](https://physionet.org/content/vindr-cxr/1.0.0/) | 1.0.0 | the external test set and its boxes |

## Install

```sh
git clone https://github.com/mahhie418/cxrgaze.git
cd cxrgaze
uv sync
cp .env.example .env
```

Then set the four directories in `.env`: the one that holds `physionet.org`, and one each for the cohort tables, the cache and the outputs, outside the repository.

## Run

Prepare the cohorts and the images once:

```sh
uv run cxrgaze cohort
uv run cxrgaze convert
uv run cxrgaze resize
uv run cxrgaze check
```

Train every arm with ten seeds. The gaze loss weight is 0.3, and the free arm has no gaze loss:

```sh
for seed in $(seq 1 10); do
  for arm in paired shuffled matched averaged; do
    uv run cxrgaze train --arm "$arm" --seed "$seed" --weight 0.3
  done
  uv run cxrgaze train --arm free --seed "$seed"
done
```

The positive control and the arms that keep gaze only on readings with a lesion take the same seeds:

```sh
uv run cxrgaze train --arm ellipse --seed "$seed" --weight 0.3
uv run cxrgaze train --arm paired --positive --seed "$seed" --weight 0.3
uv run cxrgaze train --arm matched --positive --seed "$seed" --weight 0.3
```

Evaluate on validation first. `analyse validation` records the minimum detectable effect of each test set, and each test set can then be evaluated once:

```sh
uv run cxrgaze evaluate validation
uv run cxrgaze analyse validation
for target in test external readers; do
  uv run cxrgaze evaluate "$target"
  uv run cxrgaze analyse "$target"
done
```

The diagnostics, the scores of the control arms and the export:

```sh
uv run cxrgaze diagnose
for target in validation test external readers; do
  uv run cxrgaze probe "$target"
done
uv run cxrgaze export
```

`export` copies the aggregates of every evaluation and analysis into one folder, without their per-image rows, which stay with the data. `balance` compares the donors of the shuffled and matched arms with their readings, and `profile` counts the parameters and operations of the classifier and times its explanation maps. `uv run cxrgaze --help` lists every command.

## Tests

```sh
uv run pytest
```

The tests use small synthetic tables and images, not the datasets.

## Licence

cxrgaze is released under the MIT License. See [LICENSE](https://github.com/mahhie418/cxrgaze/blob/main/LICENSE).
