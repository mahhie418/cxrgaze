# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

"""Aggregates that may leave the server: the files of every evaluation and analysis without their per-image rows, with a description of their columns."""

import os
import pathlib
import shutil

# Folder of the export under the output directory, and the folders under the output directory
# whose aggregates it gathers.
FOLDER = 'export'
SOURCES = ('evaluation', 'analysis', 'diagnosis')

# Description of the exported files, written next to them.
README = """# cxrgaze aggregates

Aggregates of the evaluations (`evaluation/<set>/`), analyses (`analysis/<set>/`) and diagnostics (`diagnosis/<set>/` and `diagnosis/train/`) of the main runs. No file holds a row per image: those stay in the `rows` folders on the server. The sets are `validation` (REFLACX validation), `test` (the REFLACX test), `external` (the VinDr-CXR test) and `readers` (the REFLACX phases that every radiologist read).

Map sources are the arms (`paired`, `shuffled`, `matched`, `averaged` and `free`, each with ten seeds and the checkpoints `model`, the best validation epoch, and `last`) and the static maps (`lesion prior`, `gaze prior`, `global gaze prior`, `centre`, `uniform`, the 7 by 7 `ceiling` and, on `readers`, the other readers' gaze as `human` and `human ceiling`). Localisation metrics:

- `auc`: lesion-prior-weighted AUC., the primary metric;
- `pa`: the same with the lesion prior of the training readings of posteroanterior images;
- `box`: the same with the prior of the VinDr-CXR training boxes (`external` only);
- `outside`: the earlier definition, with negatives outside the mask weighted by the pixel frequency;
- `plain`: the pixel AUC. over the image region;
- `iou`: the IoU. at the threshold chosen on validation;
- `hit`: whether the maximum of the map lies in the mask.

## evaluation/<set>/

- `localisation.csv`: source, seed, checkpoint, certainty (REFLACX, 3 or 4), disease, pairs, and the mean of each localisation metric over the pairs.
- `classification.csv`: arm, seed, checkpoint, disease, samples, positives, auroc, brier, and the threshold, sensitivity and specificity at the operating point chosen on validation.
- `calibration.csv`: arm, seed, checkpoint, disease, bin (deciles of the predicted risk), predicted and observed.
- `thresholds.json` (`validation` only): the IoU. threshold of each disease and the operating point of each arm, seed and checkpoint.

## analysis/<set>/

Means and contrasts with a two-way bootstrap over patients and seeds (10,000 replicates, percentile intervals at 95 %).

- `estimates.csv`: estimand (a source, or a contrast such as `paired - matched`), metric (the localisation metrics, or `auroc`), checkpoint, certainty, disease (empty for the mean over diseases), excluded (the disease left out of that mean, if any), estimate, lower, upper, error (standard error), patients (standard error with only patients drawn) and seeds (with only seeds drawn).
- `hypotheses.csv` (`test` and `external`): hypothesis (H1 to H3, then the secondary one), contrast, metric, disease, estimate, lower, upper, effect (the minimum detectable effect), status (confirmatory, exploratory or secondary), success (lower limit above 0) and verdict.
- `subgroups.csv` (`test` and `external`): estimand, subgroup (size, typicality, view, sex or age), level, pairs, patients, estimate, lower, upper and error.
- `failures.csv` (`test` and `external`): selection (`all`, every pair, at certainty 3 on REFLACX; `lowest`, the 100 with the lowest primary score of the paired arm; `gain` and `loss`, the 20 with the largest paired - matched difference either way; each by the mean over seeds at the model checkpoint), subgroup (empty, disease, size or typicality), level, arm (paired, matched or free), pairs, and the shares of the pairs and seeds whose map is `correct` (its maximum in the mask, lesion-prior AUC. above 0.5), `typical` (its maximum in the mask, lesion-prior AUC. at most 0.5), `covered` (its maximum outside the mask, plain AUC. above 0.5) or `missed` (its maximum outside the mask, plain AUC. at most 0.5), with tied maxima counted by their share in the mask.
- `mde.json` (`validation` only): the minimum detectable effect of each test set with its inputs and the time it was computed.

## diagnosis/validation/

Whether the gaze, which the alignment loss compares with one attention map per image, reaches the maps of each disease that the evaluation scores.

The arms include the positive control `ellipse`, trained with the union of each reading's own ellipses in place of its gaze, and `positive paired` and `positive matched`, trained with the gaze target only on the readings that have such ellipses.

- `maps.csv`: arm, seed, checkpoint, map (`disease`, each disease's own rectified class activation map; `mean`, their mean over the diseases; or `attention`, the softmax over the feature grid of the signed mean map that the loss compares with the gaze), disease, pairs, and the means of auc, plain, iou and hit over the pairs at certainty 3.
- `reach.csv`: arm, seed, checkpoint, map (`attention` over the images with gaze, or `disease`, each disease's rectified map over its pairs at certainty 3), disease, pairs, and correlation (the mean Pearson correlation with the reading's own gaze on the 7 by 7 grid).
- `control.csv`: contrast (`ellipse - free`, `ellipse - paired`, `ellipse - positive paired`, `positive paired - free`, `positive paired - positive matched` or `positive paired - paired`, on the disease maps), metric (auc or plain), checkpoint, disease (empty for the mean over diseases), and the estimate, lower, upper, error, patients and seeds of the two-way bootstrap, as in estimates.csv.

## diagnosis/<set>/ from the probe command

The probe command scores the arms, the control arms of `diagnosis/validation/` and the static maps on a set again, beside its evaluation, which it leaves as it is, and bootstraps the scores as the analysis does.

- `estimates.csv`: as `analysis/<set>/estimates.csv`, for every map source and for the contrasts of the analysis and of `control.csv`, with the metrics auc, plain, iou and hit and two more forms of the primary metric:
  - `smoothed`: with the training lesion prior blurred with a Gaussian and mixed with a uniform share, both chosen by the likelihood of each training patient's masks under the other patients' prior (certainty 3 on REFLACX);
  - `cross-fitted`: with the mean of the set's own masks from the other patients in place of the training prior, as the shuffled AUC. takes its negatives from the other images of the set;

  and two shares of each map outside the support of the training lesion prior, where no training mask fell and the primary metric draws no negatives, over the whole grid with the padding: `mass`, of the map's sum, and `peak`, of its maxima.

## diagnosis/train/

How the donors of the shuffled and matched arms, drawn again with each training seed, compare with the training readings that take their gaze.

- `donors.csv`: arm, seed, readings (training readings with gaze), fallbacks (readings that the matched arm gives a donor by the nearest pattern of diseases instead of within their own pattern), exact (share of the readings whose donor has the same primary diseases), distance (mean Hamming distance between the two patterns), and view, sex and age (shares of the readings whose donor has the same view position, sex or age band, among those where both are known).
"""

def collect(
    output: pathlib.Path
) -> list[pathlib.Path]:

    """Copies the aggregates of every evaluation and analysis into the export folder.

    Only the files directly in a set's folder are copied, so the per-image
    rows in its rows folder are not. The folder gets README as README.md.

    Args:
        output: Output directory (CXRGAZE_OUTPUT_DIRECTORY).

    Returns:
        The copies, in the export folder.
    """

    folder = pathlib.Path(os.path.join(output, FOLDER))

    copies = []

    for source in sorted(path for name in SOURCES for path in pathlib.Path(os.path.join(output, name)).glob('*/*') if path.is_file()):

        copy = pathlib.Path(os.path.join(folder, source.parent.parent.name, source.parent.name, source.name))
        copy.parent.mkdir(parents = True, exist_ok = True)
        shutil.copy2(source, copy)
        copies.append(copy)

    folder.mkdir(parents = True, exist_ok = True)

    pathlib.Path(os.path.join(folder, 'README.md')).write_text(README, encoding = 'utf-8')

    return copies
