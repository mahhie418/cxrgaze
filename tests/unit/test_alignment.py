# SPDX-FileCopyrightText: 2026 Mahiro Sakaue
# SPDX-License-Identifier: MIT

import math

import torch

import cxrgaze.alignment

def test_alignment_heatmap_pooling() -> None:

    maps = torch.zeros(1, 6, 7, 7)
    heatmaps = torch.zeros(1, 14, 14)
    heatmaps[0, 0, 1] = 0.1
    heatmaps[0, 13, 12] = 0.3

    assert torch.isclose(cxrgaze.alignment.loss(maps, heatmaps), torch.tensor(math.log(0.25 * 49) * 0.25 + math.log(0.75 * 49) * 0.75))

def test_alignment_divergence_value() -> None:

    maps = torch.zeros(2, 6, 7, 7)
    heatmaps = torch.zeros(2, 14, 14)
    heatmaps[0, 6:8, 6:8] = 0.25
    heatmaps[1] = 1 / 196

    assert torch.isclose(cxrgaze.alignment.loss(maps, heatmaps), torch.tensor(math.log(49) / 2))

def test_alignment_disease_mean() -> None:

    maps = torch.zeros(1, 6, 7, 7)
    maps[0, 0, 3, 3] = 5.
    maps[0, 1, 3, 3] = -5.
    heatmaps = torch.full((1, 14, 14), 1 / 196)

    assert torch.isclose(cxrgaze.alignment.loss(maps, heatmaps), torch.tensor(0.), atol = 1e-6)

def test_alignment_gaze_missing() -> None:

    maps = torch.zeros(2, 6, 7, 7)
    heatmaps = torch.zeros(2, 14, 14)

    assert cxrgaze.alignment.loss(maps, heatmaps).item() == 0.

    heatmaps[0, 6, 6] = 1.

    assert torch.isclose(cxrgaze.alignment.loss(maps, heatmaps), torch.tensor(math.log(49)))
