from __future__ import annotations

import numpy as np
import torch

from src.evaluation.spectral import spectral_band_report
from src.training.losses import build_loss, spectral_weighted_mse


def test_spectral_loss_is_finite_and_accepts_reference_index():
    prediction = torch.randn(6, 4, 8, 8)
    target = torch.randn_like(prediction)
    loss = build_loss(
        "spectral_weighted_mse",
        {"spectral_power": 2.0, "spectral_max_weight": 4.0},
    )(prediction, target, torch.zeros(6, dtype=torch.long))
    assert torch.isfinite(loss)


def test_spectral_report_detects_high_frequency_residual():
    target = np.zeros((2, 1, 8, 8), dtype=np.float64)
    checkerboard = np.indices((8, 8)).sum(axis=0) % 2
    prediction = np.broadcast_to(checkerboard, target.shape).copy()
    report = spectral_band_report(prediction, target, bins=4)
    assert report["high_frequency_residual_fraction"] > 0.3


def test_spectral_loss_matches_spatial_mse_for_uniform_frequency_weights():
    prediction = torch.randn(2, 1, 8, 8)
    target = torch.randn_like(prediction)
    spectral = spectral_weighted_mse(
        prediction,
        target,
        min_weight=1.0,
        max_weight=1.0,
        spectral_max_weight=1.0,
    )
    assert torch.allclose(
        spectral, torch.nn.functional.mse_loss(prediction, target), atol=1e-5
    )
