import numpy as np
import torch

from scripts.run_phase_a import errors, gradient_stats


def test_physical_errors_use_inverse_scale_and_peak_frame():
    y = torch.zeros(1, 1, 12, 1, 2)
    y[0, 0, 0, 0, 0] = 4
    p = torch.zeros_like(y)
    p[0, 0, 3, 0, 1] = 2
    # The crest shifts by three frames and one cell, falling by one original unit.
    np.testing.assert_allclose(
        errors(p, y, 0.5, 3)[0, 0],
        [np.sqrt(20) / 4, 1, 3, 1.5, 1 / np.sqrt(20), 1, -1],
        rtol=1e-6,
    )
    assert not errors(y, y, 0.5, 3).any()


def test_equal_and_config_alignment_on_orthogonal_gradients():
    model = torch.nn.Linear(3, 1, bias=False)
    p = model(torch.eye(3)).reshape(1, 3, 1, 1, 1)
    y = p.detach() - torch.tensor([1.0, 2.0, 3.0]).reshape_as(p)
    values = gradient_stats(model, p, y)
    np.testing.assert_allclose(values[:3], 0, atol=1e-7)
    np.testing.assert_allclose(values[3:6], np.arange(1, 4) / np.sqrt(14), rtol=1e-6)
    np.testing.assert_allclose(values[6:], 1 / np.sqrt(3), rtol=1e-6)
    assert model.weight.grad is None
