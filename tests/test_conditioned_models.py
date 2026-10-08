import torch

from src.models import (
    ConditionedFNO2D,
    IndependentReferenceModels,
    SharedTrunkReferenceHeads,
)


def _inputs():
    return torch.randn(4, 2, 8, 8), torch.tensor([0, 1, 2, 1])


def test_conditioned_fno_shape_and_reference_embedding():
    x, reference = _inputs()
    model = ConditionedFNO2D(2, 1, 3, width=8, modes1=3, modes2=3, depth=1, padding=1)
    output = model(x, reference)
    assert output.shape == (4, 1, 8, 8)
    assert model.shared_parameter_names()


def test_shared_trunk_heads_shape():
    x, reference = _inputs()
    model = SharedTrunkReferenceHeads(
        2, 1, 3, width=8, modes1=3, modes2=3, depth=1, padding=1
    )
    assert model(x, reference).shape == (4, 1, 8, 8)


def test_independent_models_have_no_shared_parameter_block():
    x, reference = _inputs()
    model = IndependentReferenceModels(
        2, 1, 3, width=8, modes1=3, modes2=3, depth=1, padding=1
    )
    assert model(x, reference).shape == (4, 1, 8, 8)
    assert model.shared_parameter_names() == ()
