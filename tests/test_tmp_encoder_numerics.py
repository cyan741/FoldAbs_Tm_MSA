import pytest
import torch
import math
from foldabs_repro.tmp_prediction.encoder_numerics import deterministic_atom_mean

@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_segment_mean_preserves_mapping_and_dtype(dtype):
    x=torch.tensor([[1,3],[3,5],[7,9],[2,4],[4,6],[6,8]],dtype=dtype)
    idx=torch.tensor([0,0,1,2,2,2])
    expected=torch.tensor([[2,4],[7,9],[4,6]],dtype=dtype)
    actual=deterministic_atom_mean(x,idx,3)
    assert actual.dtype==dtype
    assert torch.equal(actual,expected)

@pytest.mark.parametrize('idx',[[0,1,0],[0,2,2],[1,1,2]])
def test_rejects_unsupported_mapping(idx):
    with pytest.raises(ValueError):
        deterministic_atom_mean(torch.ones(3,2),torch.tensor(idx))


@pytest.mark.parametrize('batch_shape', [(1,), (4,), (32,), (2, 4)])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_diffusion_batch_matches_independent_segment_means(batch_shape, dtype):
    features = torch.arange(math.prod(batch_shape) * 6 * 3, dtype=torch.float32).reshape(*batch_shape, 6, 3).to(dtype)
    mapping = torch.tensor([0, 0, 1, 2, 2, 2])
    actual = deterministic_atom_mean(features, mapping, 3)
    expected = torch.stack([deterministic_atom_mean(sample, mapping, 3)
                            for sample in features.reshape(-1, 6, 3)]).reshape(*batch_shape, 3, 3)
    assert actual.shape == (*batch_shape, 3, 3)
    assert actual.dtype == dtype
    assert torch.equal(actual, expected)


def test_diffusion_segment_mean_preserves_gradients():
    features = torch.randn(4, 6, 3, requires_grad=True)
    mapping = torch.tensor([0, 0, 1, 2, 2, 2])
    result = deterministic_atom_mean(features, mapping)
    result.sum().backward()
    expected = torch.tensor([.5, .5, 1., 1 / 3, 1 / 3, 1 / 3]).reshape(1, 6, 1)
    assert torch.allclose(features.grad, expected.expand_as(features))
