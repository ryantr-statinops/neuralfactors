"""Unit tests and gradcheck for DCN-v2 CrossNetwork layers."""

import pytest
import torch

from neuralfactor.models.dcn import CrossNetwork


@pytest.mark.quick
@pytest.mark.parametrize("cross_rank", [None, 2])
def test_cross_network_preserves_shape_and_passes_gradcheck(cross_rank):
    net = CrossNetwork(num_factors=4, num_layers=2, cross_rank=cross_rank).double()
    x = torch.randn(2, 5, 4, dtype=torch.float64, requires_grad=True)

    out = net(x)
    assert out.shape == (2, 5, 4)
    assert torch.autograd.gradcheck(net, (x,))
