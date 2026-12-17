import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baselines/rusentne"))

import frida_e9 as e9
from frida_e9_cache import relative_positions


def test_relative_positions():
    offsets = [(2 * i, 2 * i + 2) for i in range(80)]
    result = relative_positions(offsets, 80, 84)
    assert isinstance(result, np.ndarray)
    assert result.shape == (80,)
    assert np.issubdtype(result.dtype, np.signedinteger)
    np.testing.assert_array_equal(result, np.clip(np.where(np.arange(80) < 40,
        np.arange(80) - 40, np.maximum(np.arange(80) - 41, 0)), -32, 32))
    np.testing.assert_array_equal(relative_positions([(0, 3), (3, 6), (6, 9)], 2, 7), [0, 0, 0])
    with pytest.raises(ValueError):
        relative_positions([(0, 2), (4, 6)], 2, 4)


@pytest.mark.parametrize("variant", ["e9d", "e9e"])
def test_hybrid_padding_and_gradients(variant):
    torch.manual_seed(7)
    model = e9.Hybrid(variant).eval()
    joint = torch.randn(2, 10240, requires_grad=True)
    tokens = torch.randn(2, 8, 1024, requires_grad=True)
    lengths = torch.tensor([5, 8])
    distances = torch.randint(-32, 33, (2, 8))
    output = model(joint, tokens, lengths, distances)
    assert output.shape == (2, 3)
    altered_tokens = tokens.detach().clone()
    altered_distances = distances.clone()
    altered_tokens[0, 5:] = torch.randn_like(altered_tokens[0, 5:]) * 100
    altered_distances[0, 5:] = -altered_distances[0, 5:]
    torch.testing.assert_close(output, model(joint, altered_tokens, lengths, altered_distances))
    output.square().sum().backward()
    assert torch.isfinite(joint.grad).all()
    assert torch.isfinite(tokens.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_distance_usage():
    torch.manual_seed(13)
    joint = torch.randn(2, 10240)
    tokens = torch.randn(2, 8, 1024)
    lengths = torch.tensor([8, 8])
    near = torch.zeros(2, 8, dtype=torch.long)
    far = torch.full((2, 8), 32, dtype=torch.long)
    for variant in ("e9d", "e9e"):
        model = e9.Hybrid(variant).eval()
        with torch.no_grad():
            a = model(joint, tokens, lengths, near)
            b = model(joint, tokens, lengths, far)
        if variant == "e9d":
            torch.testing.assert_close(a, b)
        else:
            assert not torch.allclose(a, b)
