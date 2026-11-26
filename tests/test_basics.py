import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grokking import fourier  # noqa: E402
from grokking.data import all_pairs, split  # noqa: E402
from grokking.model import Transformer  # noqa: E402


def test_basis_is_orthonormal():
    B = fourier.basis(13)
    assert torch.allclose(B @ B.T, torch.eye(13, dtype=torch.float64), atol=1e-10)


def test_data_and_split():
    tokens, labels = all_pairs(7)
    assert tokens.shape == (49, 3)
    assert labels[3 * 7 + 5].item() == (3 + 5) % 7
    tr, te = split(7, 0.3, seed=0)
    assert len(set(tr.tolist()) & set(te.tolist())) == 0
    assert len(tr) + len(te) == 49


def reference_forward(m: Transformer, tokens: torch.Tensor) -> torch.Tensor:
    """Plain full-sequence forward pass with a causal mask, to check the fast one."""
    x = m.W_E[tokens] + m.W_pos
    q = torch.einsum("bsd,hde->bhse", x, m.W_Q)
    k = torch.einsum("bsd,hde->bhse", x, m.W_K)
    v = torch.einsum("bsd,hde->bhse", x, m.W_V)
    s = q @ k.transpose(-1, -2) / math.sqrt(m.d_head)
    s = s.masked_fill(~torch.tril(torch.ones(3, 3, dtype=torch.bool)), float("-inf"))
    x = x + torch.einsum("bhse,hed->bsd", s.softmax(-1) @ v, m.W_O)
    x = x + torch.relu(x @ m.W_in + m.b_in) @ m.W_out + m.b_out
    return x[:, -1] @ m.W_U


def test_fast_forward_matches_reference():
    torch.manual_seed(0)
    m = Transformer(p=11, d_model=32, n_heads=4, d_mlp=64)
    tokens, _ = all_pairs(11)
    assert torch.allclose(m(tokens), reference_forward(m, tokens), atol=1e-5)


def test_fve_finds_a_planted_frequency():
    p, k = 17, 5
    a = torch.arange(p, dtype=torch.float64)
    w = 2 * math.pi * k / p
    act = torch.relu(torch.cos(w * a)[:, None] + torch.sin(w * a)[None, :]).reshape(-1, 1)
    fve = fourier.neuron_fve(act, p)
    assert fve[0].argmax().item() + 1 == k
    assert fve[0, k - 1].item() > 0.9
