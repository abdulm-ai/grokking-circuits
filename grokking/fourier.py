"""Fourier tools for functions on Z_p and Z_p x Z_p."""

import math

import torch


def basis(p: int) -> torch.Tensor:
    """Orthonormal Fourier basis of R^p, one function per row.

    Row 0 is the constant; rows 2k-1 and 2k are cos and sin of frequency k,
    for k = 1 .. (p-1)/2. p is assumed odd, so the basis is square.
    """
    assert p % 2 == 1, "use an odd modulus"
    x = torch.arange(p, dtype=torch.float64)
    rows = [torch.ones(p, dtype=torch.float64)]
    for k in range(1, p // 2 + 1):
        rows.append(torch.cos(2 * math.pi * k * x / p))
        rows.append(torch.sin(2 * math.pi * k * x / p))
    B = torch.stack(rows)
    return B / B.norm(dim=1, keepdim=True)


def n_freqs(p: int) -> int:
    return p // 2


def freq_norms(v_hat: torch.Tensor) -> torch.Tensor:
    """Given coefficients in `basis` order along dim 0, return the norm of each
    frequency k = 1 .. (p-1)/2 (cos and sin together). Shape (n_freqs,)."""
    sq = v_hat.pow(2).reshape(v_hat.shape[0], -1).sum(1)
    return (sq[1::2] + sq[2::2]).sqrt()


def neuron_fve(acts: torch.Tensor, p: int) -> torch.Tensor:
    """Fraction of each neuron's variance over the (a, b) grid explained by each frequency.

    acts: (p*p, n_neurons) in row-major (a, b) order.
    Returns (n_neurons, n_freqs). For frequency k this counts every 2D Fourier term
    built only from {1, cos k, sin k} on each axis (except the constant-constant term),
    which is the space a neuron of the form ReLU(f(a) + g(b)) at one frequency lives in.
    """
    B = basis(p)
    A = acts.double().T.reshape(-1, p, p)  # (n, a, b)
    A_hat = torch.einsum("ia,jb,nab->nij", B, B, A)
    sq = A_hat.pow(2)
    total = sq.sum((1, 2)) - sq[:, 0, 0]
    out = []
    for k in range(1, n_freqs(p) + 1):
        idx = torch.tensor([0, 2 * k - 1, 2 * k])
        part = sq[:, idx][:, :, idx].sum((1, 2)) - sq[:, 0, 0]
        out.append(part)
    fve = torch.stack(out, dim=1) / total.clamp_min(1e-12)[:, None]
    fve[total < 1e-9] = 0.0  # dead neurons explain nothing
    return fve


def sum_directions(p: int, freqs: list[int]) -> torch.Tensor:
    """Unit-norm functions cos(w(a+b)) and sin(w(a+b)) over the (a, b) grid, for each
    key frequency. Shape (2 * len(freqs), p, p). These are the directions the
    "excluded" and "restricted" losses of Nanda et al. remove or keep."""
    a = torch.arange(p, dtype=torch.float64)
    s = a[:, None] + a[None, :]
    dirs = []
    for k in freqs:
        w = 2 * math.pi * k / p
        for f in (torch.cos(w * s), torch.sin(w * s)):
            dirs.append(f / f.norm())
    return torch.stack(dirs)
