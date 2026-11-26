"""Modular addition data: every pair (a, b) with label (a + b) mod p."""

import torch


def all_pairs(p: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokens [a, b, =] for all p*p pairs in row-major (a, b) order, and their labels."""
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    eq = torch.full_like(a, p)
    tokens = torch.stack([a, b, eq], dim=1)
    labels = (a + b) % p
    return tokens, labels


def split(p: int, frac_train: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Indices into all_pairs(p) for the train and test sets."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(p * p, generator=g)
    n_train = int(frac_train * p * p)
    return perm[:n_train], perm[n_train:]
