"""A one-layer, attention-plus-MLP transformer with no LayerNorm.

Written out with explicit weight matrices so the analysis code can read
every piece of the circuit directly (W_E, W_Q, W_K, W_V, W_O, W_in, W_out, W_U).
Setup follows Nanda et al. (2023), "Progress measures for grokking via
mechanistic interpretability".
"""

import math

import torch
import torch.nn as nn


class Transformer(nn.Module):
    def __init__(self, p: int = 113, d_model: int = 128, n_heads: int = 4, d_mlp: int = 512):
        super().__init__()
        assert d_model % n_heads == 0
        self.p = p
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_mlp = d_mlp
        d, h, e = d_model, n_heads, self.d_head

        # Vocabulary is 0..p-1 plus one "=" token (index p). Inputs are [a, b, =].
        self.W_E = nn.Parameter(torch.randn(p + 1, d) / math.sqrt(d))
        self.W_pos = nn.Parameter(torch.randn(3, d) / math.sqrt(d))
        self.W_Q = nn.Parameter(torch.randn(h, d, e) / math.sqrt(d))
        self.W_K = nn.Parameter(torch.randn(h, d, e) / math.sqrt(d))
        self.W_V = nn.Parameter(torch.randn(h, d, e) / math.sqrt(d))
        self.W_O = nn.Parameter(torch.randn(h, e, d) / math.sqrt(d))
        self.W_in = nn.Parameter(torch.randn(d, d_mlp) / math.sqrt(d))
        self.b_in = nn.Parameter(torch.zeros(d_mlp))
        self.W_out = nn.Parameter(torch.randn(d_mlp, d) / math.sqrt(d_mlp))
        self.b_out = nn.Parameter(torch.zeros(d))
        self.W_U = nn.Parameter(torch.randn(d, p) / math.sqrt(p))

    def config(self) -> dict:
        return dict(p=self.p, d_model=self.d_model, n_heads=self.n_heads, d_mlp=self.d_mlp)

    def forward(self, tokens: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
        """tokens: (batch, 3) long. Returns logits over 0..p-1 at the "=" position."""
        b = tokens.shape[0]
        h, e, d = self.n_heads, self.d_head, self.d_model
        x = self.W_E[tokens] + self.W_pos  # (b, 3, d)

        # With one layer, only the "=" position reaches the unembedding, so only its
        # query, its MLP and its residual stream are computed. The causal mask is a
        # no-op for the last position, which sees all three tokens. Mathematically the
        # same as the full-sequence forward pass, about 3x cheaper on a CPU.
        W_Q = self.W_Q.permute(1, 0, 2).reshape(d, h * e)
        W_K = self.W_K.permute(1, 0, 2).reshape(d, h * e)
        W_V = self.W_V.permute(1, 0, 2).reshape(d, h * e)
        q = (x[:, -1] @ W_Q).view(b, h, 1, e)
        k = (x @ W_K).view(b, 3, h, e).transpose(1, 2)  # (b, h, 3, e)
        v = (x @ W_V).view(b, 3, h, e).transpose(1, 2)
        pattern = (q @ k.transpose(-1, -2) / math.sqrt(e)).softmax(dim=-1)  # (b, h, 1, 3)
        z = (pattern @ v).reshape(b, h * e)
        resid = x[:, -1] + z @ self.W_O.reshape(h * e, d)

        act = torch.relu(resid @ self.W_in + self.b_in)  # (b, d_mlp)
        resid = resid + act @ self.W_out + self.b_out

        logits = resid @ self.W_U

        if cache is not None:
            cache["pattern"] = pattern[:, :, 0]  # (b, h, 3): "=" attending to a, b, =
            cache["mlp_act"] = act
            cache["resid_final"] = resid
        return logits
