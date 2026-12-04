"""Flattened MLP and permutation-invariant Ego-Attention encoders."""
from __future__ import annotations

import math
import torch
from torch import nn


class MLPEncoder(nn.Module):
    def __init__(self, k: int = 8, hidden: int = 256, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(5 * k, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
            nn.ReLU(),
        )
        self.out_dim = out_dim

    def forward(self, obs: torch.Tensor, return_attention: bool = False):
        psi = self.net(obs)
        if return_attention:
            return psi, None
        return psi


class EgoAttentionEncoder(nn.Module):
    """Ego query over all vehicle keys/values with presence padding masks.

    Two heads with 64 channels each give d_attn=128. Permuting rows 1..K-1
    leaves the pooled context unchanged; attention weights permute accordingly.
    """

    def __init__(self, k: int = 8, embed_dim: int = 48, heads: int = 2, head_dim: int = 64, out_dim: int = 256):
        super().__init__()
        self.k = int(k)
        self.heads = int(heads)
        self.head_dim = int(head_dim)
        self.attn_dim = self.heads * self.head_dim
        self.embed = nn.Sequential(
            nn.Linear(5, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
        )
        self.q_proj = nn.Linear(embed_dim, self.attn_dim)
        self.k_proj = nn.Linear(embed_dim, self.attn_dim)
        self.v_proj = nn.Linear(embed_dim, self.attn_dim)
        self.out = nn.Sequential(
            nn.Linear(embed_dim + self.attn_dim, out_dim),
            nn.ReLU(),
        )
        self.out_dim = out_dim

    def _shape(self, x: torch.Tensor, batch: int, length: int) -> torch.Tensor:
        return x.view(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, obs: torch.Tensor, return_attention: bool = False):
        batch, k, _ = obs.shape
        embedded = self.embed(obs)
        ego = embedded[:, :1, :]
        q = self._shape(self.q_proj(ego), batch, 1)
        keys = self._shape(self.k_proj(embedded), batch, k)
        values = self._shape(self.v_proj(embedded), batch, k)
        scores = torch.matmul(q, keys.transpose(-1, -2)) / math.sqrt(self.head_dim)
        padding = obs[:, :, 0] <= 0.5
        padding[:, 0] = False  # ego row always remains a valid key
        scores = scores.masked_fill(padding[:, None, None, :], -1e9)
        attention = torch.softmax(scores, dim=-1)
        valid = (~padding).to(attention.dtype)[:, None, None, :]
        attention = attention * valid
        attention = attention / (attention.sum(dim=-1, keepdim=True) + 1e-8)
        context = torch.matmul(attention, values).transpose(1, 2).reshape(batch, self.attn_dim)
        psi = self.out(torch.cat([embedded[:, 0, :], context], dim=-1))
        if return_attention:
            return psi, attention[:, :, 0, :]
        return psi


def build_encoder(name: str, k: int):
    if name == "mlp":
        return MLPEncoder(k=k)
    if name == "ego_attention":
        return EgoAttentionEncoder(k=k)
    raise ValueError(f"Unknown encoder: {name}")
