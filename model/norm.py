import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root-mean-square normalization from Zhang & Sennrich."""

    def __init__(self, n_embd: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_embd))
        self.eps = eps

    def forward(self, x):
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return self.weight * x * rms


class LayerNorm(nn.Module):
    def __init__(self, n_embd: int):
        super().__init__()
        self.norm = nn.LayerNorm(n_embd)

    def forward(self, x):
        return self.norm(x)


def build_norm(norm_type: str, n_embd: int):
    if norm_type == "layernorm":
        return LayerNorm(n_embd)
    if norm_type == "rmsnorm":
        return RMSNorm(n_embd)
    raise ValueError(f"unknown norm_type: {norm_type}")
