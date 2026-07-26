import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Frozen base linear layer plus trainable low-rank BA update."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.weight = nn.Parameter(base.weight.detach().clone(), requires_grad=False)
        self.bias = None
        if base.bias is not None:
            self.bias = nn.Parameter(base.bias.detach().clone(), requires_grad=False)
        self.lora_a = nn.Parameter(torch.empty(rank, self.in_features))
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, rank))
        self.dropout = nn.Dropout(dropout)
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        base = F.linear(x, self.weight, self.bias)
        update = F.linear(F.linear(self.dropout(x), self.lora_a), self.lora_b) * self.scaling
        return base + update

    def merged_weight(self):
        return self.weight + (self.lora_b @ self.lora_a) * self.scaling


def inject_lora(module: nn.Module, target_names=("qkv", "proj"), rank: int = 8, alpha: float = 16.0):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and any(target in name for target in target_names):
            setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha))
        else:
            inject_lora(child, target_names, rank, alpha)
    return module


def mark_only_lora_trainable(model: nn.Module):
    for name, param in model.named_parameters():
        param.requires_grad = "lora_" in name


def lora_trainable_ratio(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total, trainable / max(1, total)

