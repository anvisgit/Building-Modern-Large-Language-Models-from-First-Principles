import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class SwiGLU(nn.Module):
    """SwiGLU FFN, with hidden dim rounded down to keep parameters comparable."""

    def __init__(self, n_embd: int, dropout: float, hidden_mult: float = 8 / 3):
        super().__init__()
        hidden = int(hidden_mult * n_embd)
        hidden = max(1, 8 * (hidden // 8))
        self.w_gate = nn.Linear(n_embd, hidden, bias=False)
        self.w_up = nn.Linear(n_embd, hidden, bias=False)
        self.w_down = nn.Linear(hidden, n_embd, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class SwitchMoE(nn.Module):
    """Top-1 Switch Transformer-style MoE with auxiliary load-balancing loss."""

    def __init__(self, n_embd: int, dropout: float, n_expert: int = 4, capacity_factor: float = 1.25):
        super().__init__()
        self.n_expert = n_expert
        self.capacity_factor = capacity_factor
        self.router = nn.Linear(n_embd, n_expert, bias=False)
        self.experts = nn.ModuleList([MLP(n_embd, dropout) for _ in range(n_expert)])
        self.last_aux_loss = None
        self.last_counts = None

    def forward(self, x):
        batch, seq_len, width = x.shape
        flat = x.reshape(batch * seq_len, width)
        router_logits = self.router(flat)
        router_probs = F.softmax(router_logits, dim=-1)
        top_probs, top_idx = router_probs.max(dim=-1)
        out = torch.zeros_like(flat)

        counts = torch.bincount(top_idx, minlength=self.n_expert).float()
        capacity = max(1, int(self.capacity_factor * flat.size(0) / self.n_expert))
        for expert_id, expert in enumerate(self.experts):
            mask = top_idx == expert_id
            selected = mask.nonzero(as_tuple=False).flatten()
            if selected.numel() == 0:
                continue
            selected = selected[:capacity]
            out[selected] = expert(flat[selected]) * top_probs[selected, None]

        density = counts / max(1, flat.size(0))
        prob_density = router_probs.mean(dim=0)
        self.last_aux_loss = self.n_expert * torch.sum(density * prob_density)
        self.last_counts = counts.detach()
        return out.reshape(batch, seq_len, width)


def build_mlp(mlp_type: str, n_embd: int, dropout: float, n_expert: int = 4):
    if mlp_type == "gelu":
        return MLP(n_embd, dropout)
    if mlp_type == "swiglu":
        return SwiGLU(n_embd, dropout)
    if mlp_type == "moe":
        return SwitchMoE(n_embd, dropout, n_expert=n_expert)
    raise ValueError(f"unknown mlp_type: {mlp_type}")
