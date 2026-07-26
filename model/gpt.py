from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import TransformerBlock
from .norm import build_norm


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    pos_encoding: str = "learned"
    norm_type: str = "layernorm"
    mlp_type: str = "gelu"
    attention_impl: str = "naive"
    n_expert: int = 4
    moe_aux_weight: float = 0.01


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd) if config.pos_encoding == "learned" else None
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    config.n_embd,
                    config.n_head,
                    config.block_size,
                    config.dropout,
                    config.norm_type,
                    config.mlp_type,
                    config.pos_encoding,
                    config.attention_impl,
                    config.n_expert,
                )
                for _ in range(config.n_layer)
            ]
        )
        self.ln_f = build_norm(config.norm_type, config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.token_emb.weight = self.lm_head.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        batch, seq_len = idx.shape
        if seq_len > self.config.block_size:
            raise ValueError(f"sequence length {seq_len} exceeds block_size {self.config.block_size}")

        x = self.token_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(0, seq_len, device=idx.device)
            x = x + self.pos_emb(pos)[None, :, :]
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            aux = self.moe_aux_loss()
            if aux is not None:
                loss = loss + self.config.moe_aux_weight * aux
        return logits, loss

    def moe_aux_loss(self):
        losses = [block.mlp.last_aux_loss for block in self.blocks if hasattr(block.mlp, "last_aux_loss")]
        losses = [loss for loss in losses if loss is not None]
        if not losses:
            return None
        return torch.stack(losses).mean()

    def expert_counts(self):
        return [block.mlp.last_counts for block in self.blocks if hasattr(block.mlp, "last_counts")]

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx

    @torch.no_grad()
    def generate_cached(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        past = [(None, None) for _ in self.blocks]
        for _ in range(max_new_tokens):
            idx_step = idx[:, -1:] if past[0][0] is not None else idx[:, -self.config.block_size :]
            start_pos = 0 if past[0][0] is None else past[0][0].size(-2)
            x = self.token_emb(idx_step)
            if self.pos_emb is not None:
                pos = torch.arange(start_pos, start_pos + idx_step.size(1), device=idx.device)
                x = x + self.pos_emb(pos)[None, :, :]
            x = self.drop(x)
            new_past = []
            for block, (pk, pv) in zip(self.blocks, past):
                x, k, v = block.forward_kv(x, pk, pv, start_pos)
                new_past.append((k[:, :, -self.config.block_size :, :], v[:, :, -self.config.block_size :, :]))
            past = new_past
            logits = self.lm_head(self.ln_f(x))[:, -1, :] / temperature
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, 1)), dim=1)
        return idx
