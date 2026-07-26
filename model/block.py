import torch.nn as nn

from .attention import CausalSelfAttention
from .mlp import build_mlp
from .norm import build_norm


class TransformerBlock(nn.Module):
    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float,
        norm_type: str = "layernorm",
        mlp_type: str = "gelu",
        pos_encoding: str = "learned",
        attention_impl: str = "naive",
        n_expert: int = 4,
    ):
        super().__init__()
        self.ln_1 = build_norm(norm_type, n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout, pos_encoding, attention_impl)
        self.ln_2 = build_norm(norm_type, n_embd)
        self.mlp = build_mlp(mlp_type, n_embd, dropout, n_expert=n_expert)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

    def forward_kv(self, x, past_k=None, past_v=None, start_pos: int = 0):
        attn_out, k, v = self.attn.forward_kv(self.ln_1(x), past_k, past_v, start_pos)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, k, v
