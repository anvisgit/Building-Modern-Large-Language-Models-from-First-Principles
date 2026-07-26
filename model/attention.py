<<<<<<< HEAD
<<<<<<< HEAD
import math

=======
import  math
>>>>>>> f0cc4b9ac7e5d6cf5aad0a28b4e6b6e95a67ecd6
=======
import  math
>>>>>>> f0cc4b9ac7e5d6cf5aad0a28b4e6b6e95a67ecd6
import torch
import torch.nn as nn
import torch.nn.functional as F

<<<<<<< HEAD
<<<<<<< HEAD

def _rotate_half(x):
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rope(q, k, start_pos: int = 0):
    """Apply rotary embeddings to q/k tensors shaped [B, H, T, D]."""

    head_dim = q.size(-1)
    if head_dim % 2 != 0:
        raise ValueError("RoPE requires an even attention head dimension")
    pos = torch.arange(start_pos, start_pos + q.size(-2), device=q.device, dtype=q.dtype)
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device=q.device, dtype=q.dtype) / head_dim))
    freqs = torch.outer(pos, inv_freq)
    emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)[None, None, :, :]
    cos = emb.cos()
    sin = emb.sin()
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def tiled_causal_attention(q, k, v, tile_size: int = 64):
    """FlashAttention-style online softmax in plain PyTorch, for study/profiling."""
=======
=======
>>>>>>> f0cc4b9ac7e5d6cf5aad0a28b4e6b6e95a67ecd6
def _rotate_half(x):
    x1=x[...,::2]
    x2=x[...,1::2]
    return torch.stack((-x2,x1), dim=-1).flatten(-2)
def apply_rope(q,k,start,int=0):
    #tensors shaped q= [b,h,t,d]=> apply rotatory embeddings 
    #RoPE
    head_dim=q.size(-1)
    if head_dim%2!=0:
        raise ValueError("RoPE requires even attention head dimension")
    pos=torch.arange(start,start+q.size(-2), device=q.device, dtype=q.dtype)
    ifreq=1.0 / (10000 ** (torch.arange(0, head_dim, 2, device=q.device, dtype=q.dtype) / head_dim))
    freq=torch.outer(pos, ifreq)
    emb=torch.repeat_interleave(freq, repeats=2, dim=-1)[None, None, :, :]
    return (q * emb.cos) + (_rotate_half(q) * emb.sin), (k * emb.cos) + (_rotate_half(k) * emb.sin)

def tiled_causal_attention(q, k, v, tile_size: int = 64):
<<<<<<< HEAD
>>>>>>> f0cc4b9ac7e5d6cf5aad0a28b4e6b6e95a67ecd6
=======
>>>>>>> f0cc4b9ac7e5d6cf5aad0a28b4e6b6e95a67ecd6

    batch, heads, seq_len, head_dim = q.shape
    scale = 1.0 / math.sqrt(head_dim)
    out = torch.zeros_like(q)
    row_m = torch.full((batch, heads, seq_len, 1), -float("inf"), device=q.device, dtype=q.dtype)
    row_l = torch.zeros((batch, heads, seq_len, 1), device=q.device, dtype=q.dtype)

    for start in range(0, seq_len, tile_size):
        end = min(start + tile_size, seq_len)
        scores = (q @ k[:, :, start:end, :].transpose(-2, -1)) * scale
        key_pos = torch.arange(start, end, device=q.device)
        query_pos = torch.arange(seq_len, device=q.device)[:, None]
        scores = scores.masked_fill(key_pos[None, :] > query_pos, -float("inf"))
        tile_m = scores.max(dim=-1, keepdim=True).values
        new_m = torch.maximum(row_m, tile_m)
        exp_old = torch.exp(row_m - new_m)
        exp_tile = torch.exp(scores - new_m)
        exp_tile = torch.nan_to_num(exp_tile, nan=0.0)
        new_l = row_l * exp_old + exp_tile.sum(dim=-1, keepdim=True)
        out = out * (row_l * exp_old / new_l).nan_to_num(0.0)
        out = out + (exp_tile @ v[:, :, start:end, :]) / new_l.clamp_min(1e-12)
        row_m = new_m
        row_l = new_l
    return out

<<<<<<< HEAD
<<<<<<< HEAD

class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention written from matrix ops."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float,
        pos_encoding: str = "learned",
        attention_impl: str = "naive",
    ):
=======
class CausalSelfAttention(nn.Module):
    def __init__(self,n_embd: int,n_head: int,block_size: int,dropout: float,pos_encoding: str = "learned",attention_impl: str = "naive",):
>>>>>>> f0cc4b9ac7e5d6cf5aad0a28b4e6b6e95a67ecd6
=======
class CausalSelfAttention(nn.Module):
    def __init__(self,n_embd: int,n_head: int,block_size: int,dropout: float,pos_encoding: str = "learned",attention_impl: str = "naive",):
>>>>>>> f0cc4b9ac7e5d6cf5aad0a28b4e6b6e95a67ecd6
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.pos_encoding = pos_encoding
        self.attention_impl = attention_impl
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, block_size, block_size), persistent=False)

    def _split_qkv(self, x: torch.Tensor, start_pos: int = 0):
        batch, seq_len, n_embd = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(n_embd, dim=-1)
        q = q.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        if self.pos_encoding == "rope":
            q, k = apply_rope(q, k, start_pos=start_pos)
        return q, k, v

    def forward(self, x: torch.Tensor, need_weights: bool = False):
        batch, seq_len, n_embd = x.shape
        q, k, v = self._split_qkv(x)

        if self.attention_impl == "tiled":
            y = tiled_causal_attention(q, k, v)
            attn = None
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~self.causal_mask[:, :, :seq_len, :seq_len], float("-inf"))
            attn = F.softmax(scores, dim=-1)
            attn = self.attn_drop(attn)
            y = attn @ v

        y = y.transpose(1, 2).contiguous().view(batch, seq_len, n_embd)
        y = self.resid_drop(self.proj(y))
        if need_weights:
            return y, attn
        return y
<<<<<<< HEAD
<<<<<<< HEAD

=======
>>>>>>> f0cc4b9ac7e5d6cf5aad0a28b4e6b6e95a67ecd6
=======
>>>>>>> f0cc4b9ac7e5d6cf5aad0a28b4e6b6e95a67ecd6
    def forward_kv(self, x: torch.Tensor, past_k=None, past_v=None, start_pos: int = 0):
        batch, seq_len, n_embd = x.shape
        q, k, v = self._split_qkv(x, start_pos=start_pos)
        if past_k is not None:
            k_all = torch.cat([past_k, k], dim=-2)
            v_all = torch.cat([past_v, v], dim=-2)
        else:
            k_all = k
            v_all = v

        scores = (q @ k_all.transpose(-2, -1)) / math.sqrt(self.head_dim)
        total_len = k_all.size(-2)
        q_pos = torch.arange(start_pos, start_pos + seq_len, device=x.device)[:, None]
        k_pos = torch.arange(total_len, device=x.device)[None, :]
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        y = attn @ v_all
        y = y.transpose(1, 2).contiguous().view(batch, seq_len, n_embd)
        y = self.resid_drop(self.proj(y))
        return y, k_all, v_all
<<<<<<< HEAD
<<<<<<< HEAD
=======
=======
>>>>>>> f0cc4b9ac7e5d6cf5aad0a28b4e6b6e95a67ecd6




<<<<<<< HEAD
>>>>>>> f0cc4b9ac7e5d6cf5aad0a28b4e6b6e95a67ecd6
=======
>>>>>>> f0cc4b9ac7e5d6cf5aad0a28b4e6b6e95a67ecd6
