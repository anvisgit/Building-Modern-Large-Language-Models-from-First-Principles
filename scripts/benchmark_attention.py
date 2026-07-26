import argparse
import time

import torch

import _bootstrap  # noqa: F401
from model.attention import tiled_causal_attention


def peak_memory(device):
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 1024**2
    return 0.0


def run(args):
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    q = torch.randn(args.batch, args.heads, args.seq, args.dim, device=device)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    mask = torch.tril(torch.ones(args.seq, args.seq, device=device, dtype=torch.bool))

    def naive():
        scores = (q @ k.transpose(-2, -1)) / (args.dim**0.5)
        probs = torch.softmax(scores.masked_fill(~mask, -float("inf")), dim=-1)
        return probs @ v

    rows = []
    for name, fn in [("naive", naive), ("tiled", lambda: tiled_causal_attention(q, k, v, args.tile))]:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        out = fn()
        if device == "cuda":
            torch.cuda.synchronize()
        rows.append({"impl": name, "ms": 1000 * (time.perf_counter() - t0), "peak_mb": peak_memory(device), "checksum": out.sum().item()})
    for row in rows:
        print(row)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", type=int, default=256)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--tile", type=int, default=64)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
