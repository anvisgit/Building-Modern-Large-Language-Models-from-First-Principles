import argparse
import time

import torch

import _bootstrap  # noqa: F401
from model import GPT, GPTConfig


def bench(model, context, new_tokens, cached):
    t0 = time.perf_counter()
    if cached:
        model.generate_cached(context.clone(), new_tokens)
    else:
        model.generate(context.clone(), new_tokens)
    if context.device.type == "cuda":
        torch.cuda.synchronize()
    return new_tokens / max(1e-9, time.perf_counter() - t0)


def main(args):
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    config = GPTConfig(args.vocab, args.block_size, args.n_layer, args.n_head, args.n_embd, dropout=0.0)
    model = GPT(config).to(device).eval()
    context = torch.randint(0, args.vocab, (1, args.prompt), device=device)
    print({"path": "naive", "tokens_per_sec": bench(model, context, args.new_tokens, False)})
    print({"path": "cached", "tokens_per_sec": bench(model, context, args.new_tokens, True)})


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=2)
    parser.add_argument("--n-head", type=int, default=2)
    parser.add_argument("--n-embd", type=int, default=64)
    parser.add_argument("--prompt", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
