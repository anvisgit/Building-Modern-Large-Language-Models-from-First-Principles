import argparse

import torch

from model import GPT, GPTConfig


def main(args):
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    stoi = ckpt["stoi"]
    itos = {int(k): v for k, v in ckpt["itos"].items()}
    context = torch.tensor([[stoi[ch] for ch in args.prompt]], dtype=torch.long, device=device)
    if args.cached:
        out = model.generate_cached(context, args.max_new_tokens, args.temperature, args.top_k)[0].tolist()
    else:
        out = model.generate(context, args.max_new_tokens, args.temperature, args.top_k)[0].tolist()
    print("".join(itos[i] for i in out))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
