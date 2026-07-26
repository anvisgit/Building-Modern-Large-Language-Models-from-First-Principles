import torch

import _bootstrap  # noqa: F401
from model import GPT, GPTConfig


def main():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32, mlp_type="moe", n_expert=4))
    x = torch.randint(0, 64, (4, 16))
    y = torch.randint(0, 64, (4, 16))
    _, loss = model(x, y)
    loss.backward()
    print({"loss": loss.item(), "expert_counts": [c.tolist() for c in model.expert_counts()]})


if __name__ == "__main__":
    main()
