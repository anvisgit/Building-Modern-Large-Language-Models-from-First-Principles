import torch

import _bootstrap  # noqa: F401
from model.attention import apply_rope


def main():
    torch.manual_seed(0)
    q = torch.randn(1, 2, 8, 16)
    k = torch.randn(1, 2, 8, 16)
    q1, k1 = apply_rope(q, k, start_pos=0)
    q2, k2 = apply_rope(q, k, start_pos=5)
    dots1 = q1 @ k1.transpose(-2, -1)
    dots2 = q2 @ k2.transpose(-2, -1)
    error = (dots1 - dots2).abs().max().item()
    print({"max_dot_product_shift_error": error})


if __name__ == "__main__":
    main()
