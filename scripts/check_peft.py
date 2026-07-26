import torch
import torch.nn as nn

import _bootstrap  # noqa: F401
from peft.lora import LoRALinear
from peft.quant import dequantize_int8, dequantize_nf4, quantize_int8, quantize_nf4, quantized_size_bytes


def main():
    torch.manual_seed(0)
    base = nn.Linear(8, 4, bias=False)
    lora = LoRALinear(base, rank=2, alpha=4)
    x = torch.randn(3, 8)
    merged = torch.nn.functional.linear(x, lora.merged_weight())
    err = (lora(x) - merged).abs().max().item()
    w = torch.randn(128, 128)
    q8, s8 = quantize_int8(w)
    q4, s4 = quantize_nf4(w)
    print(
        {
            "lora_merge_error": err,
            "int8_mae": (w - dequantize_int8(q8, s8)).abs().mean().item(),
            "nf4_mae": (w - dequantize_nf4(q4, s4)).abs().mean().item(),
            "fp32_bytes": quantized_size_bytes(w, "fp32"),
            "int8_bytes": quantized_size_bytes(w, "int8"),
            "nf4_bytes": quantized_size_bytes(w, "nf4"),
        }
    )


if __name__ == "__main__":
    main()
