import _bootstrap  # noqa: F401
import torch

from model import GPT, GPTConfig
from peft import inject_lora, lora_trainable_ratio, mark_only_lora_trainable
from peft.quant import quantized_size_bytes


def main():
    model = GPT(GPTConfig(vocab_size=128, block_size=32, n_layer=2, n_head=2, n_embd=64))
    full_trainable = sum(p.numel() for p in model.parameters())
    inject_lora(model, rank=4, alpha=8)
    mark_only_lora_trainable(model)
    lora_trainable, total, ratio = lora_trainable_ratio(model)
    fp32_bytes = sum(quantized_size_bytes(p.detach(), "fp32") for p in model.parameters())
    int8_bytes = sum(quantized_size_bytes(p.detach(), "int8") for p in model.parameters())
    nf4_bytes = sum(quantized_size_bytes(p.detach(), "nf4") for p in model.parameters())
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    _, loss = model(x, y)
    loss.backward()
    print(
        {
            "full_finetune_trainable": full_trainable,
            "lora_trainable": lora_trainable,
            "total_params_with_lora": total,
            "lora_trainable_ratio": ratio,
            "fp32_bytes": fp32_bytes,
            "int8_bytes": int8_bytes,
            "nf4_bytes": nf4_bytes,
            "loss": loss.item(),
        }
    )


if __name__ == "__main__":
    main()

