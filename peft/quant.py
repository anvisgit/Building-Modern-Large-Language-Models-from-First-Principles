import torch


def quantize_int8(tensor: torch.Tensor):
    max_abs = tensor.abs().amax().clamp_min(1e-12)
    scale = max_abs / 127.0
    q = torch.round(tensor / scale).clamp(-127, 127).to(torch.int8)
    return q, scale


def dequantize_int8(q: torch.Tensor, scale: torch.Tensor):
    return q.float() * scale


NF4_CODEBOOK = torch.tensor(
    [-1.0, -0.696, -0.525, -0.394, -0.284, -0.184, -0.091, 0.0, 0.080, 0.161, 0.246, 0.338, 0.441, 0.563, 0.723, 1.0]
)


def quantize_nf4(tensor: torch.Tensor):
    codebook = NF4_CODEBOOK.to(tensor.device, tensor.dtype)
    scale = tensor.abs().amax().clamp_min(1e-12)
    normalized = (tensor / scale).clamp(-1, 1)
    distances = (normalized[..., None] - codebook).abs()
    codes = distances.argmin(dim=-1).to(torch.uint8)
    return codes, scale


def dequantize_nf4(codes: torch.Tensor, scale: torch.Tensor):
    codebook = NF4_CODEBOOK.to(scale.device)
    return codebook[codes.long()].to(scale.dtype) * scale


def quantized_size_bytes(tensor: torch.Tensor, kind: str):
    if kind == "fp32":
        return tensor.numel() * 4
    if kind == "int8":
        return tensor.numel() + 4
    if kind == "nf4":
        return (tensor.numel() + 1) // 2 + 4
    raise ValueError(kind)

