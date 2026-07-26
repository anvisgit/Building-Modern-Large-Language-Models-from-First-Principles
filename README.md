# nanoGPT-plus

One incremental codebase for understanding decoder-only language models, modern block swaps, training dynamics, inference paths, efficient adaptation, and a small MoE extension.

See [REPORT.md](REPORT.md) for the full phase-by-phase project report and verification notes.

## Status

This repository implements all six requested phases as a compact research/learning lab. It is designed to run on a tiny smoke corpus for fast validation, then scale to a larger text corpus when you are ready to collect real ablation results.

## Quick Start

Put a UTF-8 text corpus at `data/corpus.txt`, then run:

```powershell
python -m train.loop --data data/corpus.txt --max-steps 2000
```

Generate from the checkpoint:

```powershell
python -m inference.generate --checkpoint experiments/phase1/phase1_baseline.pt --prompt "Once"
```

For fast smoke tests on CPU:

```powershell
python scripts\run_smoke_suite.py
```

That smoke suite verifies baseline training, modern block swaps, custom AdamW, RoPE behavior, tiled attention, KV-cached generation, LoRA/quantization utilities, and MoE routing.

## Phase Map

Phase 1 baseline:

- `model/attention.py`: hand-written multi-head causal self-attention, no `nn.MultiheadAttention`.
- `model/gpt.py`: decoder-only GPT with learned positional embeddings.
- `train/loop.py`: AdamW, cosine LR, warmup, grad clipping, CSV logs and checkpoints.
- `NOTES.md`: softmax cross-entropy and Q/K/V attention gradients.

Phase 2 modern block:

- `--pos-encoding rope`: rotary embeddings.
- `--norm-type rmsnorm`: RMSNorm.
- `--mlp-type swiglu`: SwiGLU FFN.
- `python scripts\check_rope.py`: empirical RoPE shift test.
- `python scripts\run_phase2_ablation.py`: short ablation runs written to `experiments/phase2_*`.

Phase 3 training dynamics:

- `train/optimizer.py`: `AdamWFromScratch` with decoupled weight decay.
- `--optimizer custom_adamw`: use the hand implementation.
- `--manual-amp --loss-scale ...`: manual loss scaling path, independent of `torch.cuda.amp`.
- `--trigger-overflow`: deliberately inject an overflow to validate scaler backoff.
- `python scripts\run_phase3_dynamics.py`: warmup and loss-scaling demos.

Phase 4 inference:

- `model.GPT.generate_cached`: KV-cached generation path.
- `model.attention.tiled_causal_attention`: FlashAttention-style tiled online-softmax attention in plain PyTorch.
- `python scripts\benchmark_generation.py`: naive vs cached tokens/sec.
- `python scripts\benchmark_attention.py`: naive vs tiled timing and CUDA peak memory when available.

Phase 5 efficient adaptation:

- `peft/lora.py`: LoRA linear wrapper, injection helper, trainable-parameter accounting.
- `peft/quant.py`: int8 and NF4-style quantize/dequantize utilities.
- `python scripts\check_peft.py`: LoRA merge equality and quantization error/size demo.
- `python scripts\run_phase5_peft_demo.py`: full fine-tune vs LoRA parameter/memory comparison.

Phase 6 architecture scale:

- `--mlp-type moe --n-expert 4`: Switch-style top-1 MoE FFN.
- `model.expert_counts()`: expert utilization for histograms.
- `python scripts\check_moe.py`: verifies load-balancing loss and non-collapsed routing on a toy batch.

## Experiment Discipline

All training scripts write CSVs and checkpoints under `experiments/`. Use the smoke corpus to verify mechanics, then replace `data/smoke.txt` with a larger corpus such as WikiText-103 or a Pile subset.

## Useful Commands

Build a corpus from your Medium account:

```powershell
python scripts\medium_to_corpus.py --username anviwadhwa7 --out data\corpus.txt
```

If Medium RSS does not include everything, use your Medium export zip or folder:

```powershell
python scripts\medium_to_corpus.py --export C:\path\to\medium-export.zip --out data\corpus.txt
```

Modern block:

```powershell
python -m train.loop --data data/corpus.txt --pos-encoding rope --norm-type rmsnorm --mlp-type swiglu
```

Custom AdamW with no warmup, for instability experiments:

```powershell
python -m train.loop --data data/corpus.txt --optimizer custom_adamw --warmup-steps 0
```

Cached generation:

```powershell
python -m inference.generate --checkpoint experiments/phase1/phase1_baseline.pt --prompt "Once" --cached
```

MoE:

```powershell
python -m train.loop --data data/corpus.txt --mlp-type moe --n-expert 4 --moe-aux-weight 0.01
```

## File Guide

- `model/attention.py`: RoPE, KV-cache path, tiled online softmax attention.
- `model/norm.py`: RMSNorm.
- `model/mlp.py`: SwiGLU and MoE.
- `train/optimizer.py`: hand-implemented AdamW and manual mixed precision.
- `inference/`: cached generation and benchmarks.
- `peft/`: LoRA and quantization.
- `experiments/`: phase-by-phase ablation CSVs and writeups.
