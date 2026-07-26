# nanoGPT-plus Project Report

## Executive Summary

`nanoGPT-plus` is an educational, end-to-end decoder-only transformer codebase that incrementally implements the core mechanisms behind modern GPT-style language models. The project is intentionally small enough to run smoke tests on CPU, while still exposing the real machinery: causal attention, RoPE, RMSNorm, SwiGLU, custom AdamW, manual loss scaling, KV caching, tiled attention, LoRA, quantization, and Switch-style MoE.

The goal is not to beat a production language model. The goal is to make each mechanism inspectable, swappable, benchmarkable, and experimentally verifiable.

## Repository Structure

```text
nanoGPT-plus/
  model/
    attention.py       # causal attention, RoPE, tiled attention, KV-cache path
    norm.py            # LayerNorm and RMSNorm
    mlp.py             # GELU MLP, SwiGLU, Switch-style MoE
    block.py           # transformer block wiring
    gpt.py             # GPT model and generation methods
  train/
    data.py            # simple char tokenizer and dataset batching
    optimizer.py       # AdamW setup, custom AdamW, manual loss scaler
    loop.py            # training loop, LR schedule, checkpoint/log writing
  inference/
    generate.py        # CLI text generation
    kv_cache.py        # small KV-cache helper
  peft/
    lora.py            # LoRA layers and injection helpers
    quant.py           # int8 and NF4-style quantization utilities
  scripts/
    run_smoke_suite.py
    run_phase2_ablation.py
    run_phase3_dynamics.py
    run_phase5_peft_demo.py
    benchmark_attention.py
    benchmark_generation.py
    check_rope.py
    check_peft.py
    check_moe.py
  experiments/         # generated CSV logs and checkpoints
  data/                # smoke corpus, replace with real corpus
  NOTES.md             # derivations and phase notes
  README.md            # usage guide
```

## Phase 1: Baseline Decoder-Only Transformer

Implemented a from-scratch GPT baseline with:

- Token embeddings and learned positional embeddings.
- Pre-norm decoder blocks.
- Multi-head causal self-attention implemented manually with matrix multiplications.
- Explicit lower-triangular causal mask.
- GELU feed-forward network.
- AdamW training, cosine learning-rate decay, warmup, gradient clipping.
- Checkpointing and CSV experiment logging.
- Autoregressive text generation.

The core attention code avoids `nn.MultiheadAttention`, so the Q/K/V projection, score computation, mask, softmax, and value aggregation are all visible.

## Phase 2: Modern Transformer Block

Added configurable block upgrades:

- `--pos-encoding rope`: rotary positional embeddings.
- `--norm-type rmsnorm`: RMSNorm.
- `--mlp-type swiglu`: SwiGLU feed-forward network.

The script `scripts/check_rope.py` verifies the relative-position property by applying a shared positional shift and checking that Q/K dot products remain nearly unchanged. The observed smoke-test error was approximately `1.31e-06`, which is consistent with floating-point noise.

The script `scripts/run_phase2_ablation.py` runs short ablations for:

- baseline
- RoPE only
- RMSNorm only
- SwiGLU only
- combined modern block

Each run writes logs under `experiments/phase2_*`.

## Phase 3: Training Dynamics

Added direct control over optimizer and precision behavior:

- `AdamWFromScratch` implements decoupled weight decay.
- `ManualLossScaler` implements manual scaling, unscaling, overflow detection, and scale backoff.
- `--optimizer custom_adamw` switches away from PyTorch's AdamW.
- `--manual-amp` enables the manual scaling path.
- `--trigger-overflow` deliberately injects an overflow for testing.
- `--warmup-steps 0` allows no-warmup instability experiments.

The report-worthy learning point: decoupled AdamW applies weight decay directly to parameters instead of passing the decay term through Adam's adaptive denominator.

## Phase 4: Inference Path

Added two inference-oriented mechanisms:

- KV-cached generation through `GPT.generate_cached`.
- FlashAttention-style tiled online-softmax attention in plain PyTorch.

The cache path appends new K/V tensors layer by layer and avoids recomputing previous tokens during generation. On the smoke benchmark, cached generation was faster than naive generation on the tiny CPU demo.

The tiled attention implementation is intentionally educational rather than production-fast. It maintains running row-wise max and denominator values for a stable online softmax.

## Phase 5: Efficient Adaptation

Added parameter-efficient fine-tuning utilities:

- LoRA linear wrapper.
- Recursive LoRA injection helper.
- Trainable parameter ratio calculator.
- int8 quantization demo.
- NF4-style quantization demo.

The PEFT smoke demo showed:

- Full fine-tune trainable parameters: `109824`
- LoRA trainable parameters: `3072`
- LoRA trainable ratio: about `2.7%`
- LoRA merge error: `0.0`

This verifies the key LoRA identity:

```text
W_merged = W + alpha/r * B A
```

## Phase 6: Scale Architecture With MoE

Added a Switch Transformer-style MoE feed-forward option:

- `--mlp-type moe`
- `--n-expert 4`
- top-1 routing
- auxiliary load-balancing loss
- expert utilization reporting

The smoke MoE check produced non-collapsed expert counts across layers, confirming that routing and accounting are working on a toy batch.

## Verification Performed

The following checks passed:

```powershell
python scripts\run_smoke_suite.py
python -m compileall model train inference peft scripts
python scripts\run_phase5_peft_demo.py
```

Smoke suite coverage:

- Phase 1 baseline training
- Phase 2 RoPE/RMSNorm/SwiGLU training
- Phase 3 custom AdamW training
- RoPE shift test
- naive vs tiled attention benchmark
- naive vs cached generation benchmark
- LoRA merge and quantization checks
- MoE expert utilization check

## Recommended Next Steps

1. Replace `data/smoke.txt` with a real corpus such as WikiText-103 or a Pile subset.
2. Run Phase 1 until loss and generations look sane.
3. Run Phase 2 ablations at matched model size.
4. Record loss, wall-clock, and memory tables in `experiments/`.
5. Try one deliberate instability at a time: no warmup, too large LR, too large loss scale.
6. For Phase 5, fine-tune a saved Phase 2 checkpoint with LoRA and compare against full fine-tuning.

## Medium Account Corpus Option

For a personal writing-style model, the cleanest dataset is the author's own Medium archive. The repo includes:

```powershell
python scripts\medium_to_corpus.py --username anviwadhwa7 --out data\corpus.txt
```

That uses Medium's public RSS feed when available. If RSS omits older or private posts, download the account export from Medium and run:

```powershell
python scripts\medium_to_corpus.py --export C:\path\to\medium-export.zip --out data\corpus.txt
```

This creates a plain UTF-8 `data/corpus.txt` suitable for the training loop.

## Limitations

This is an educational implementation. The tiled attention and quantization utilities are written for clarity, not production throughput. The tokenizer is character-level for simplicity; a production language model should use a subword tokenizer such as BPE or SentencePiece.
