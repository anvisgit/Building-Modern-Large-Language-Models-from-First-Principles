import argparse
import csv
import time
from pathlib import Path

import torch

from model import GPT, GPTConfig
from train.data import TextDataset
from train.optimizer import ManualLossScaler, configure_adamw, configure_custom_adamw, cosine_lr


@torch.no_grad()
def estimate_loss(model, dataset, eval_iters, batch_size, block_size, device):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = dataset.get_batch(split, batch_size, block_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def train(args):
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    dataset = TextDataset(args.data)
    config = GPTConfig(
        vocab_size=dataset.tokenizer.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        pos_encoding=args.pos_encoding,
        norm_type=args.norm_type,
        mlp_type=args.mlp_type,
        attention_impl=args.attention_impl,
        n_expert=args.n_expert,
        moe_aux_weight=args.moe_aux_weight,
    )
    model = GPT(config).to(device)
    if args.optimizer == "custom_adamw":
        optimizer = configure_custom_adamw(model, args.lr, args.weight_decay)
    else:
        optimizer = configure_adamw(model, args.lr, args.weight_decay)
    scaler = ManualLossScaler(args.manual_amp, init_scale=args.loss_scale)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "phase1_baseline.csv"
    fieldnames = ["step", "train_loss", "val_loss", "lr", "ms_per_step"]
    if args.manual_amp:
        fieldnames += ["loss_scale", "found_inf"]
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

    t0 = time.perf_counter()
    for step in range(args.max_steps):
        lr = cosine_lr(step, args.lr, args.warmup_steps, args.max_steps, args.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = dataset.get_batch("train", args.batch_size, args.block_size, device)
        if args.manual_amp and device == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                _, loss = model(x, y)
        else:
            _, loss = model(x, y)
        if args.trigger_overflow and step == 0:
            loss = loss * float("inf")
        optimizer.zero_grad(set_to_none=True)
        scaler.scale_loss(loss).backward()
        found_inf = scaler.unscale_(model.parameters())
        if not found_inf:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
        scaler.update(found_inf)

        if step % args.eval_interval == 0 or step == args.max_steps - 1:
            now = time.perf_counter()
            losses = estimate_loss(model, dataset, args.eval_iters, args.batch_size, args.block_size, device)
            ms_per_step = 1000.0 * (now - t0) / max(1, args.eval_interval)
            t0 = time.perf_counter()
            row = {
                "step": step,
                "train_loss": losses["train"],
                "val_loss": losses["val"],
                "lr": lr,
                "ms_per_step": ms_per_step,
            }
            if args.manual_amp:
                row["loss_scale"] = scaler.scale
                row["found_inf"] = found_inf
            with log_path.open("a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writerow(row)
            print(row)

    ckpt = {
        "model": model.state_dict(),
        "config": config.__dict__,
        "stoi": dataset.tokenizer.stoi,
        "itos": dataset.tokenizer.itos,
    }
    torch.save(ckpt, out_dir / "phase1_baseline.pt")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="experiments/phase1")
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=6)
    parser.add_argument("--n-embd", type=int, default=384)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--pos-encoding", choices=["learned", "rope"], default="learned")
    parser.add_argument("--norm-type", choices=["layernorm", "rmsnorm"], default="layernorm")
    parser.add_argument("--mlp-type", choices=["gelu", "swiglu", "moe"], default="gelu")
    parser.add_argument("--attention-impl", choices=["naive", "tiled"], default="naive")
    parser.add_argument("--n-expert", type=int, default=4)
    parser.add_argument("--moe-aux-weight", type=float, default=0.01)
    parser.add_argument("--optimizer", choices=["torch_adamw", "custom_adamw"], default="torch_adamw")
    parser.add_argument("--manual-amp", action="store_true")
    parser.add_argument("--loss-scale", type=float, default=2.0**12)
    parser.add_argument("--trigger-overflow", action="store_true")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
