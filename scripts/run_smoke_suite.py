import subprocess
import sys


COMMANDS = [
    [sys.executable, "-m", "train.loop", "--data", "data/smoke.txt", "--cpu", "--max-steps", "2", "--eval-interval", "1", "--eval-iters", "1", "--batch-size", "2", "--block-size", "16", "--n-layer", "2", "--n-head", "2", "--n-embd", "32", "--out-dir", "experiments/smoke_phase1"],
    [sys.executable, "-m", "train.loop", "--data", "data/smoke.txt", "--cpu", "--max-steps", "2", "--eval-interval", "1", "--eval-iters", "1", "--batch-size", "2", "--block-size", "16", "--n-layer", "2", "--n-head", "2", "--n-embd", "32", "--pos-encoding", "rope", "--norm-type", "rmsnorm", "--mlp-type", "swiglu", "--out-dir", "experiments/smoke_phase2"],
    [sys.executable, "-m", "train.loop", "--data", "data/smoke.txt", "--cpu", "--max-steps", "2", "--eval-interval", "1", "--eval-iters", "1", "--batch-size", "2", "--block-size", "16", "--n-layer", "2", "--n-head", "2", "--n-embd", "32", "--optimizer", "custom_adamw", "--out-dir", "experiments/smoke_phase3"],
    [sys.executable, "scripts/check_rope.py"],
    [sys.executable, "scripts/benchmark_attention.py", "--cpu", "--seq", "32"],
    [sys.executable, "scripts/benchmark_generation.py", "--cpu", "--new-tokens", "4"],
    [sys.executable, "scripts/check_peft.py"],
    [sys.executable, "scripts/check_moe.py"],
]


def main():
    for cmd in COMMANDS:
        print("RUN", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
