import subprocess
import sys


BASE = [sys.executable, "-m", "train.loop", "--data", "data/smoke.txt", "--cpu", "--max-steps", "20", "--eval-interval", "10", "--eval-iters", "2", "--batch-size", "4", "--block-size", "32", "--n-layer", "2", "--n-head", "2", "--n-embd", "64"]


VARIANTS = {
    "baseline": [],
    "rope": ["--pos-encoding", "rope"],
    "rmsnorm": ["--norm-type", "rmsnorm"],
    "swiglu": ["--mlp-type", "swiglu"],
    "modern_block": ["--pos-encoding", "rope", "--norm-type", "rmsnorm", "--mlp-type", "swiglu"],
}


def main():
    for name, flags in VARIANTS.items():
        subprocess.run(BASE + flags + ["--out-dir", f"experiments/phase2_{name}"], check=True)


if __name__ == "__main__":
    main()

