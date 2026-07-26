import subprocess
import sys


COMMON = [sys.executable, "-m", "train.loop", "--data", "data/smoke.txt", "--cpu", "--max-steps", "10", "--eval-interval", "5", "--eval-iters", "1", "--batch-size", "4", "--block-size", "32", "--n-layer", "2", "--n-head", "2", "--n-embd", "64"]


def main():
    runs = {
        "custom_adamw_warmup": ["--optimizer", "custom_adamw", "--warmup-steps", "5"],
        "custom_adamw_no_warmup": ["--optimizer", "custom_adamw", "--warmup-steps", "0"],
        "manual_loss_scaling_overflow": ["--optimizer", "custom_adamw", "--manual-amp", "--trigger-overflow"],
    }
    for name, flags in runs.items():
        subprocess.run(COMMON + flags + ["--out-dir", f"experiments/phase3_{name}"], check=True)


if __name__ == "__main__":
    main()

