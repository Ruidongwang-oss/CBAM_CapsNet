from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

VARIANTS = [
    "cnn",
    "cbam_cnn",
    "capsnet",
    "ca_capsnet",
    "sa_capsnet",
    "cbam_capsnet_conventional",
    "cbam_capsnet_global",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run subject-dependent ablation variants.")
    parser.add_argument("--dataset", choices=["deap", "seed"], required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--task", choices=["valence", "arousal", "va", "seed"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    args = parser.parse_args()

    for variant in VARIANTS:
        command = [
            sys.executable, "-m", "cbam_capsnet_eeg.train_subject_dependent",
            "--dataset", args.dataset,
            "--data", str(args.data),
            "--task", args.task,
            "--variant", variant,
            "--output", str(args.output / variant),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--learning-rate", str(args.learning_rate),
        ]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
