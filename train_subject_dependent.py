from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from .data import load_subject, subject_files
from .training import run_fold, save_summary, split_training_validation


def main() -> None:
    parser = argparse.ArgumentParser(description="Trial-level subject-dependent evaluation.")
    parser.add_argument("--dataset", choices=["deap", "seed"], required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--task", choices=["valence", "arousal", "va", "seed"], required=True)
    parser.add_argument("--variant", default="cbam_capsnet_global")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    num_classes = {"valence": 2, "arousal": 2, "va": 4, "seed": 3}[args.task]
    args.output.mkdir(parents=True, exist_ok=True)
    records = []

    for file in subject_files(args.data):
        data = load_subject(file, args.task)
        x, y, trials = data["X"], data["y"], data["trial"]
        subject = int(np.unique(data["subject"])[0])
        splitter = GroupKFold(n_splits=5)
        for fold, (train_val_idx, test_idx) in enumerate(splitter.split(x, y, groups=trials), start=1):
            train_idx, val_idx = split_training_validation(train_val_idx, trials, seed=args.seed + fold)
            fold_output = args.output / f"subject_{subject:02d}" / f"fold_{fold}"
            manifest = {
                "protocol": "subject-dependent trial-level five-fold",
                "subject": subject,
                "fold": fold,
                "training_trials": sorted(map(int, np.unique(trials[train_idx]))),
                "validation_trials": sorted(map(int, np.unique(trials[val_idx]))),
                "test_trials": sorted(map(int, np.unique(trials[test_idx]))),
            }
            metrics = run_fold(
                x, y, train_idx, val_idx, test_idx, fold_output, num_classes, args.variant,
                args.seed + subject * 10 + fold, args.epochs, args.batch_size, args.learning_rate, manifest,
            )
            records.append({"subject": subject, "fold": fold, **metrics})
    save_summary(records, args.output)


if __name__ == "__main__":
    main()
