from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .data import concatenate_subjects, subject_files
from .training import run_fold, save_summary, split_training_validation


def main() -> None:
    parser = argparse.ArgumentParser(description="Leave-one-subject-out evaluation.")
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

    paths = subject_files(args.data)
    data = concatenate_subjects(paths, args.task)
    x, y, subjects = data["X"], data["y"], data["subject"]
    num_classes = {"valence": 2, "arousal": 2, "va": 4, "seed": 3}[args.task]
    args.output.mkdir(parents=True, exist_ok=True)
    records = []

    for fold, held_out in enumerate(sorted(map(int, np.unique(subjects))), start=1):
        test_idx = np.flatnonzero(subjects == held_out)
        train_val_idx = np.flatnonzero(subjects != held_out)
        train_idx, val_idx = split_training_validation(train_val_idx, subjects, seed=args.seed + fold)
        fold_output = args.output / f"held_out_subject_{held_out:02d}"
        manifest = {
            "protocol": "leave-one-subject-out",
            "held_out_subject": held_out,
            "training_subjects": sorted(map(int, np.unique(subjects[train_idx]))),
            "validation_subjects": sorted(map(int, np.unique(subjects[val_idx]))),
            "test_subjects": [held_out],
        }
        metrics = run_fold(
            x, y, train_idx, val_idx, test_idx, fold_output, num_classes, args.variant,
            args.seed + held_out, args.epochs, args.batch_size, args.learning_rate, manifest,
        )
        records.append({"held_out_subject": held_out, **metrics})
    save_summary(records, args.output)


if __name__ == "__main__":
    main()
