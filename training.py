from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

from .features import apply_standardizer, fit_standardizer
from .metrics import classification_metrics
from .model import build_model


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def split_training_validation(indices: np.ndarray, groups: np.ndarray, seed: int, validation_fraction: float = 0.2):
    splitter = GroupShuffleSplit(n_splits=1, test_size=validation_fraction, random_state=seed)
    local_train, local_val = next(splitter.split(indices, groups=groups[indices]))
    return indices[local_train], indices[local_val]


def class_weights(y: np.ndarray) -> dict[int, float]:
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return {int(cls): float(weight) for cls, weight in zip(classes, weights)}


def run_fold(
    x: np.ndarray,
    y: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    test_indices: np.ndarray,
    output: Path,
    num_classes: int,
    variant: str,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    split_manifest: dict,
) -> dict[str, float]:
    import tensorflow as tf

    set_seed(seed)
    output.mkdir(parents=True, exist_ok=True)
    mean, std = fit_standardizer(x[train_indices])
    x_train = apply_standardizer(x[train_indices], mean, std)
    x_val = apply_standardizer(x[validation_indices], mean, std)
    x_test = apply_standardizer(x[test_indices], mean, std)

    model, _, _ = build_model(num_classes=num_classes, variant=variant, learning_rate=learning_rate)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(output / "best.keras", monitor="val_accuracy", mode="max", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=15, restore_best_weights=True),
        tf.keras.callbacks.CSVLogger(output / "history.csv"),
    ]
    model.fit(
        x_train,
        y[train_indices],
        validation_data=(x_val, y[validation_indices]),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights(y[train_indices]),
        callbacks=callbacks,
        verbose=2,
    )
    probabilities = model.predict(x_test, batch_size=batch_size, verbose=0)
    predictions = probabilities.argmax(axis=1)
    metrics = classification_metrics(y[test_indices], predictions)

    np.save(output / "test_indices.npy", test_indices)
    np.savez_compressed(output / "normalizer.npz", mean=mean, std=std)
    pd.DataFrame({
        "sample_index": test_indices,
        "ground_truth": y[test_indices],
        "prediction": predictions,
        **{f"probability_{idx}": probabilities[:, idx] for idx in range(num_classes)},
    }).to_csv(output / "predictions.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
    return metrics


def save_summary(records: list[dict], output: Path) -> None:
    frame = pd.DataFrame(records)
    frame.to_csv(output / "summary.csv", index=False)
    metric_columns = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    summary = {
        metric: {
            "mean": float(frame[metric].mean()),
            "sample_standard_deviation": float(frame[metric].std(ddof=1)),
        }
        for metric in metric_columns
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
