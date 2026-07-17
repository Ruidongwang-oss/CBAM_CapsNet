from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from .features import apply_standardizer
from .layers import CBAM, CapsuleLength, CapsuleWiseSquash, DynamicRoutingCapsules, GlobalSquash, PrimaryCapsules

CUSTOM_OBJECTS = {
    "CBAM": CBAM,
    "CapsuleLength": CapsuleLength,
    "CapsuleWiseSquash": CapsuleWiseSquash,
    "DynamicRoutingCapsules": DynamicRoutingCapsules,
    "GlobalSquash": GlobalSquash,
    "PrimaryCapsules": PrimaryCapsules,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create averaged CBAM spatial-attention heatmaps.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset-file", type=Path, required=True)
    parser.add_argument("--indices", type=Path, required=True)
    parser.add_argument("--task", choices=["valence", "arousal", "va", "seed"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, default=None)
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model, custom_objects=CUSTOM_OBJECTS)
    cbam_layer = model.get_layer("cbam")
    attention_model = tf.keras.Model(model.input, cbam_layer.output[2])

    with np.load(args.dataset_file) as payload:
        x = np.asarray(payload["X"])
        y = np.asarray(payload[args.task])
    indices = np.load(args.indices)
    normalizer_path = args.normalizer or args.model.parent / "normalizer.npz"
    with np.load(normalizer_path) as payload:
        mean, std = payload["mean"], payload["std"]
    x_test = apply_standardizer(x[indices], mean, std)
    y_test = y[indices]
    predictions = model.predict(x_test, verbose=0).argmax(axis=1)
    maps = attention_model.predict(x_test, verbose=0)[..., 0]

    classes = sorted(map(int, np.unique(y_test)))
    averages = []
    for cls in classes:
        mask = (y_test == cls) & (predictions == cls)
        if not np.any(mask):
            raise RuntimeError(f"No correctly classified samples for class {cls}.")
        average = maps[mask].mean(axis=0)
        minimum, maximum = average.min(), average.max()
        averages.append((average - minimum) / max(maximum - minimum, 1e-8))

    fig, axes = plt.subplots(1, len(classes), figsize=(4.6 * len(classes), 4.0), constrained_layout=True)
    if len(classes) == 1:
        axes = [axes]
    image = None
    for axis, cls, average in zip(axes, classes, averages):
        image = axis.imshow(average, vmin=0, vmax=1, aspect="auto")
        axis.set_title(f"Class {cls}")
        axis.set_xlabel("Topology column")
        axis.set_ylabel("Topology row")
    fig.colorbar(image, ax=axes, label="Normalized attention weight")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
