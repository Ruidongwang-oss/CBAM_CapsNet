from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .constants import BANDS, DEAP_CHANNELS, DEAP_COORDS
from .features import extract_multiband_de, stack_band_grids


def binary_label(score: float, mode: str) -> int:
    if mode == "ge":
        return int(score >= 5.0)
    if mode == "gt":
        return int(score > 5.0)
    raise ValueError("threshold mode must be 'ge' or 'gt'.")


def process_subject(path: Path, output: Path, threshold_mode: str) -> None:
    with path.open("rb") as handle:
        payload = pickle.load(handle, encoding="latin1")
    data = np.asarray(payload["data"], dtype=np.float64)
    labels = np.asarray(payload["labels"], dtype=np.float64)
    if data.ndim != 3 or data.shape[1] < 32:
        raise ValueError(f"Unexpected DEAP data shape in {path}: {data.shape}")

    fs = 128.0
    baseline_samples = int(3 * fs)
    all_x, all_v, all_a, all_va, all_trial, all_segment = [], [], [], [], [], []

    for trial_idx in tqdm(range(data.shape[0]), desc=path.stem, leave=False):
        eeg = data[trial_idx, :32]
        baseline = eeg[:, :baseline_samples]
        stimulus = eeg[:, baseline_samples:]

        baseline_de = extract_multiband_de(baseline, fs=fs)
        stimulus_de = extract_multiband_de(stimulus, fs=fs)
        corrected = {
            band: stimulus_de[band] - baseline_de[band].mean(axis=1, keepdims=True)
            for band in BANDS
        }
        x_trial = stack_band_grids(corrected, DEAP_CHANNELS, DEAP_COORDS)
        v = binary_label(float(labels[trial_idx, 0]), threshold_mode)
        a = binary_label(float(labels[trial_idx, 1]), threshold_mode)
        # Class order: 0=LVLA, 1=LVHA, 2=HVLA, 3=HVHA.
        va = 2 * v + a

        n = x_trial.shape[0]
        all_x.append(x_trial)
        all_v.append(np.full(n, v, dtype=np.int64))
        all_a.append(np.full(n, a, dtype=np.int64))
        all_va.append(np.full(n, va, dtype=np.int64))
        all_trial.append(np.full(n, trial_idx, dtype=np.int64))
        all_segment.append(np.arange(n, dtype=np.int64))

    subject = int(path.stem.lstrip("sS"))
    np.savez_compressed(
        output,
        X=np.concatenate(all_x),
        valence=np.concatenate(all_v),
        arousal=np.concatenate(all_a),
        va=np.concatenate(all_va),
        trial=np.concatenate(all_trial),
        segment=np.concatenate(all_segment),
        subject=np.full(sum(map(len, all_v)), subject, dtype=np.int64),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare DEAP 8x9x4 DE features.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threshold-mode", choices=["ge", "gt"], default="ge")
    args = parser.parse_args()

    files = sorted(args.input.glob("s*.dat"))
    if not files:
        raise FileNotFoundError(f"No DEAP .dat files found in {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    for path in files:
        process_subject(path, args.output / f"subject_{int(path.stem[1:]):02d}.npz", args.threshold_mode)


if __name__ == "__main__":
    main()
