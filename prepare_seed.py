from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from tqdm import tqdm

from .constants import SEED_CHANNELS, SEED_COORDS
from .features import extract_multiband_de, stack_band_grids

TRIAL_PATTERN = re.compile(r".*eeg(\d+)$", re.IGNORECASE)


def subject_from_filename(path: Path) -> int:
    match = re.match(r"(\d+)_", path.stem)
    if not match:
        raise ValueError(f"Cannot infer SEED subject from filename {path.name}")
    return int(match.group(1))


def extract_trials(mat: dict) -> list[tuple[int, np.ndarray]]:
    trials = []
    for key, value in mat.items():
        match = TRIAL_PATTERN.fullmatch(key)
        if not match:
            continue
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim != 2:
            continue
        if arr.shape[0] != 62 and arr.shape[1] == 62:
            arr = arr.T
        if arr.shape[0] != 62:
            raise ValueError(f"Trial {key} has shape {arr.shape}; expected 62 channels.")
        trials.append((int(match.group(1)) - 1, arr))
    return sorted(trials, key=lambda item: item[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SEED 8x9x4 DE features.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    label_file = args.input / "label.mat"
    if not label_file.exists():
        raise FileNotFoundError(f"Missing {label_file}")
    labels_raw = np.asarray(loadmat(label_file)["label"]).reshape(-1)
    labels = {idx: int(value + 1) for idx, value in enumerate(labels_raw)}  # -1,0,1 -> 0,1,2

    by_subject: dict[int, list[Path]] = defaultdict(list)
    for path in sorted(args.input.glob("*.mat")):
        if path.name.lower() == "label.mat":
            continue
        by_subject[subject_from_filename(path)].append(path)
    if not by_subject:
        raise FileNotFoundError(f"No SEED subject/session .mat files found in {args.input}")

    args.output.mkdir(parents=True, exist_ok=True)
    fs = 200.0

    for subject, paths in sorted(by_subject.items()):
        all_x, all_y, all_trial, all_session, all_segment = [], [], [], [], []
        for session_idx, path in enumerate(sorted(paths), start=1):
            mat = loadmat(path)
            trials = extract_trials(mat)
            if len(trials) != 15:
                raise ValueError(f"Expected 15 trial variables in {path}, found {len(trials)}")
            for trial_idx, eeg in tqdm(trials, desc=f"S{subject:02d} session {session_idx}", leave=False):
                band_de = extract_multiband_de(eeg, fs=fs)
                x_trial = stack_band_grids(band_de, SEED_CHANNELS, SEED_COORDS)
                n = x_trial.shape[0]
                global_trial = (session_idx - 1) * 15 + trial_idx
                all_x.append(x_trial)
                all_y.append(np.full(n, labels[trial_idx], dtype=np.int64))
                all_trial.append(np.full(n, global_trial, dtype=np.int64))
                all_session.append(np.full(n, session_idx, dtype=np.int64))
                all_segment.append(np.arange(n, dtype=np.int64))

        np.savez_compressed(
            args.output / f"subject_{subject:02d}.npz",
            X=np.concatenate(all_x),
            seed=np.concatenate(all_y),
            trial=np.concatenate(all_trial),
            session=np.concatenate(all_session),
            segment=np.concatenate(all_segment),
            subject=np.full(sum(map(len, all_y)), subject, dtype=np.int64),
        )


if __name__ == "__main__":
    main()
