from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


def subject_files(directory: Path) -> list[Path]:
    files = sorted(directory.glob("subject_*.npz"))
    if not files:
        raise FileNotFoundError(f"No processed subject_*.npz files in {directory}")
    return files


def load_subject(path: Path, task: str) -> dict[str, np.ndarray]:
    with np.load(path) as payload:
        if task not in payload.files:
            raise KeyError(f"Task {task!r} not found in {path}; keys={payload.files}")
        result = {key: np.asarray(payload[key]) for key in payload.files}
        result["y"] = result[task].astype(np.int64)
    return result


def concatenate_subjects(paths: Iterable[Path], task: str) -> dict[str, np.ndarray]:
    loaded = [load_subject(path, task) for path in paths]
    keys = set.intersection(*(set(item.keys()) for item in loaded))
    return {key: np.concatenate([item[key] for item in loaded], axis=0) for key in keys}
