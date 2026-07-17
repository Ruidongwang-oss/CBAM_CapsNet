from __future__ import annotations

from typing import Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .constants import BANDS


def bandpass_filter(signal: np.ndarray, fs: float, low: float, high: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass filtering along the final axis."""
    if signal.shape[-1] < 4:
        raise ValueError("Signal is too short for filtering.")
    nyquist = fs / 2.0
    if not 0 < low < high < nyquist:
        raise ValueError(f"Invalid passband ({low}, {high}) for fs={fs}.")
    sos = butter(order, [low / nyquist, high / nyquist], btype="bandpass", output="sos")
    return sosfiltfilt(sos, signal, axis=-1)


def segment_non_overlapping(signal: np.ndarray, window_samples: int) -> np.ndarray:
    """Return shape (..., n_windows, window_samples), dropping an incomplete tail."""
    if window_samples <= 0:
        raise ValueError("window_samples must be positive.")
    n_windows = signal.shape[-1] // window_samples
    if n_windows == 0:
        return np.empty((*signal.shape[:-1], 0, window_samples), dtype=signal.dtype)
    trimmed = signal[..., : n_windows * window_samples]
    return trimmed.reshape(*signal.shape[:-1], n_windows, window_samples)


def differential_entropy(windows: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Gaussian differential entropy along the final window axis."""
    variance = np.var(windows, axis=-1, ddof=1)
    variance = np.maximum(variance, eps)
    return 0.5 * np.log(2.0 * np.pi * np.e * variance)


def extract_multiband_de(
    signal: np.ndarray,
    fs: float,
    window_seconds: float = 0.5,
    bands: Mapping[str, Tuple[float, float]] = BANDS,
    filter_order: int = 4,
) -> Dict[str, np.ndarray]:
    """Extract DE arrays shaped (channels, windows) for each frequency band."""
    window_samples = int(round(window_seconds * fs))
    output: Dict[str, np.ndarray] = {}
    for name, (low, high) in bands.items():
        filtered = bandpass_filter(signal, fs, low, high, order=filter_order)
        windows = segment_non_overlapping(filtered, window_samples)
        output[name] = differential_entropy(windows)
    return output


def map_channels_to_grid(
    channel_values: np.ndarray,
    channel_names: Sequence[str],
    coordinates: Mapping[str, Tuple[int, int]],
    height: int = 8,
    width: int = 9,
) -> np.ndarray:
    """
    Map channel values shaped (channels, windows) to (windows, height, width).
    Empty grid positions are zero-filled.
    """
    if channel_values.ndim != 2:
        raise ValueError("channel_values must have shape (channels, windows).")
    if channel_values.shape[0] != len(channel_names):
        raise ValueError("Channel count does not match channel_names.")
    grid = np.zeros((channel_values.shape[1], height, width), dtype=np.float32)
    for idx, name in enumerate(channel_names):
        key = name if name in coordinates else name.upper()
        if key not in coordinates:
            raise KeyError(f"No topology coordinate for channel {name!r}.")
        row, col = coordinates[key]
        grid[:, row, col] = channel_values[idx].astype(np.float32)
    return grid


def stack_band_grids(
    band_de: Mapping[str, np.ndarray],
    channel_names: Sequence[str],
    coordinates: Mapping[str, Tuple[int, int]],
    band_order: Iterable[str] = ("theta", "alpha", "beta", "gamma"),
) -> np.ndarray:
    grids = [map_channels_to_grid(band_de[name], channel_names, coordinates) for name in band_order]
    return np.stack(grids, axis=-1).astype(np.float32)


def fit_standardizer(x: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std = np.maximum(std, eps)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_standardizer(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(np.float32)
