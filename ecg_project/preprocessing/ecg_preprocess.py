from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


@dataclass
class PreprocessConfig:
    sampling_rate: int = 250
    lowcut_hz: float = 0.5
    highcut_hz: float = 40.0
    filter_order: int = 4
    normalization: str = "zscore"
    segment_size: int = 500
    segment_stride: Optional[int] = 250
    qrs_min_distance_sec: float = 0.2


def bandpass_filter(
    signal: np.ndarray,
    sampling_rate: int,
    lowcut_hz: float,
    highcut_hz: float,
    order: int = 4,
) -> np.ndarray:
    nyquist = 0.5 * sampling_rate
    low = lowcut_hz / nyquist
    high = highcut_hz / nyquist

    if not 0 < low < high < 1:
        raise ValueError("Invalid bandpass range. Ensure 0 < lowcut < highcut < nyquist.")

    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, signal)


def normalize_signal(signal: np.ndarray, method: str = "zscore") -> np.ndarray:
    method = method.lower()

    if method == "zscore":
        mean = float(np.mean(signal))
        std = float(np.std(signal))
        std = std if std > 1e-8 else 1.0
        return (signal - mean) / std

    if method == "minmax":
        min_val = float(np.min(signal))
        max_val = float(np.max(signal))
        scale = (max_val - min_val) if (max_val - min_val) > 1e-8 else 1.0
        return (signal - min_val) / scale

    raise ValueError("Unsupported normalization method. Use 'zscore' or 'minmax'.")


def segment_signal(
    signal: np.ndarray,
    segment_size: int,
    stride: Optional[int] = None,
) -> np.ndarray:
    if segment_size <= 0:
        raise ValueError("segment_size must be > 0")

    stride = stride if stride is not None else segment_size
    if stride <= 0:
        raise ValueError("stride must be > 0")

    if len(signal) < segment_size:
        return np.empty((0, segment_size), dtype=np.float32)

    segments = []
    for start in range(0, len(signal) - segment_size + 1, stride):
        segments.append(signal[start : start + segment_size])

    return np.asarray(segments, dtype=np.float32)


def detect_qrs_peaks(
    signal: np.ndarray,
    sampling_rate: int,
    min_distance_sec: float = 0.2,
) -> np.ndarray:
    diff_signal = np.diff(signal, prepend=signal[0])
    squared = diff_signal**2

    window_size = max(1, int(0.12 * sampling_rate))
    kernel = np.ones(window_size, dtype=np.float64) / window_size
    integrated = np.convolve(squared, kernel, mode="same")

    threshold = np.mean(integrated) + 0.5 * np.std(integrated)
    min_distance = max(1, int(min_distance_sec * sampling_rate))

    peaks, _ = find_peaks(integrated, height=threshold, distance=min_distance)
    return peaks.astype(np.int64)


def preprocess_ecg(
    signal: np.ndarray,
    config: Optional[PreprocessConfig] = None,
) -> Dict[str, np.ndarray]:
    cfg = config or PreprocessConfig()
    signal = np.asarray(signal, dtype=np.float64).flatten()

    if signal.size == 0:
        raise ValueError("Input ECG signal is empty.")

    filtered = bandpass_filter(
        signal=signal,
        sampling_rate=cfg.sampling_rate,
        lowcut_hz=cfg.lowcut_hz,
        highcut_hz=cfg.highcut_hz,
        order=cfg.filter_order,
    )
    normalized = normalize_signal(filtered, method=cfg.normalization)
    segments = segment_signal(
        normalized,
        segment_size=cfg.segment_size,
        stride=cfg.segment_stride,
    )
    qrs_peaks = detect_qrs_peaks(
        normalized,
        sampling_rate=cfg.sampling_rate,
        min_distance_sec=cfg.qrs_min_distance_sec,
    )

    return {
        "raw": signal.astype(np.float32),
        "filtered": filtered.astype(np.float32),
        "normalized": normalized.astype(np.float32),
        "segments": segments,
        "qrs_peaks": qrs_peaks,
    }
