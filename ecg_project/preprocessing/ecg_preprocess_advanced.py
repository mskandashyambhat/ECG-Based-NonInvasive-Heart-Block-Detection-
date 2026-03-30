import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass
class PreprocessConfig:
    sampling_rate: int = 250
    target_rate: int = 250
    lowcut_hz: float = 0.5
    highcut_hz: float = 40.0
    notch_hz: float = 50.0
    filter_order: int = 4
    normalization: str = "zscore"
    r_peak_min_distance_sec: float = 0.4
    beat_pre_ms: int = 200
    beat_post_ms: int = 400
    fixed_beat_length: int = 512
    min_amplitude_threshold: float = 0.1
    max_amplitude_threshold: float = 5.0


def bandpass_filter(
    signal: np.ndarray,
    sampling_rate: int,
    lowcut_hz: float = 0.5,
    highcut_hz: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    nyquist = 0.5 * sampling_rate
    low = lowcut_hz / nyquist
    high = highcut_hz / nyquist

    if not 0 < low < high < 1:
        raise ValueError("Invalid bandpass range.")

    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, signal)


def notch_filter(
    signal: np.ndarray,
    sampling_rate: int,
    notch_hz: float = 50.0,
    quality: int = 30,
) -> np.ndarray:
    nyquist = 0.5 * sampling_rate
    w0 = notch_hz / nyquist

    if not 0 < w0 < 1:
        return signal

    b, a = butter(quality, [w0 - 0.01, w0 + 0.01], btype="bandstop")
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

    raise ValueError("Unsupported normalization method.")


def resample_signal(
    signal: np.ndarray,
    orig_fs: int,
    target_fs: int,
) -> np.ndarray:
    if orig_fs == target_fs:
        return signal

    from scipy.signal import resample
    num_samples = int(len(signal) * target_fs / orig_fs)
    return resample(signal, num_samples)


def detect_r_peaks(
    signal: np.ndarray,
    sampling_rate: int,
    min_distance_sec: float = 0.4,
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


def extract_heartbeats(
    signal: np.ndarray,
    r_peaks: np.ndarray,
    sampling_rate: int,
    beat_pre_ms: int = 200,
    beat_post_ms: int = 400,
    fixed_length: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    pre_samples = int((beat_pre_ms / 1000.0) * sampling_rate)
    post_samples = int((beat_post_ms / 1000.0) * sampling_rate)

    beats = []
    valid_peaks = []

    for peak in r_peaks:
        start = peak - pre_samples
        end = peak + post_samples

        if start >= 0 and end <= len(signal):
            beat = signal[start:end]

            if len(beat) < fixed_length:
                beat = np.pad(beat, (0, fixed_length - len(beat)), mode="constant")
            else:
                beat = beat[:fixed_length]

            beats.append(beat)
            valid_peaks.append(peak)

    return np.asarray(beats, dtype=np.float32), np.asarray(valid_peaks, dtype=np.int64)


def validate_signal_quality(
    signal: np.ndarray,
    min_threshold: float = 0.1,
    max_threshold: float = 5.0,
    flatline_tolerance: float = 0.01,
) -> bool:
    if signal.size == 0:
        return False

    signal_std = np.std(signal)
    if signal_std < flatline_tolerance:
        return False

    signal_max = np.max(np.abs(signal))
    if signal_max < min_threshold or signal_max > max_threshold:
        return False

    return True


def preprocess_ecg(
    signal: np.ndarray,
    sampling_rate: int = 250,
    config: Optional[PreprocessConfig] = None,
) -> Dict[str, any]:
    cfg = config or PreprocessConfig()
    signal = np.asarray(signal, dtype=np.float64).flatten()

    if signal.size == 0:
        raise ValueError("Input ECG signal is empty.")

    filtered = bandpass_filter(
        signal,
        sampling_rate=sampling_rate,
        lowcut_hz=cfg.lowcut_hz,
        highcut_hz=cfg.highcut_hz,
        order=cfg.filter_order,
    )

    filtered = notch_filter(
        filtered,
        sampling_rate=sampling_rate,
        notch_hz=cfg.notch_hz,
    )

    if sampling_rate != cfg.target_rate:
        filtered = resample_signal(filtered, sampling_rate, cfg.target_rate)
        sampling_rate = cfg.target_rate

    normalized = normalize_signal(filtered, method=cfg.normalization)

    r_peaks = detect_r_peaks(
        normalized,
        sampling_rate=sampling_rate,
        min_distance_sec=cfg.r_peak_min_distance_sec,
    )

    heartbeats, valid_peaks = extract_heartbeats(
        normalized,
        r_peaks,
        sampling_rate=sampling_rate,
        beat_pre_ms=cfg.beat_pre_ms,
        beat_post_ms=cfg.beat_post_ms,
        fixed_length=cfg.fixed_beat_length,
    )

    is_quality = validate_signal_quality(
        normalized,
        min_threshold=cfg.min_amplitude_threshold,
        max_threshold=cfg.max_amplitude_threshold,
    )

    return {
        "raw": signal.astype(np.float32),
        "filtered": filtered.astype(np.float32),
        "normalized": normalized.astype(np.float32),
        "r_peaks": r_peaks,
        "heartbeats": heartbeats,
        "heartbeat_peaks": valid_peaks,
        "is_quality": is_quality,
        "sampling_rate": sampling_rate,
    }
