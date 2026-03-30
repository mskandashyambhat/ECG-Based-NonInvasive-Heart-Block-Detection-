import numpy as np
from typing import Dict, Optional
from scipy.signal import find_peaks


class ECGFeatureExtractor:
    def __init__(self, sampling_rate: int = 250):
        self.fs = sampling_rate

    def compute_heart_rate(self, r_peaks: np.ndarray) -> float:
        if len(r_peaks) < 2:
            return 0.0

        rr_intervals_sec = np.diff(r_peaks) / self.fs
        rr_intervals_ms = rr_intervals_sec * 1000
        avg_rr_ms = np.mean(rr_intervals_ms)

        if avg_rr_ms > 0:
            return 60000.0 / avg_rr_ms
        return 0.0

    def compute_rr_intervals(self, r_peaks: np.ndarray) -> Dict[str, float]:
        if len(r_peaks) < 2:
            return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}

        rr_intervals_ms = np.diff(r_peaks) / self.fs * 1000

        return {
            "mean": float(np.mean(rr_intervals_ms)),
            "std": float(np.std(rr_intervals_ms)),
            "min": float(np.min(rr_intervals_ms)),
            "max": float(np.max(rr_intervals_ms)),
        }

    def compute_qrs_duration(
        self, signal: np.ndarray, r_peaks: np.ndarray
    ) -> float:
        if len(r_peaks) == 0:
            return 0.0

        pre_samples = int(0.04 * self.fs)
        post_samples = int(0.04 * self.fs)

        qrs_durations = []

        for peak in r_peaks:
            start = max(0, peak - pre_samples)
            end = min(len(signal), peak + post_samples)
            segment = signal[start:end]

            threshold = np.max(np.abs(segment)) * 0.25
            above_threshold = np.abs(segment) > threshold
            qrs_samples = np.sum(above_threshold)
            qrs_ms = (qrs_samples / self.fs) * 1000

            if 20 < qrs_ms < 200:
                qrs_durations.append(qrs_ms)

        if qrs_durations:
            return float(np.mean(qrs_durations))

        return 100.0

    def compute_pr_interval(
        self, signal: np.ndarray, r_peaks: np.ndarray
    ) -> float:
        if len(r_peaks) < 2:
            return 0.0

        pr_intervals = []
        pre_samples = int(0.24 * self.fs)

        for peak in r_peaks[1:]:
            start = max(0, peak - pre_samples)
            segment = signal[start:peak]

            if len(segment) > 10:
                p_wave_end = np.argmax(np.abs(segment)) + start
                p_to_r_ms = (peak - p_wave_end) / self.fs * 1000

                if 20 < p_to_r_ms < 300:
                    pr_intervals.append(p_to_r_ms)

        if pr_intervals:
            return float(np.mean(pr_intervals))

        return 160.0

    def compute_qt_interval(
        self, signal: np.ndarray, r_peaks: np.ndarray
    ) -> float:
        if len(r_peaks) == 0:
            return 0.0

        qt_intervals = []
        post_samples = int(0.6 * self.fs)

        for peak in r_peaks:
            end_idx = min(len(signal), peak + post_samples)
            segment = signal[peak:end_idx]

            if len(segment) > 10:
                threshold = np.max(np.abs(segment)) * 0.1
                above_threshold = np.abs(segment) > threshold
                t_wave_end_idx = np.where(above_threshold)[0]

                if len(t_wave_end_idx) > 0:
                    t_end = peak + t_wave_end_idx[-1]
                    qt_ms = (t_end - peak) / self.fs * 1000

                    if 200 < qt_ms < 700:
                        qt_intervals.append(qt_ms)

        if qt_intervals:
            return float(np.mean(qt_intervals))

        return 400.0

    def compute_rhythm_regularity(self, r_peaks: np.ndarray) -> float:
        if len(r_peaks) < 3:
            return 1.0

        rr_intervals = np.diff(r_peaks)
        rr_cv = np.std(rr_intervals) / np.mean(rr_intervals)

        regularity = max(0.0, 1.0 - rr_cv)
        return float(regularity)

    def extract_all_features(
        self, signal: np.ndarray, r_peaks: np.ndarray
    ) -> Dict[str, any]:
        return {
            "heart_rate_bpm": self.compute_heart_rate(r_peaks),
            "rr_intervals_ms": self.compute_rr_intervals(r_peaks),
            "qrs_duration_ms": self.compute_qrs_duration(signal, r_peaks),
            "pr_interval_ms": self.compute_pr_interval(signal, r_peaks),
            "qt_interval_ms": self.compute_qt_interval(signal, r_peaks),
            "rhythm_regularity": self.compute_rhythm_regularity(r_peaks),
        }
