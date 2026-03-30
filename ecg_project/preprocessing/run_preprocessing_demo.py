import numpy as np

from preprocessing.ecg_preprocess import PreprocessConfig, preprocess_ecg


if __name__ == "__main__":
    fs = 250
    t = np.linspace(0, 10, fs * 10, endpoint=False)

    ecg_like = (
        0.9 * np.sin(2 * np.pi * 1.2 * t)
        + 0.2 * np.sin(2 * np.pi * 2.4 * t)
        + 0.05 * np.random.randn(len(t))
    )

    result = preprocess_ecg(
        ecg_like,
        config=PreprocessConfig(
            sampling_rate=fs,
            normalization="zscore",
            segment_size=500,
            segment_stride=250,
        ),
    )

    print("Raw shape:", result["raw"].shape)
    print("Filtered shape:", result["filtered"].shape)
    print("Normalized shape:", result["normalized"].shape)
    print("Segments shape:", result["segments"].shape)
    print("QRS peaks found:", len(result["qrs_peaks"]))
