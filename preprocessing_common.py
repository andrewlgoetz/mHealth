"""Window settings and Random Forest features shared by UCI and WISDM."""

import numpy as np


ACTIVITY_NAMES = ("Walking", "Upstairs", "Downstairs", "Sitting", "Standing")
CHANNELS = ("x", "y", "z")
SAMPLING_RATE_HZ = 20
WINDOW_LENGTH = 100
STRIDE = 50
RF_STATISTICS = ("mean", "std", "min", "max", "median", "rms", "dominant_frequency")
RF_FEATURE_NAMES = [f"{axis}_{stat}" for axis in CHANNELS for stat in RF_STATISTICS]


def extract_rf_features(windows):
    """Return 21 features per unstandardized window in x, y, z order."""
    frequencies = np.fft.rfftfreq(WINDOW_LENGTH, d=1 / SAMPLING_RATE_HZ)
    features = np.empty((len(windows), len(RF_FEATURE_NAMES)))

    for row, window in enumerate(windows):
        for axis in range(len(CHANNELS)):
            signal = window[:, axis].astype(np.float64)
            mean = signal.mean()
            minimum = signal.min()
            maximum = signal.max()
            dominant_frequency = 0.0
            if minimum != maximum:
                # Skip DC after centering the signal.
                magnitudes = np.abs(np.fft.rfft(signal - mean))
                peak = np.argmax(magnitudes[1:]) + 1
                dominant_frequency = frequencies[peak]

            first = axis * len(RF_STATISTICS)
            features[row, first:first + len(RF_STATISTICS)] = [
                mean,
                signal.std(ddof=0),
                minimum,
                maximum,
                np.median(signal),
                np.sqrt(np.mean(signal ** 2)),
                dominant_frequency,
            ]

    return features
