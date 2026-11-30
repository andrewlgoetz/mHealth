"""
Shared Random Forest feature function (used identically by BOTH datasets).

Computes 7 features per axis, in this exact order:
    mean, standard deviation (population, ddof=0), minimum, maximum, median, RMS,
    dominant frequency
Features are concatenated in x, y, z axis order, giving 21 features per window.

Dominant frequency is computed from the mean-centred signal's FFT, excluding the zero-frequency
(DC) bin; a constant signal returns 0.0. The sampling rate (TARGET_HZ) sets the frequency axis.

IMPORTANT: Andrew's UCI pipeline must import and call THIS function so both datasets share one
feature definition and ordering. Do not fork this file.
"""
from __future__ import annotations
import numpy as np

from config import TARGET_HZ

FEATURE_NAMES_PER_AXIS = ["mean", "std", "min", "max", "median", "rms", "dom_freq"]
AXES = ["x", "y", "z"]
# Full ordered feature names: x_mean, x_std, ..., x_dom_freq, y_mean, ..., z_dom_freq
FEATURE_NAMES = [f"{ax}_{name}" for ax in AXES for name in FEATURE_NAMES_PER_AXIS]
N_FEATURES = len(FEATURE_NAMES)   # 21


def _dominant_frequency(axis_signal: np.ndarray, fs: float) -> float:
    """Dominant frequency of a 1D signal via FFT of the mean-centred signal, excluding DC."""
    x = axis_signal.astype(np.float64)
    x = x - x.mean()
    if not np.any(x):          # constant signal -> no dominant frequency
        return 0.0
    spectrum = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    # Exclude the zero-frequency bin (index 0).
    if len(spectrum) <= 1:
        return 0.0
    peak = int(np.argmax(spectrum[1:])) + 1
    return float(freqs[peak])


def window_features(window: np.ndarray, fs: float = TARGET_HZ) -> np.ndarray:
    """Compute the 21-feature vector for a single (WINDOW_LEN, 3) window.

    Parameters
    ----------
    window : (T, 3) array of accelerometer x/y/z in m/s^2
    fs     : sampling rate in Hz (defaults to the shared TARGET_HZ)

    Returns
    -------
    (21,) float64 feature vector, axis order x, y, z.
    """
    w = np.asarray(window, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != 3:
        raise ValueError(f"expected (T, 3) window, got {w.shape}")

    feats = []
    for j in range(3):
        a = w[:, j]
        feats.extend([
            a.mean(),
            a.std(ddof=0),                 # population standard deviation
            a.min(),
            a.max(),
            np.median(a),
            np.sqrt(np.mean(a ** 2)),      # RMS
            _dominant_frequency(a, fs),
        ])
    return np.asarray(feats, dtype=np.float64)


def features_for_windows(X: np.ndarray, fs: float = TARGET_HZ) -> np.ndarray:
    """Vectorized wrapper: compute features for every window in X (N, T, 3) -> (N, 21)."""
    return np.stack([window_features(X[i], fs) for i in range(len(X))]).astype(np.float64)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    demo = rng.normal(size=(4, 100, 3))
    F = features_for_windows(demo)
    print("feature matrix:", F.shape, "| names:", FEATURE_NAMES)
