import numpy as np
from scipy.signal import welch

SAMPLE_RATE = 44100
N_FEATURES = 64
FEATURE_EDGES = np.geomspace(20, 20000, N_FEATURES + 1)


# Average power spectrum of overlapping, windowed frames.
def average_spectrum(audio, sample_rate):
    audio = np.asarray(audio, dtype=float)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.ndim != 1 or len(audio) < 1024:
        raise ValueError('Audio must contain at least 1024 samples.')
    if sample_rate / 2 < FEATURE_EDGES[-1]:
        raise ValueError('Use audio sampled at 40 kHz or higher.')
    if not np.all(np.isfinite(audio)):
        raise ValueError('Audio contains invalid samples.')
    frequencies, power = welch(
        audio, fs=sample_rate, window='hann',
        nperseg=min(32768, len(audio)), detrend=False,
        scaling='density'
    )
    return frequencies, power


# Compact log-frequency features from the modified signal alone.
def extract_features(audio, sample_rate):
    frequencies, power = average_spectrum(audio, sample_rate)
    features = []
    for low, high in zip(FEATURE_EDGES[:-1], FEATURE_EDGES[1:]):
        mask = (frequencies >= low) & (frequencies < high)
        if np.any(mask):
            energy = np.mean(power[mask])
        else:
            energy = np.interp(np.sqrt(low * high), frequencies, power)
        features.append(10 * np.log10(max(energy, 1e-15)))
    return np.asarray(features, dtype=np.float32)


# Transform existing raw log-power features without changing the NPZ dataset.
# Subtracting each row's mean removes an overall volume offset.
def center_features(X):
    X = np.asarray(X)
    return X - X.mean(axis=1, keepdims=True)


def centered_with_differences(X):
    centered = center_features(X)
    return np.column_stack((centered, np.diff(centered, axis=1)))
