from pathlib import Path

import numpy as np
from equalizer import BAND_FREQUENCIES, eq_curve
from features import average_spectrum


# Fit the ten EQ settings to the ratio of average power spectra.
def estimate_reference(clean, equalized, sample_rate, ignore_overall_gain=False, return_offset=False):
    f, original_power = average_spectrum(clean, sample_rate)
    f2, modified_power = average_spectrum(equalized, sample_rate)
    if not np.array_equal(f, f2):
        raise ValueError('Reference and input must use matching spectral grids.')

    peak = original_power.max()
    if peak <= 1e-15:
        raise ValueError('Reference audio is silent.')

    # Ignore bins with almost no original signal. Give each octave
    # comparable influence rather than letting treble dominate by bin count.
    valid = (f >= 20) & (f <= 20000) & (original_power > peak * 1e-10)
    valid &= modified_power > 0
    if not np.any(valid):
        raise ValueError('Reference has insufficient spectral energy.')

    ratio_db = 10 * np.log10(modified_power[valid] / original_power[valid])
    freq = f[valid]
    # Each unit-gain curve gives the contribution of one EQ band.
    basis = np.column_stack([
        eq_curve(freq, unit) for unit in np.eye(10)
    ])
    weights = np.sqrt(1 / freq)
    gains = np.linalg.lstsq(
        basis * weights[:, None], ratio_db * weights, rcond=None
    )[0]
    # An unknown recording volume change cannot be separated from uniform EQ.
    offset = float(np.median(gains))
    if ignore_overall_gain:
        gains = gains - offset
    gains = np.clip(gains, -12, 12)
    return (gains, offset) if return_offset else gains


if __name__ == '__main__':
    import soundfile as sf
    base_dir = Path(__file__).resolve().parent
    clean, sr = sf.read(base_dir / 'outputs/clean.wav')
    modified, sr2 = sf.read(base_dir / 'outputs/equalized.wav')
    if sr != sr2 or len(clean) != len(modified):
        raise ValueError('Demo files must have matching lengths and sample rates.')
    predicted = estimate_reference(clean, modified, sr)
    true = np.array([6, 8, 4, 2, -3, -5, -2, 4, 6, -4])
    print('Frequency (Hz) | True (dB) | Estimated (dB)')
    for f, t, p in zip(BAND_FREQUENCIES, true, predicted):
        print(f'{f:14g} | {t:+9.2f} | {p:+14.2f}')
    print(f'Reference MAE: {np.mean(np.abs(true - predicted)):.4f} dB')
