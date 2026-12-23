from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import rfft, irfft, rfftfreq


BASE_DIR = Path(__file__).resolve().parent

BAND_FREQUENCIES = np.array([
    31.25, 62.5, 125, 250, 500,
    1000, 2000, 4000, 8000, 16000
])


# Construct a smooth gain curve on a logarithmic frequency scale.
def eq_curve(frequencies, gains_db):
    gains_db = np.asarray(gains_db, dtype=float)
    if gains_db.shape != (10,) or not np.all(np.isfinite(gains_db)):
        raise ValueError("Provide 10 finite EQ gains in dB.")

    # Avoid taking log(0) at the DC bin.
    frequencies = np.maximum(frequencies, BAND_FREQUENCIES[0])
    return np.interp(
        np.log2(frequencies),
        np.log2(BAND_FREQUENCIES),
        gains_db
    )


# Apply an offline, frequency-domain graphic EQ.
def apply_eq(audio, sample_rate, gains_db):
    audio = np.asarray(audio, dtype=float)
    if audio.ndim not in (1, 2) or len(audio) == 0:
        raise ValueError("Audio must be a non-empty mono or stereo array.")
    if sample_rate <= 32000:
        raise ValueError("Sample rate must be above 32000 Hz for the 16 kHz band.")
    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains invalid samples.")

    spectrum = rfft(audio, axis=0)
    frequencies = rfftfreq(len(audio), d=1 / sample_rate)
    gain_db = eq_curve(frequencies, gains_db)
    gain_linear = 10 ** (gain_db / 20)

    if audio.ndim == 2:
        gain_linear = gain_linear[:, None]

    equalized = irfft(spectrum * gain_linear, n=len(audio), axis=0)
    return equalized


# Test the EQ using one held-out three-second clip.
def main():
    # Track 148096 is a CC-BY 4.0 held-out recording in our source manifest.
    track = BASE_DIR / "data/raw/test/148096.wav"
    if not track.exists():
        raise FileNotFoundError("Restore held-out demo track 148096 from the manifest.")

    audio, sr = sf.read(track, dtype="float64")
    clean = audio[:3 * sr]
    gains = np.array([6, 8, 4, 2, -3, -5, -2, 4, 6, -4])

    equalized = apply_eq(clean, sr, gains)
    restored = apply_eq(equalized, sr, -gains)

    flat = apply_eq(clean, sr, np.zeros(10))
    flat_error = np.sqrt(np.mean((clean - flat) ** 2))
    inverse_error = np.sqrt(np.mean((clean - restored) ** 2))

    # Use the SAME scale for all three files to avoid clipping
    # without introducing an unknown relative volume change.
    peak = max(np.max(np.abs(x)) for x in (clean, equalized, restored))
    scale = min(1.0, 0.95 / max(peak, 1e-12))

    output = BASE_DIR / "outputs"
    output.mkdir(exist_ok=True)
    sf.write(output / "clean.wav", clean * scale, sr, subtype="PCM_24")
    sf.write(output / "equalized.wav", equalized * scale, sr, subtype="PCM_24")
    sf.write(output / "restored.wav", restored * scale, sr, subtype="PCM_24")

    print("Source:", track)
    print("Sample rate:", sr)
    print("Duration:", len(clean) / sr, "seconds")
    print("\nApplied EQ gains:")
    for frequency, gain in zip(BAND_FREQUENCIES, gains):
        print(f"{frequency:8g} Hz: {gain:+.1f} dB")
    print(f"\nFlat EQ RMSE: {flat_error:.3e}")
    print(f"Inverse EQ RMSE: {inverse_error:.3e}")
    assert flat_error < 1e-9 and inverse_error < 1e-9
    print("EQ tests passed!")
    print("Audio files saved in outputs/.")


if __name__ == "__main__":
    main()
