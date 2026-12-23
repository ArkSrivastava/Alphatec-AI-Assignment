import argparse
from math import gcd
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from equalizer import BAND_FREQUENCIES, apply_eq
from features import SAMPLE_RATE, extract_features
from reference_match import estimate_reference
from parametric import fit_parametric, apply_parametric


MODEL_PATH = Path(__file__).resolve().parent / "models/eq_model.joblib"
CLIP_SECONDS = 3


def load_audio(path):
    audio, sr = sf.read(path, dtype="float64")

    if sr < 40000:
        raise ValueError("Use a WAV sampled at 40 kHz or higher.")

    if len(audio) < 1024 or not np.all(np.isfinite(audio)):
        raise ValueError("Audio is too short or contains invalid samples.")

    if np.max(np.abs(audio)) <= 1e-7:
        raise ValueError("Audio is silent.")

    return audio, sr


def resample_audio(audio, sr):
    if sr == SAMPLE_RATE:
        return audio

    common = gcd(sr, SAMPLE_RATE)
    return resample_poly(
        audio, SAMPLE_RATE // common, sr // common, axis=0
    )


def predict_gains(audio, sr):
    model = joblib.load(MODEL_PATH)
    analysis_audio = resample_audio(audio, sr)
    clip_samples = CLIP_SECONDS * SAMPLE_RATE

    # For a longer recording, average predictions across 3-second clips.
    mono = (analysis_audio.mean(axis=1)
            if analysis_audio.ndim == 2 else analysis_audio)
    features, durations = [], []

    for start in range(0, len(mono), clip_samples):
        clip = mono[start:start + clip_samples]

        if len(clip) < 1024 or np.max(np.abs(clip)) <= 1e-7:
            continue

        features.append(extract_features(clip, SAMPLE_RATE))
        durations.append(len(clip))

    if not features:
        raise ValueError("No usable audio for feature extraction.")

    predictions = model.predict(np.asarray(features))
    return np.clip(np.average(predictions, axis=0, weights=durations), -12, 12)


def main():
    parser = argparse.ArgumentParser(
        description="Estimate and undo a 10-band graphic EQ."
    )
    parser.add_argument("input", type=Path, help="Equalized WAV file")
    parser.add_argument("--reference", type=Path, help="Original WAV file")
    parser.add_argument("--output", type=Path, default=Path("restored.wav"))
    parser.add_argument("--ignore-overall-gain", action="store_true",
                        help="Reference only: correct relative tone, not overall loudness")
    parser.add_argument("--parametric", action="store_true",
                        help="Approximate the correction with five peaking filters")
    args = parser.parse_args()

    try:
        if args.ignore_overall_gain and not args.reference:
            raise ValueError("--ignore-overall-gain requires --reference.")
        if args.output.resolve() == args.input.resolve():
            raise ValueError("Output must not overwrite the input.")

        modified, sr = load_audio(args.input)

        if args.reference:
            if args.output.resolve() == args.reference.resolve():
                raise ValueError("Output must not overwrite the reference.")

            clean, ref_sr = load_audio(args.reference)
            original = resample_audio(clean, ref_sr)
            equalized = resample_audio(modified, sr)

            mismatch = abs(len(original) - len(equalized))
            if mismatch > round(.05 * SAMPLE_RATE):
                raise ValueError("Reference and input differ by more than 50 ms.")
            if mismatch:
                length = min(len(original), len(equalized))
                original, equalized = original[:length], equalized[:length]
                print("Trimmed a small length difference for spectral analysis.")
            gains, offset = estimate_reference(
                original, equalized, SAMPLE_RATE, args.ignore_overall_gain, True)
            if abs(offset) > 1 and not args.ignore_overall_gain:
                print("Possible overall gain difference; use --ignore-overall-gain "
                      "if the clip was volume-normalized.")
            if args.ignore_overall_gain:
                print(f"Removed median estimated offset: {offset:+.2f} dB.")
            mode = "Reference-based matching"
        else:
            gains = predict_gains(modified, sr)
            mode = "No-reference ML matching"

        # Apply the opposite gains to undo the estimated EQ.
        if args.parametric:
            filters, mae, rmse = fit_parametric(-gains, sr)
            print("Filter | Frequency (Hz) | Gain (dB) | Q")
            for i, (f, gain, q) in enumerate(filters, 1):
                print(f"{i:6d} | {f:14.2f} | {gain:+9.2f} | {q:.2f}")
            print(f"Correction curve fit: MAE {mae:.3f}, RMSE {rmse:.3f} dB")
            restored = apply_parametric(modified, sr, filters)
        else:
            restored = apply_eq(modified, sr, -gains)

        # PCM audio must stay within its valid amplitude range.
        peak = np.max(np.abs(restored))
        if peak > 0.999:
            restored *= 0.999 / peak
            print("Output volume reduced to avoid clipping.")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        sf.write(args.output, restored, sr, subtype="PCM_24")

        print("\nMode:", mode)
        print("Frequency (Hz) | Estimated EQ (dB) | Correction (dB)")
        for frequency, gain in zip(BAND_FREQUENCIES, gains):
            print(f"{frequency:14g} | {gain:+17.2f} | {-gain:+15.2f}")

        print("\nRestored audio saved to:", args.output)

    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
