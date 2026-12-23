import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from equalizer import BAND_FREQUENCIES, eq_curve
from features import extract_features, SAMPLE_RATE
from reference_match import estimate_reference
from parametric import fit_parametric, response_db, apply_parametric


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data/processed"
MODEL_PATH = BASE_DIR / "models/eq_model.joblib"
PLOT_DIR = BASE_DIR / "plots"


def extra_evaluation(predicted, model):
    # Fixed 50 held-out ML corrections; measure filter approximation, not prediction.
    frequencies = np.geomspace(20, 20000, 256)
    results = []
    for index in np.linspace(0, len(predicted) - 1, 50, dtype=int):
        correction = -predicted[index]
        filters, mae, rmse = fit_parametric(correction)
        results.append([mae, rmse])
        if len(results) == 1:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.semilogx(frequencies, eq_curve(frequencies, correction), label="10-band correction")
            ax.semilogx(frequencies, response_db(filters, frequencies, SAMPLE_RATE),
                        label="Five peaking filters", linestyle="--")
            ax.set(xlabel="Frequency (Hz)", ylabel="Correction (dB)",
                   title=f"Parametric approximation — MAE {mae:.2f} dB")
            ax.grid(alpha=.25)
            ax.legend()
            fig.tight_layout()
            fig.savefig(PLOT_DIR / "parametric_fit_example.png", dpi=160)
            plt.close(fig)
    mean_mae, mean_rmse = np.mean(results, axis=0)
    summary = {"parametric_curves": len(results),
               "parametric_mean_mae_db": float(mean_mae),
               "parametric_mean_rmse_db": float(mean_rmse)}
    print(f"Parametric approximation: {mean_mae:.4f} dB MAE, {mean_rmse:.4f} dB RMSE")

    # A different EQ design: actual cascaded peaking biquads on held-out tracks.
    # Compare the inferred graphic bands with the nominal biquad controls.
    import soundfile as sf
    tracks = sorted((BASE_DIR / "data/raw/test").glob("*.wav"))
    if len(tracks) != 10:
        print("Biquad stress test skipped: restore all 10 raw test tracks.")
        return summary
    rng = np.random.default_rng(2026)
    estimates, references, targets = [], [], []
    for track in tracks:
        clean, sr = sf.read(track, dtype="float64")
        if sr != SAMPLE_RATE:
            raise ValueError("Unexpected stress-test sample rate.")
        for i in range(5):
            clip = clean[i * 3 * sr:(i + 1) * 3 * sr]
            gains = rng.uniform(-12, 12, 10)
            filters = np.column_stack((BAND_FREQUENCIES, gains, np.full(10, 1.41)))
            modified = apply_parametric(clip, sr, filters)
            estimates.append(np.clip(model.predict(extract_features(modified, sr)[None])[0], -12, 12))
            references.append(estimate_reference(clip, modified, sr))
            targets.append(gains)
    targets = np.asarray(targets)
    ml_mae = float(np.mean(np.abs(targets - estimates)))
    ref_mae = float(np.mean(np.abs(targets - references)))
    summary.update(biquad_trials=len(targets), biquad_ml_mae_db=ml_mae,
                   biquad_reference_mae_db=ref_mae)
    print(f"Biquad stress test (nominal gains): ML MAE {ml_mae:.4f}, reference {ref_mae:.4f} dB")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate 500 held-out EQ examples.")
    parser.add_argument("--extras", action="store_true", help="Parametric fit and biquad stress test")
    args = parser.parse_args()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    with np.load(DATA_DIR / "test.npz") as test:
        X_test = test["X"]
        y_test = test["y"]
        reference = test["reference_predictions"]
        track_ids = test["track_ids"]
        artist_ids = test["artist_ids"]
        offsets = test["start_seconds"]

    with np.load(DATA_DIR / "train.npz") as train:
        if np.intersect1d(train["track_ids"], track_ids).size:
            raise ValueError("Training and testing share source tracks.")
        if np.intersect1d(train["artist_ids"], artist_ids).size:
            raise ValueError("Training and testing share artists.")

    if X_test.shape != (500, 64) or y_test.shape != (500, 10):
        raise ValueError("Expected 500 held-out examples.")
    if reference.shape != y_test.shape:
        raise ValueError("Reference predictions have the wrong dimensions.")

    model = joblib.load(MODEL_PATH)

    predicted = np.clip(model.predict(X_test), -12, 12)
    baseline = np.zeros_like(y_test)

    baseline_mae = np.mean(np.abs(y_test - baseline), axis=0)
    model_mae = np.mean(np.abs(y_test - predicted), axis=0)
    reference_mae = np.mean(np.abs(y_test - reference), axis=0)

    results = pd.DataFrame({
        "frequency_hz": BAND_FREQUENCIES,
        "zero_baseline_mae_db": baseline_mae,
        "model_mae_db": model_mae,
        "reference_mae_db": reference_mae
    })

    results.to_csv(BASE_DIR / "evaluation.csv", index=False)

    print("\nPER-BAND TEST MAE (dB)")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nOverall zero baseline MAE:", f"{baseline_mae.mean():.4f} dB")
    print("Overall model MAE:", f"{model_mae.mean():.4f} dB")
    print("Overall reference MAE:", f"{reference_mae.mean():.4f} dB")
    improvement = 100 * (1 - model_mae.mean() / baseline_mae.mean())
    print(f"Model improvement over zero baseline: {improvement:.2f}%")

    worst = np.argsort(model_mae)[-3:][::-1]

    print("\nWorst predicted frequency bands:")
    for index in worst:
        print(f"{BAND_FREQUENCIES[index]:g} Hz: {model_mae[index]:.4f} dB")

    # Compare the per-band errors of all three methods.
    x = np.arange(10)
    width = 0.26

    fig, ax = plt.subplots(figsize=(12, 5))
    bars1 = ax.bar(x - width, baseline_mae, width, label="Zero baseline")
    bars2 = ax.bar(x, model_mae, width, label="ML model")
    bars3 = ax.bar(x + width, reference_mae, width, label="Reference")
    for bars in (bars1, bars2, bars3):
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    ax.set_ylim(0, 1.17 * max(baseline_mae.max(), model_mae.max(), reference_mae.max()))
    ax.set_xticks(x, [f"{f:g}" for f in BAND_FREQUENCIES])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean absolute error (dB)")
    ax.set_title("Per-band error on 500 held-out examples")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "per_band_mae.png", dpi=160)
    plt.close(fig)

    # Three fixed examples from different positions in the test dataset.
    frequencies = np.geomspace(BAND_FREQUENCIES[0],
                               BAND_FREQUENCIES[-1], 512)

    for number, index in enumerate([0, 250, 499], start=1):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.semilogx(frequencies, eq_curve(frequencies, y_test[index]),
                    label="True EQ", linewidth=2)
        ax.semilogx(frequencies, eq_curve(frequencies, predicted[index]),
                    label="Predicted EQ (ML)", linewidth=2)
        ax.semilogx(frequencies, eq_curve(frequencies, reference[index]),
                    label="Reference estimate", linestyle="--")
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_xticks(BAND_FREQUENCIES,
                      [f"{f:g}" for f in BAND_FREQUENCIES])
        ax.set_ylim(-13, 13)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("EQ gain (dB)")
        ax.set_title(f"Test example {index + 1} — track {track_ids[index]}, "
                     f"{offsets[index]} s")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(PLOT_DIR / f"eq_example_{number}.png", dpi=160)
        plt.close(fig)

    summary = dict(test_examples=len(y_test), baseline_mae_db=float(baseline_mae.mean()),
                   model_mae_db=float(model_mae.mean()), reference_mae_db=float(reference_mae.mean()),
                   worst_bands=[{"frequency_hz": float(BAND_FREQUENCIES[i]),
                                 "mae_db": float(model_mae[i])} for i in worst])
    if args.extras:
        summary.update(extra_evaluation(predicted, model))
    (BASE_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nEvaluation saved to evaluation.csv")
    print("Graphs saved in plots/")


if __name__ == "__main__":
    main()
