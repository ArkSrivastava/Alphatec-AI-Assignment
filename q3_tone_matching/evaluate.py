from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from equalizer import BAND_FREQUENCIES, eq_curve


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data/processed"
MODEL_PATH = BASE_DIR / "models/eq_model.joblib"
PLOT_DIR = BASE_DIR / "plots"


def main():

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

    print(results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    ))

    print("\nOverall zero baseline MAE:",
          f"{baseline_mae.mean():.4f} dB")

    print("Overall model MAE:",
          f"{model_mae.mean():.4f} dB")

    print("Overall reference MAE:",
          f"{reference_mae.mean():.4f} dB")

    improvement = 100 * (
        1 - model_mae.mean() / baseline_mae.mean()
    )

    print(f"Model improvement over zero baseline: {improvement:.2f}%")

    worst = np.argsort(model_mae)[-3:][::-1]

    print("\nWorst predicted frequency bands:")

    for index in worst:
        print(f"{BAND_FREQUENCIES[index]:g} Hz: {model_mae[index]:.4f} dB")

    # Plot per-band errors.

    x = np.arange(10)
    width = 0.26

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.bar(x - width, baseline_mae, width, label="Zero baseline")
    ax.bar(x, model_mae, width, label="ML model")
    ax.bar(x + width, reference_mae, width, label="Reference")

    ax.set_xticks(x, [f"{f:g}" for f in BAND_FREQUENCIES])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean absolute error (dB)")
    ax.set_title("Per-band error on 500 held-out examples")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "per_band_mae.png", dpi=160)
    plt.close(fig)

    # Plot three fixed test examples.

    frequencies = np.geomspace(
        BAND_FREQUENCIES[0],
        BAND_FREQUENCIES[-1],
        512
    )

    for number, index in enumerate([0, 250, 499], start=1):

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.semilogx(
            frequencies,
            eq_curve(frequencies, y_test[index]),
            label="True EQ",
            linewidth=2
        )

        ax.semilogx(
            frequencies,
            eq_curve(frequencies, predicted[index]),
            label="Predicted EQ (ML)",
            linewidth=2
        )

        ax.semilogx(
            frequencies,
            eq_curve(frequencies, reference[index]),
            label="Reference estimate",
            linestyle="--"
        )

        ax.axhline(0, color="gray", linewidth=0.8)

        ax.set_xticks(
            BAND_FREQUENCIES,
            [f"{f:g}" for f in BAND_FREQUENCIES]
        )

        ax.set_ylim(-13, 13)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("EQ gain (dB)")

        ax.set_title(
            f"Test example {index + 1} — "
            f"track {track_ids[index]}, "
            f"{offsets[index]} s"
        )

        ax.grid(alpha=0.25)
        ax.legend()

        fig.tight_layout()
        fig.savefig(
            PLOT_DIR / f"eq_example_{number}.png",
            dpi=160
        )

        plt.close(fig)

    print("\nEvaluation saved to evaluation.csv")
    print("Graphs saved in plots/")


if __name__ == "__main__":
    main()