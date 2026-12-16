import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


BASE_DIR = Path(__file__).resolve().parent

TRAIN_FILE = BASE_DIR / "data/processed/train.npz"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "eq_model.joblib"

RANDOM_STATE = 42


def main():

    start_time = time.perf_counter()

    with np.load(TRAIN_FILE) as data:
        X = data["X"]
        y = data["y"]
        groups = data["artist_ids"]

    print("Features:", X.shape)
    print("Target gains:", y.shape)

    if X.shape != (len(y), 64) or y.shape != (len(X), 10):
        raise ValueError("Expected 64 features and 10 target gains.")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    train_idx, val_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    print("Training examples:", len(X_train))
    print("Validation examples:", len(X_val))

    print(
        "Zero baseline MAE:",
        round(mean_absolute_error(
            y_val, np.zeros_like(y_val)
        ), 4),
        "dB"
    )

    models = {
        "Ridge Regression": make_pipeline(
            StandardScaler(),
            Ridge(alpha=10.0)
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=80,
            max_depth=16,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=2
        ),

        "MLP Regressor": make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                alpha=0.1,
                max_iter=300,
                random_state=RANDOM_STATE,
                batch_size=64
            )
        )
    }

    best_name = None
    best_mae = float("inf")

    with threadpool_limits(limits=1):

        for name, model in models.items():

            print("\nTraining", name, "...")

            model.fit(X_train, y_train)

            predictions = np.clip(
                model.predict(X_val),
                -12,
                12
            )

            mae = mean_absolute_error(y_val, predictions)

            print(f"Validation MAE: {mae:.4f} dB")

            if mae < best_mae:
                best_name = name
                best_mae = mae

        print("\nTraining selected model on all examples...")

        best_model = clone(models[best_name])
        best_model.fit(X, y)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    elapsed = time.perf_counter() - start_time

    print("\nTraining completed!")
    print("Best model:", best_name)
    print(f"Best validation MAE: {best_mae:.4f} dB")
    print(f"Total training time: {elapsed:.2f} seconds")
    print("Model saved to:", MODEL_PATH)


if __name__ == "__main__":
    main()