"""Choose a lightweight EQ model using artist-grouped cross-validation."""
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from features import center_features, centered_with_differences

BASE_DIR = Path(__file__).resolve().parent
TRAIN_FILE = BASE_DIR / "data/processed/train.npz"
MODEL_DIR = BASE_DIR / "models"
SEED = 42


def pipeline(model, feature_mode):
    steps = []
    if feature_mode == "centered":
        steps.append(FunctionTransformer(center_features))
    elif feature_mode == "centered_diff":
        steps.append(FunctionTransformer(centered_with_differences))
    steps.extend([StandardScaler(), model])
    return make_pipeline(*steps)


def cv_score(model, X, y, folds):
    scores = []
    for train_idx, val_idx in folds:
        fitted = clone(model).fit(X[train_idx], y[train_idx])
        predictions = np.clip(fitted.predict(X[val_idx]), -12, 12)
        scores.append(mean_absolute_error(y[val_idx], predictions))
    return float(np.mean(scores)), float(np.std(scores))


def main():
    start = time.perf_counter()
    with np.load(TRAIN_FILE) as data:
        X, y, groups = data["X"], data["y"], data["artist_ids"]
    if X.shape != (len(y), 64) or y.shape != (len(X), 10):
        raise ValueError("Expected 64 raw features and 10 EQ gains.")

    folds = list(GroupKFold(n_splits=5).split(X, y, groups=groups))
    results = []

    def compare(name, feature_mode, model, **settings):
        mean, std = cv_score(model, X, y, folds)
        result = dict(model=name, features=feature_mode, mean_mae=mean,
                      std_mae=std, **settings)
        results.append(result)
        print(f"{name}, {feature_mode}, {settings}: {mean:.4f} +/- {std:.4f} dB",
              flush=True)
        return result, model

    with threadpool_limits(limits=1):
        ridge_results = []
        for feature_mode in ("raw", "centered", "centered_diff"):
            for alpha in (1., 10., 100., 500., 1000.):
                ridge_results.append(compare(
                    "Ridge", feature_mode, pipeline(Ridge(alpha=alpha), feature_mode),
                    alpha=alpha))

        # Raw features are a comparison, not a deployment candidate:
        # we want predictions to be robust to changes in recording volume.
        centered = min((r for r in ridge_results if r[0]["features"] == "centered"),
                       key=lambda r: r[0]["mean_mae"])
        diff = min((r for r in ridge_results if r[0]["features"] == "centered_diff"),
                   key=lambda r: r[0]["mean_mae"])
        # Prefer the simpler 64 features unless extra differences clearly help.
        ridge = diff if diff[0]["mean_mae"] + 0.02 < centered[0]["mean_mae"] else centered
        mode = ridge[0]["features"]
        candidates = [
            ridge,
            compare("Random Forest", mode, pipeline(RandomForestRegressor(
                n_estimators=80, max_depth=16, min_samples_leaf=2,
                random_state=SEED, n_jobs=2), mode)),
            compare("MLP", mode, pipeline(MLPRegressor(
                hidden_layer_sizes=(64, 32), alpha=0.1, max_iter=600,
                early_stopping=True, random_state=SEED, batch_size=64), mode)),
        ]
        winner, model = min(candidates, key=lambda r: r[0]["mean_mae"])
        final_model = clone(model).fit(X, y)

    elapsed = time.perf_counter() - start
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_DIR / "eq_model.joblib")
    summary = dict(selected=winner, validation=results, training_seconds=elapsed,
                   train_examples=len(X), artist_groups=len(np.unique(groups)),
                   folds=5, note="Raw features are the baseline; only centered features are deployed.")
    (MODEL_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSelected:", winner)
    print(f"Model comparison and training: {elapsed:.2f} seconds")
    print("No held-out test data used in selection.")


if __name__ == "__main__":
    main()
