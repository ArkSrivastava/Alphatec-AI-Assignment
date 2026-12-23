"""Train eight masked binary classifiers; select and tune using validation only."""
import argparse
import json
import time

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from config import PROCESSED_DIR, MODEL_DIR, INSTRUMENTS, SEED
from scoring import clip_probabilities


def load_split(name):
    with np.load(PROCESSED_DIR / f"embeddings_{name}.npz", allow_pickle=False) as data:
        result = {key: data[key] for key in data.files}
    if list(result["label_names"]) != INSTRUMENTS:
        raise ValueError("Unexpected instrument order.")
    if set(result["split"]) != {name}:
        raise ValueError("Unexpected dataset split.")
    return result


def tune_threshold(y, scores):
    known = np.isfinite(y)
    y = y[known].astype(int)
    scores = scores[known]
    if len(np.unique(y)) < 2:
        raise ValueError("Need positive and negative validation labels.")
    best = None
    for threshold in np.round(np.arange(.10, .901, .02), 2):
        pred = scores >= threshold
        f1 = f1_score(y, pred, zero_division=0)
        precision = precision_score(y, pred, zero_division=0)
        key = (f1, precision, -abs(threshold - .5))
        if best is None or key > best[0]:
            best = (key, float(threshold))
    return best[1], float(best[0][0])


def fit_candidate(estimator, train, val, j):
    known = np.isfinite(train["y"][:, j])
    y = train["y"][known, j].astype(int)
    if len(np.unique(y)) < 2:
        raise ValueError(f"Insufficient known labels for {INSTRUMENTS[j]}")
    model = make_pipeline(StandardScaler(), estimator)
    model.fit(train["X"][known], y)
    scores = clip_probabilities(model, val["frames"], val["lengths"])
    threshold, score = tune_threshold(val["y"][:, j], scores)
    return model, threshold, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logistic-only", action="store_true",
                        help="Faster option: skip MLP comparison; report it honestly.")
    args = parser.parse_args()
    start = time.perf_counter()
    train = load_split("train")
    val = load_split("val")
    if set(train["groups"]) & set(val["groups"]):
        raise ValueError("Group leakage between training and validation.")
    if set(train["clip_ids"]) & set(val["clip_ids"]):
        raise ValueError("Clip leakage between training and validation.")
    candidates = {"logistic": []}
    if not args.logistic_only:
        candidates["mlp"] = []
    with threadpool_limits(limits=2):
        for j, name in enumerate(INSTRUMENTS):
            lr_options = []
            for c in (.01, .1, 1.0):
                model, threshold, score = fit_candidate(
                    LogisticRegression(C=c, class_weight="balanced", max_iter=1000,
                                       random_state=SEED), train, val, j)
                lr_options.append((model, threshold, score, c))
            selected = max(lr_options, key=lambda x: x[2])
            candidates["logistic"].append(selected)
            print(f"{name}: LR val F1 {selected[2]:.3f}, C={selected[3]}, threshold={selected[1]:.2f}")
            if not args.logistic_only:
                model, threshold, score = fit_candidate(
                    MLPClassifier(hidden_layer_sizes=(128,), alpha=1.0,
                                  max_iter=300, early_stopping=True,
                                  random_state=SEED), train, val, j)
                candidates["mlp"].append((model, threshold, score, None))
                print(f"  MLP val F1 {score:.3f}, threshold={threshold:.2f}")
    scores = {name: float(np.mean([entry[2] for entry in entries]))
              for name, entries in candidates.items()}
    winner = max(scores, key=scores.get)
    entries = candidates[winner]
    models = {name: entry[0] for name, entry in zip(INSTRUMENTS, entries)}
    thresholds = {name: entry[1] for name, entry in zip(INSTRUMENTS, entries)}
    MODEL_DIR.mkdir(exist_ok=True)
    elapsed = time.perf_counter() - start
    joblib.dump({"models": models, "label_names": INSTRUMENTS,
                 "architecture": winner, "train_ids": train["clip_ids"],
                 "val_ids": val["clip_ids"], "train_groups": train["groups"],
                 "val_groups": val["groups"]}, MODEL_DIR / "classifiers.joblib")
    (MODEL_DIR / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    summary = {"architecture": winner, "validation_macro_f1": scores,
               "training_seconds": elapsed, "train_clips": len(train["X"]),
               "val_clips": len(val["X"]), "thresholds": thresholds,
               "logistic_C": {name: entry[3] for name, entry in
                              zip(INSTRUMENTS, candidates["logistic"])}}
    (MODEL_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print("Validation macro-F1:", scores)
    print("Selected:", winner)
    print(f"Model comparison and training: {elapsed:.2f} seconds")
    print("No test features were loaded.")


if __name__ == "__main__":
    main()
