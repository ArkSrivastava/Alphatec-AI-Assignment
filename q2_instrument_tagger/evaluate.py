"""Evaluate untouched test clips and save honest masked metrics."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from config import BASE_DIR, DATA_DIR, MODEL_DIR, PLOT_DIR, MANIFEST, INSTRUMENTS
from prepare_data import verify_split
from scoring import clip_probabilities


def metrics(y, scores, thresholds):
    rows = []
    for j, name in enumerate(INSTRUMENTS):
        known = np.isfinite(y[:, j])
        actual = y[known, j].astype(int)
        prob = scores[known, j]
        pos = int(actual.sum())
        neg = len(actual) - pos
        if pos and neg:
            p, r, f, _ = precision_recall_fscore_support(
                actual, prob >= thresholds[name], average="binary", zero_division=0)
            ap = average_precision_score(actual, prob)
        else:
            p = r = f = ap = np.nan
        rows.append(dict(instrument=name, precision=p, recall=r, f1=f,
                         threshold=thresholds[name], n_pos_test=pos,
                         n_neg_test=neg, avg_precision=ap))
    df = pd.DataFrame(rows)
    macro = dict(instrument="MACRO_AVG")
    for key in ("precision", "recall", "f1", "avg_precision"):
        macro[key] = df[key].mean()
    return pd.concat([df, pd.DataFrame([macro])], ignore_index=True)


def check_integrity(manifest, data, artifact):
    verify_split(manifest)
    for split, key, group_key in (("train", "train_ids", "train_groups"),
                                  ("val", "val_ids", "val_groups")):
        part = manifest[manifest.split == split]
        if set(part.clip_id) != set(artifact[key]):
            raise ValueError(f"{split} IDs do not match trained artifact.")
        if set(part.group_id) != set(artifact[group_key]):
            raise ValueError(f"{split} groups do not match trained artifact.")
    test = manifest[manifest.split == "test"]
    if set(test.clip_id) != set(data["clip_ids"]):
        raise ValueError("Test embeddings do not exactly match the manifest.")
    if len(test) != len(data["clip_ids"]):
        raise ValueError("Duplicate or missing test embeddings.")
    lookup = test.set_index("clip_id").loc[data["clip_ids"]]
    if not np.array_equal(lookup.group_id.to_numpy(), data["groups"]):
        raise ValueError("Test groups do not match the manifest.")
    if not np.array_equal(lookup.source.to_numpy(), data["sources"]):
        raise ValueError("Test sources do not match the manifest.")
    if not np.allclose(lookup[INSTRUMENTS].to_numpy(float), data["y"], equal_nan=True):
        raise ValueError("Test labels do not match the manifest.")
    if set(data["groups"]) & (set(artifact["train_groups"]) | set(artifact["val_groups"])):
        raise ValueError("Test group leakage.")


def confusion_matrix(y, scores, thresholds):
    """Directional FP co-occurrence, not a multiclass confusion matrix."""
    n = len(INSTRUMENTS)
    matrix = np.zeros((n, n), dtype=int)
    opportunities = np.zeros((n, n), dtype=int)
    predicted = scores >= np.array([thresholds[name] for name in INSTRUMENTS])
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            eligible = (y[:, a] == 1) & (y[:, b] == 0)
            opportunities[a, b] = eligible.sum()
            matrix[a, b] = (eligible & predicted[:, b]).sum()
    return matrix, opportunities


def save_plots(results, matrix):
    PLOT_DIR.mkdir(exist_ok=True)
    ax = results.iloc[:-1].set_index("instrument")[["precision", "recall", "f1"]].plot(
        kind="bar", figsize=(11, 5), color=["#3478ad", "#e09b35", "#318c72"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Held-out clip-level instrument metrics")
    plt.xticks(rotation=28, ha="right")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "pr_f1_per_instrument.png", dpi=150)
    plt.close()
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(INSTRUMENTS)), INSTRUMENTS, rotation=45, ha="right")
    ax.set_yticks(range(len(INSTRUMENTS)), INSTRUMENTS)
    ax.set_xlabel("False-positive predicted instrument")
    ax.set_ylabel("Actually tagged present instrument")
    for i in range(len(INSTRUMENTS)):
        for j in range(len(INSTRUMENTS)):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    fig.colorbar(im, ax=ax, label="Count")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "confusion_cooccurrence.png", dpi=150)
    plt.close(fig)


def main():
    artifact = joblib.load(MODEL_DIR / "classifiers.joblib")
    thresholds = json.loads((MODEL_DIR / "thresholds.json").read_text())
    with np.load(DATA_DIR / "embeddings_eval.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    if list(data["label_names"]) != INSTRUMENTS or artifact["label_names"] != INSTRUMENTS:
        raise ValueError("Instrument order mismatch.")
    test_mask = data["split"] == "test"
    data = {key: value[test_mask] if key != "label_names" else value
            for key, value in data.items()}
    manifest = pd.read_csv(MANIFEST)
    check_integrity(manifest, data, artifact)
    scores = np.column_stack([
        clip_probabilities(artifact["models"][name], data["frames"], data["lengths"])
        for name in INSTRUMENTS
    ])
    results = metrics(data["y"], scores, thresholds)
    if results.iloc[:-1].f1.isna().any():
        raise ValueError("Missing positive/negative test labels for a class.")
    results.to_csv(BASE_DIR / "evaluation.csv", index=False, float_format="%.6f")
    per_source = []
    for source in np.unique(data["sources"]):
        mask = data["sources"] == source
        report = metrics(data["y"][mask], scores[mask], thresholds)
        report.insert(0, "source", source)
        per_source.append(report)
    pd.concat(per_source).to_csv(BASE_DIR / "evaluation_by_source.csv", index=False)
    matrix, opportunities = confusion_matrix(data["y"], scores, thresholds)
    save_plots(results, matrix)
    a, b = np.unravel_index(np.argmax(matrix), matrix.shape)
    summary = {"test_clips": int(len(scores)), "macro_f1": float(results.iloc[-1].f1),
               "macro_precision": float(results.iloc[-1].precision),
               "macro_recall": float(results.iloc[-1].recall),
               "source_counts": {s: int((data["sources"] == s).sum())
                                 for s in np.unique(data["sources"])},
               "top_false_positive_pair": [INSTRUMENTS[a], INSTRUMENTS[b]] if matrix.max() else [],
               "pair_count": int(matrix[a, b]), "pair_opportunities": int(opportunities[a, b]),
               "guitar_acoustic_to_electric": int(matrix[3, 4]),
               "guitar_electric_to_acoustic": int(matrix[4, 3]),
               "guitar_acoustic_to_electric_opportunities": int(opportunities[3, 4]),
               "guitar_electric_to_acoustic_opportunities": int(opportunities[4, 3])}
    (BASE_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2))
    print(results.to_string(index=False))
    print("\nHeld-out clips:", len(scores), "| macro-F1:", summary["macro_f1"])
    print("Highest directional FP pair:", summary["top_false_positive_pair"],
          "count:", summary["pair_count"])
    print("Note: unknown labels were excluded. Source-specific undefined metrics are blank.")


if __name__ == "__main__":
    main()
