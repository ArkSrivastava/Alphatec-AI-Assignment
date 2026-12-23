"""Shared clip confidence and timeline rules, used during training and tagging."""
import numpy as np


def probability(model, features):
    return model.predict_proba(np.asarray(features, dtype=np.float32))[:, 1]


def top3(scores):
    scores = np.asarray(scores, dtype=float)
    if not len(scores):
        raise ValueError("No valid seconds.")
    return float(np.sort(scores)[-3:].mean())


def clip_probabilities(model, frames, lengths):
    # Predict all valid frames together to avoid many small sklearn calls.
    mask = np.arange(frames.shape[1])[None, :] < lengths[:, None]
    scores = probability(model, frames[mask])
    result = []
    offset = 0
    for length in lengths:
        result.append(top3(scores[offset:offset + length]))
        offset += length
    return np.asarray(result)


def smooth_activity(active):
    active = np.asarray(active, dtype=bool)
    if len(active) < 3:
        return active.copy()
    # Edge replication preserves activity at the clip boundaries.
    padded = np.pad(active.astype(int), (1, 1), mode="edge")
    return padded[:-2] + padded[1:-1] + padded[2:] >= 2


def intervals(active):
    active = np.asarray(active, dtype=bool)
    changes = np.diff(np.r_[False, active, False].astype(int))
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))
