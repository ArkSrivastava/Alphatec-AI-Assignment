import argparse
import os
import sys
import time
from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np

from config import (BASE_DIR, DATA_DIR, PROCESSED_DIR, MANIFEST, MODEL_DIR,
                    SAMPLE_RATE, EMBEDDING_SIZE, MODEL_URL, INSTRUMENTS)


@lru_cache(maxsize=1)
def load_model():
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TFHUB_CACHE_DIR", str(MODEL_DIR / "yamnet_cache"))
    import tensorflow_hub as hub
    print("Loading frozen YAMNet...", file=sys.stderr)
    return hub.load(MODEL_URL)


def load_audio(path):
    import soundfile as sf
    from scipy.signal import resample_poly
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Empty or invalid audio.")
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        divisor = gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, rate // divisor)
    audio = np.clip(audio, -1, 1).astype(np.float32)
    if np.max(np.abs(audio)) < 1e-6:
        raise ValueError("Silent audio.")
    return audio


def one_second_windows(audio):
    """Round duration to nearest second, zero-pad a final >=0.5 s slice."""
    total = (len(audio) + SAMPLE_RATE // 2) // SAMPLE_RATE
    if total < 1:
        raise ValueError("Audio shorter than half a second.")
    padded = np.zeros(total * SAMPLE_RATE, dtype=np.float32)
    n = min(len(audio), len(padded))
    padded[:n] = audio[:n]
    return padded.reshape(total, SAMPLE_RATE)


def extract_seconds(audio, model=None):
    if model is None:
        model = load_model()
    features = []
    for window in one_second_windows(audio):
        _, embeddings, _ = model(window)
        features.append(np.asarray(embeddings).mean(axis=0))
    result = np.asarray(features, dtype=np.float32)
    if result.shape != (len(features), EMBEDDING_SIZE) or not np.isfinite(result).all():
        raise ValueError("Invalid YAMNet embeddings.")
    # Use the same precision in cached features and CLI inference.
    return result.astype(np.float16).astype(np.float32)


def save_split(path, rows, frames):
    lengths = np.array([len(x) for x in frames], dtype=np.int32)
    padded = np.zeros((len(frames), max(lengths), EMBEDDING_SIZE), dtype=np.float16)
    for i, values in enumerate(frames):
        padded[i, :len(values)] = values
    np.savez_compressed(
        path, X=np.stack([v.mean(axis=0) for v in frames]).astype(np.float32),
        frames=padded, lengths=lengths,
        y=rows[INSTRUMENTS].to_numpy(dtype=np.float32),
        clip_ids=rows.clip_id.to_numpy(dtype=str),
        groups=rows.group_id.to_numpy(dtype=str),
        sources=rows.source.to_numpy(dtype=str),
        split=rows.split.to_numpy(dtype=str),
        label_names=np.array(INSTRUMENTS),
    )


def main():
    import pandas as pd
    from prepare_data import verify_split
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="Pilot only; no final split files written.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    df = pd.read_csv(MANIFEST)
    verify_split(df)
    if args.limit:
        df = df.head(args.limit)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cache = PROCESSED_DIR / "yamnet_1s_v2_cache"
    cache.mkdir(exist_ok=True)
    start = time.perf_counter()
    features = []
    # Fail explicitly rather than silently removing test examples.
    for i, item in enumerate(df.itertuples(index=False), 1):
        path = BASE_DIR / item.file_path
        cache_file = cache / (item.clip_id + ".npy")
        if cache_file.exists():
            frames = np.load(cache_file, allow_pickle=False)
            if frames.ndim != 2 or frames.shape[1] != EMBEDDING_SIZE or not np.isfinite(frames).all():
                raise ValueError(f"Invalid cache: {cache_file}. Delete it and rerun.")
        else:
            frames = extract_seconds(load_audio(path))
            np.save(cache_file, frames)
        features.append(frames)
        print(f"[{i}/{len(df)}] {item.clip_id}: {frames.shape}")
    if args.limit:
        save_split(PROCESSED_DIR / "features_pilot_v2.npz", df, features)
    else:
        for name in ("train", "val", "test"):
            indices = np.flatnonzero(df.split.to_numpy() == name)
            save_split(PROCESSED_DIR / f"embeddings_{name}.npz",
                       df.iloc[indices], [features[i] for i in indices])
        indices = np.flatnonzero(df.split.to_numpy() != "train")
        save_split(DATA_DIR / "embeddings_eval.npz", df.iloc[indices],
                   [features[i] for i in indices])
    print(f"Extracted {len(df)} clips in {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
