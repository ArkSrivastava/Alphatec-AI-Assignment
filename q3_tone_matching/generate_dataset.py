from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf

from equalizer import apply_eq
from features import extract_features, SAMPLE_RATE
from reference_match import estimate_reference

BASE_DIR = Path(__file__).resolve().parent
MANIFEST = BASE_DIR / 'data/source_manifest.csv'
OUTPUT = BASE_DIR / 'data/processed'
CLIP_SECONDS = 3
SEED = 42


def validate_manifest(manifest):
    if manifest['track_id'].duplicated().any():
        raise ValueError('Duplicate source tracks in the manifest.')
    train = manifest[manifest['split'] == 'train']
    test = manifest[manifest['split'] == 'test']
    if len(train) != 50 or len(test) != 10 or len(manifest) != 60:
        raise ValueError('Expected exactly 50 training and 10 testing tracks.')
    for column in ['artist_id', 'artist']:
        a = set(train[column].astype(str).str.strip().str.casefold())
        b = set(test[column].astype(str).str.strip().str.casefold())
        if a & b:
            raise ValueError(f'Source leakage: overlapping {column} in train and test.')
    return train, test


def generate_split(records, split, variations, seed):
    rng = np.random.default_rng(seed)
    features, labels, track_ids, artist_ids = [], [], [], []
    offsets, reference_predictions = [], []
    clip_samples = CLIP_SECONDS * SAMPLE_RATE

    for i, (_, row) in enumerate(records.iterrows(), 1):
        audio, sr = sf.read(BASE_DIR / row['file_path'], dtype='float64')
        if sr != SAMPLE_RATE or audio.ndim != 1 or len(audio) != 30 * sr:
            raise ValueError(f"Unexpected audio format: {row['file_path']}")
        if not np.all(np.isfinite(audio)):
            raise ValueError(f"Invalid audio: {row['file_path']}")

        for start in range(0, len(audio), clip_samples):
            clean = audio[start:start + clip_samples]
            if np.max(np.abs(clean)) <= 1e-7:
                raise ValueError(f"Silent clip at {start / sr}s in {row['file_path']}")

            for _ in range(variations):
                gains = rng.uniform(-12, 12, size=10)
                # Keep floating-point audio in memory; do not clip or
                # independently normalize the modified signal.
                modified = apply_eq(clean, sr, gains)
                features.append(extract_features(modified, sr))
                labels.append(gains)
                track_ids.append(str(row['track_id']))
                artist_ids.append(str(row['artist_id']))
                offsets.append(start // sr)

                # Reference predictions are only needed for final testing.
                if split == 'test':
                    reference_predictions.append(
                        estimate_reference(clean, modified, sr)
                    )

        print(f'[{split}] Track {i}/{len(records)} | {len(labels)} examples', flush=True)

    arrays = dict(
        X=np.asarray(features, dtype=np.float32),
        y=np.asarray(labels, dtype=np.float32),
        track_ids=np.asarray(track_ids),
        artist_ids=np.asarray(artist_ids),
        start_seconds=np.asarray(offsets),
    )
    if split == 'test':
        arrays['reference_predictions'] = np.asarray(reference_predictions, dtype=np.float32)
    assert len(arrays['X']) == len(records) * 10 * variations
    assert np.all(np.isfinite(arrays['X']))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f'{split}.npz'
    np.savez_compressed(path, **arrays)
    print(f'Saved {path}: X={arrays["X"].shape}, y={arrays["y"].shape}')


def main():
    manifest = pd.read_csv(MANIFEST)
    train, test = validate_manifest(manifest)
    print('Manifest verified: no shared tracks or artist IDs/names.')
    generate_split(train, 'train', 6, SEED)
    generate_split(test, 'test', 5, SEED + 1)
    print('Dataset generation complete: 3000 training and 500 test examples.')


if __name__ == '__main__':
    main()
