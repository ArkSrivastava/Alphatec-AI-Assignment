
import io
import math
import random
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import soundfile as sf
from scipy.signal import resample_poly


# Configuration
BASE_URL = (
    "https://huggingface.co/datasets/"
    "gclef-cmu/freetzan/resolve/main/"
)

SAMPLE_RATE = 44100
DURATION = 30
TRAIN_COUNT = 50
TEST_COUNT = 10
RANDOM_SEED = 42

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data/raw"
MANIFEST_FILE = BASE_DIR / "data/source_manifest.csv"

session = requests.Session()
random.seed(RANDOM_SEED)


# Download dataset metadata
def load_metadata():

    print("Downloading dataset metadata...")

    response = session.get(
        BASE_URL + "metadata.csv",
        timeout=60
    )

    response.raise_for_status()

    metadata = pd.read_csv(
        io.BytesIO(response.content)
    )

    print("Total available tracks:", len(metadata))

    # Select tracks that permit commercial use
    # and modifications
    eligible = metadata[
        (metadata["commercial_ok"].astype(str)
         .str.lower() == "true")
        &
        (metadata["derivatives_ok"].astype(str)
         .str.lower() == "true")
    ]

    print("Eligible licensed tracks:", len(eligible))

    return eligible.to_dict("records")


# Download and prepare an audio recording
def download_track(track, split):

    url = BASE_URL + quote(
        str(track["path"]), safe="/"
    )

    response = session.get(url, timeout=60)
    response.raise_for_status()

    audio, original_sr = sf.read(
        io.BytesIO(response.content),
        dtype="float32",
        always_2d=True
    )

    # Reject audio with insufficient native bandwidth
    if original_sr < 40000:
        raise ValueError(
            f"Sample rate too low: {original_sr}"
        )

    # Convert stereo audio to mono
    audio = audio.mean(axis=1)

    # Resample if required
    if original_sr != SAMPLE_RATE:

        divisor = math.gcd(
            original_sr, SAMPLE_RATE
        )

        audio = resample_poly(
            audio,
            SAMPLE_RATE // divisor,
            original_sr // divisor
        )

    required_samples = SAMPLE_RATE * DURATION

    # Allow a small MP3 decoding duration difference
    if len(audio) < required_samples - 2205:
        raise ValueError("Audio is shorter than 30 seconds")

    if len(audio) < required_samples:

        audio = np.pad(
            audio,
            (0, required_samples - len(audio))
        )

    audio = audio[:required_samples]

    # Check for invalid or silent audio
    if not np.all(np.isfinite(audio)):
        raise ValueError("Invalid audio samples")

    peak = np.max(np.abs(audio))

    if peak < 0.001:
        raise ValueError("Audio is nearly silent")

    # Prevent clipping during WAV conversion
    if peak > 0.99:
        audio = audio * (0.99 / peak)

    track_id = int(track["track_id"])

    output_dir = DATA_DIR / split
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{track_id}.wav"

    sf.write(
        output_path,
        audio,
        SAMPLE_RATE,
        subtype="PCM_16"
    )

    return {
        "track_id": track_id,
        "split": split,
        "original_split": track["split"],
        "genre": track["genre"],
        "title": track["track_title"],
        "artist": track["artist_name"],
        "artist_id": track["artist_id"],
        "license": track["license"],
        "license_url": track["license_url"],
        "source_url": track["track_url"],
        "download_url": url,
        "original_sample_rate": original_sr,
        "sample_rate": SAMPLE_RATE,
        "duration": DURATION,
        "file_path": str(output_path.relative_to(BASE_DIR))
    }


# Collect recordings for one dataset split
def collect_tracks(tracks, split, count,
                   excluded_artists, excluded_names):

    records = []

    print(f"\nCollecting {split} recordings...")

    for track in tracks:

        if len(records) >= count:
            break

        artist_id = track["artist_id"]

        artist_name = str(
            track["artist_name"]
        ).strip().casefold()

        # Prevent artist leakage between splits
        if artist_id in excluded_artists:
            continue

        if artist_name in excluded_names:
            continue

        try:

            record = download_track(track, split)
            records.append(record)

            print(
                f"[{len(records)}/{count}] "
                f"{record['genre']} - "
                f"{record['title']}"
            )

        except (
            requests.RequestException,
            ValueError,
            RuntimeError
        ) as error:

            print(
                f"Skipping track "
                f"{track['track_id']}: {error}"
            )

    return records


def main():

    tracks = load_metadata()

    if len(tracks) < TRAIN_COUNT + TEST_COUNT:
        raise RuntimeError(
            "Not enough tracks with suitable licenses."
        )

    # Reproducible random selection
    random.shuffle(tracks)

    # Select test recordings first
    test_records = collect_tracks(
        tracks,
        "test",
        TEST_COUNT,
        set(),
        set()
    )

    test_artists = {
        record["artist_id"]
        for record in test_records
    }

    test_names = {
        str(record["artist"]).strip().casefold()
        for record in test_records
    }

    # Exclude all test artists from training
    train_records = collect_tracks(
        tracks,
        "train",
        TRAIN_COUNT,
        test_artists,
        test_names
    )

    # Save source information and attribution
    records = train_records + test_records

    manifest = pd.DataFrame(records)

    MANIFEST_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest.to_csv(
        MANIFEST_FILE,
        index=False
    )

    print("\n" + "=" * 50)
    print("DATA COLLECTION SUMMARY")
    print("=" * 50)

    print("Training tracks:", len(train_records))
    print("Testing tracks:", len(test_records))
    print("Total tracks:", len(records))

    print(
        "Total audio duration:",
        len(records) * DURATION / 60,
        "minutes"
    )

    print("Sample rate:", SAMPLE_RATE, "Hz")

    print("Metadata saved to:", MANIFEST_FILE)

    if (
        len(train_records) != TRAIN_COUNT
        or len(test_records) != TEST_COUNT
    ):
        raise RuntimeError(
            "Could not collect the required number "
            "of recordings. Check the skipped tracks."
        )

    print("\nDataset collected successfully!")


if __name__ == "__main__":
    main()
