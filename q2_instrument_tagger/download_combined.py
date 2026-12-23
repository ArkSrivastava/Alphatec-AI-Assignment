import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np

from config import RAW_DIR, SEED, INSTRUMENTS
from prepare_data import openmic_labels, IRMAS_CLASSES


OPENMIC_MIRROR = "kkoutini/openmic"

IRMAS_URL = (
    "https://zenodo.org/records/1290750/files/"
    "IRMAS-TrainingData.zip?download=1"
)

MAX_RETRIES = 4
RETRY_DELAY = 10
DOWNLOAD_TIMEOUT = 180


CLASS_MAP = {
    "accordion": 0,
    "banjo": 1,
    "bass": 2,
    "cello": 3,
    "clarinet": 4,
    "cymbals": 5,
    "drums": 6,
    "flute": 7,
    "guitar": 8,
    "mallet_percussion": 9,
    "mandolin": 10,
    "organ": 11,
    "piano": 12,
    "saxophone": 13,
    "synthesizer": 14,
    "trombone": 15,
    "trumpet": 16,
    "ukulele": 17,
    "violin": 18,
    "voice": 19
}


# --------------------------------------------------
# Download OpenMIC dataset
# --------------------------------------------------

def download_openmic():

    from datasets import load_dataset
    import pandas as pd

    root = RAW_DIR / "openmic"
    root.mkdir(parents=True, exist_ok=True)

    metadata = root / "openmic-2018-aggregated-labels.csv"

    known = set()
    counts = np.zeros(8, dtype=int)

    # Load information about previously downloaded clips
    if metadata.exists():

        df = pd.read_csv(
            metadata,
            dtype={"sample_key": str}
        )

        for key, group in df.groupby("sample_key"):

            audio_path = root / (key + ".mp3")

            if audio_path.exists() and audio_path.stat().st_size > 0:

                known.add(key)

                labels = dict(
                    zip(group.instrument, group.relevance)
                )

                counts += (
                    np.asarray(openmic_labels(labels)) == 1
                )

    print("\nPreviously downloaded OpenMIC clips:", len(known))

    # Avoid reconnecting if OpenMIC is already complete
    if len(known) >= 1200:

        print("OpenMIC dataset is already complete.")

        print(
            "Positive counts:",
            dict(zip(INSTRUMENTS, counts.tolist()))
        )

        return

    print("\nConnecting to OpenMIC dataset...")

    dataset = load_dataset(
        OPENMIC_MIRROR,
        split="train",
        streaming=True
    )

    stream = dataset.shuffle(
        seed=SEED,
        buffer_size=128
    )

    with metadata.open("a", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "sample_key",
                "instrument",
                "relevance"
            ]
        )

        if metadata.stat().st_size == 0:
            writer.writeheader()

        for scanned, item in enumerate(stream, 1):

            if len(known) >= 1200:
                break

            if scanned > 6500:
                break

            key = Path(str(item["filename"])).stem

            if key in known:
                continue

            if len(item["true"]) != 20 or len(item["mask"]) != 20:

                raise ValueError(
                    "Unexpected OpenMIC label format."
                )

            labels = {
                name: float(item["true"][index])
                for name, index in CLASS_MAP.items()
                if item["mask"][index]
            }

            y = np.asarray(openmic_labels(labels))

            if not np.isfinite(y).any():
                continue

            # Give preference to less common instruments
            wanted = (counts < 100) & (y == 1)

            target_classes = [0, 1, 2, 5, 6, 7]

            all_goals_met = all(
                counts[j] >= 100
                for j in target_classes
            )

            if (
                len(known) >= 650
                and not wanted.any()
                and not all_goals_met
            ):
                continue

            raw = item["mp3_bytes"]

            if not isinstance(
                raw,
                (bytes, bytearray, memoryview, list)
            ):

                raise TypeError(
                    "Unsupported OpenMIC audio format."
                )

            path = root / (key + ".mp3")

            # Write to a temporary file first
            temp_path = path.with_suffix(".tmp")

            temp_path.write_bytes(bytes(raw))

            temp_path.replace(path)

            for name, value in labels.items():

                writer.writerow({
                    "sample_key": key,
                    "instrument": name,
                    "relevance": value
                })

            file.flush()

            known.add(key)

            counts += y == 1

            if len(known) % 25 == 0:

                print(
                    "OpenMIC selected:",
                    len(known),
                    "| Scanned:",
                    scanned
                )

    if len(known) != 1200:

        raise RuntimeError(
            f"OpenMIC selection incomplete: {len(known)}/1200"
        )

    print("\nOpenMIC download completed successfully!")

    print(
        "Positive counts:",
        dict(zip(INSTRUMENTS, counts.tolist()))
    )


# --------------------------------------------------
# Connect to IRMAS remote ZIP with automatic retries
# --------------------------------------------------

def connect_irmas():

    import requests

    from remotezip import RemoteZip, RemoteIOError

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            print(
                f"Connecting to IRMAS server..."
                f" Attempt {attempt}/{MAX_RETRIES}"
            )

            # Check whether the server supports partial downloads
            with requests.get(
                IRMAS_URL,
                headers={"Range": "bytes=0-0"},
                stream=True,
                timeout=45
            ) as response:

                response.raise_for_status()

                if response.status_code != 206:

                    raise RuntimeError(
                        "Server does not support partial downloads."
                    )

            archive = RemoteZip(
                IRMAS_URL,
                timeout=DOWNLOAD_TIMEOUT
            )

            print("Connected to IRMAS successfully!")

            return archive

        except (
            RemoteIOError,
            requests.exceptions.RequestException
        ) as error:

            print("Connection failed:", error)

            if attempt == MAX_RETRIES:

                raise RuntimeError(
                    "Unable to connect to IRMAS after multiple attempts."
                ) from error

            print(f"Retrying in {RETRY_DELAY} seconds...")

            time.sleep(RETRY_DELAY)


# --------------------------------------------------
# Download a single IRMAS audio file
# --------------------------------------------------

def download_irmas_file(archive, member, path):

    import requests

    from remotezip import RemoteIOError

    # Don't download completed audio files again
    if path.exists() and path.stat().st_size > 0:
        return

    temp_path = path.with_suffix(".tmp")

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            audio_bytes = archive.read(member)

            if not audio_bytes:

                raise ValueError(
                    "Downloaded audio file is empty."
                )

            temp_path.write_bytes(audio_bytes)

            # Rename only after the download finishes
            temp_path.replace(path)

            return

        except (
            RemoteIOError,
            requests.exceptions.RequestException
        ) as error:

            print(f"\nDownload failed: {member}")

            print(
                f"Attempt {attempt}/{MAX_RETRIES}: {error}"
            )

            if attempt == MAX_RETRIES:

                raise RuntimeError(
                    "Maximum retries reached. "
                    "Run the downloader again to resume."
                ) from error

            print(f"Retrying in {RETRY_DELAY} seconds...")

            time.sleep(RETRY_DELAY)


# --------------------------------------------------
# Download IRMAS dataset
# --------------------------------------------------

def download_irmas():

    root = RAW_DIR / "irmas"

    root.mkdir(parents=True, exist_ok=True)

    existing_files = list(root.rglob("*.wav"))

    print(
        "\nPreviously downloaded IRMAS clips:",
        len(existing_files)
    )

    rng = random.Random(SEED)

    with connect_irmas() as archive:

        names = archive.namelist()

        selected = []

        print("\nSelecting balanced instrument samples...")

        for code in IRMAS_CLASSES:

            # Prioritize acoustic and electric guitars
            if code in {"gac", "gel"}:

                limit = 160

            else:

                limit = 53 + int(
                    code in {"cel", "cla", "flu"}
                )

            pool = sorted(
                name for name in names

                if name.lower().endswith(".wav")

                and Path(name).parent.name.lower() == code
            )

            rng.shuffle(pool)

            # Balance recordings with and without drums
            with_drums = [
                name for name in pool
                if "[dru]" in name.lower()
            ]

            no_drums = [
                name for name in pool
                if "[nod]" in name.lower()
            ]

            part = (
                with_drums[:limit // 2]
                + no_drums[:limit // 2]
            )

            remaining = [
                name for name in pool
                if name not in part
            ]

            part.extend(
                remaining[:limit - len(part)]
            )

            if len(part) != limit:

                raise ValueError(
                    f"Not enough IRMAS samples for {code}."
                )

            selected.extend(part)

            print(
                f"{code}: {len(part)} samples selected"
            )

        if len(selected) != 800:

            raise ValueError(
                "Expected exactly 800 IRMAS samples."
            )

        print("\nTotal IRMAS clips selected:", len(selected))

        print("\nStarting or resuming download...\n")

        for i, member in enumerate(selected, 1):

            member_path = Path(member)

            path = (
                root
                / member_path.parent.name
                / member_path.name
            )

            path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            if path.exists() and path.stat().st_size > 0:

                print(
                    f"[{i}/800] Already downloaded: "
                    f"{path.name}"
                )

                continue

            download_irmas_file(
                archive,
                member,
                path
            )

            print(
                f"[{i}/800] Downloaded: "
                f"{path.name}"
            )

        # Verify that all selected files exist
        completed = sum(
            1
            for member in selected
            if (
                root
                / Path(member).parent.name
                / Path(member).name
            ).is_file()
            and (
                root
                / Path(member).parent.name
                / Path(member).name
            ).stat().st_size > 0
        )

    print("\n" + "=" * 50)

    print("IRMAS download summary")

    print("=" * 50)

    print("Required clips:", 800)

    print("Downloaded clips:", completed)

    if completed != 800:

        raise RuntimeError(
            f"IRMAS download incomplete: {completed}/800"
        )

    print("IRMAS download completed successfully!")

    print("No full ZIP archive downloaded.")


# --------------------------------------------------
# Main function
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Download Q2 instrument datasets."
    )

    parser.add_argument(
        "--only",
        choices=["openmic", "irmas", "both"],
        default="both"
    )

    args = parser.parse_args()

    start_time = time.time()

    print("=" * 50)

    print("Q2 - INSTRUMENT DATASET DOWNLOADER")

    print("=" * 50)

    if args.only in {"openmic", "both"}:

        download_openmic()

    if args.only in {"irmas", "both"}:

        download_irmas()

    elapsed = time.time() - start_time

    print("\nDataset download finished!")

    print(f"Time taken: {elapsed / 60:.2f} minutes")


if __name__ == "__main__":

    main()