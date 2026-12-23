"""Create a grouped train/validation/test manifest from selected audio."""
import argparse
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from config import BASE_DIR, DATA_DIR, MANIFEST, INSTRUMENTS, SEED, MAX_CLIPS

MTG_TAGS = ["voice", "drums", "bass", "acousticguitar",
            "electricguitar", "piano", "violin", "saxophone"]
OPENMIC_TAGS = ["voice", "drums", "bass", "guitar",
                "guitar", "piano", "violin", "saxophone"]
IRMAS_CLASSES = ["cel", "cla", "flu", "gac", "gel", "org",
                 "pia", "sax", "tru", "vio", "voi"]
IRMAS_MAP = {"voi": "singing_voice", "pia": "piano", "vio": "violin",
             "sax": "saxophone", "gac": "acoustic_guitar",
             "gel": "electric_guitar"}


def relative(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(BASE_DIR))
    except ValueError:
        return str(path)


def row(clip_id, source, group, path, labels):
    return dict(clip_id=clip_id, source=source, group_id=group,
                file_path=relative(path), **dict(zip(INSTRUMENTS, labels)))


def mtg_rows():
    """Reuse the downloaded MTG-Jamendo audio and preserve the old manifest."""
    old = DATA_DIR / "mtg_manifest.csv"
    if not old.exists():
        if not MANIFEST.exists():
            raise FileNotFoundError("Run your existing download_data.py first.")
        frame = pd.read_csv(MANIFEST, dtype=str)
        if not {"track_id", "artist_id", "labels"}.issubset(frame.columns):
            raise ValueError("Original MTG manifest unavailable: restore data/mtg_manifest.csv.")
        shutil.copy2(MANIFEST, old)
    df = pd.read_csv(old, dtype=str)
    if df[["track_id", "artist_id", "file_path"]].isna().any().any():
        raise ValueError("Missing MTG track, artist or path.")
    result = []
    for item in df.drop_duplicates("track_id").itertuples(index=False):
        labels = set(str(item.labels).split("|"))
        y = [float(tag in labels) for tag in MTG_TAGS]
        result.append(row("mtg_" + item.track_id, "mtg",
                          "mtg_artist_" + item.artist_id,
                          BASE_DIR / item.file_path, y))
    return result


def openmic_labels(values):
    """Observed relevance < .5 is negative, missing relevance remains unknown."""
    y = []
    for name in OPENMIC_TAGS:
        value = values.get(name, np.nan)
        binary = float(value >= .5) if not pd.isna(value) else np.nan
        if name == "guitar" and binary == 1:
            binary = np.nan 
        y.append(binary)
    return y


def openmic_rows(root):
    root = Path(root)
    labels_csv = next(root.rglob("openmic-2018-aggregated-labels.csv"), None)
    if labels_csv is None:
        raise FileNotFoundError("Missing OpenMIC aggregated-labels CSV.")
    labels = pd.read_csv(labels_csv, dtype={"sample_key": str})
    lookup = labels.pivot_table(index="sample_key", columns="instrument",
                                values="relevance", aggfunc="mean")
    result = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".ogg", ".wav", ".mp3"}:
            continue
        key = path.stem
        if key not in lookup.index:
            continue
        y = openmic_labels(lookup.loc[key].to_dict())
        if np.isfinite(y).any():
            # OpenMIC sample_key = track ID + segment start.
            group = "openmic_track_" + key.split("_")[0]
            result.append(row("openmic_" + key, "openmic", group, path, y))
    return balanced_subset(result, 1200)


def irmas_labels(code, filename):
    y = np.full(len(INSTRUMENTS), np.nan)
    y[3] = float(code == "gac")
    y[4] = float(code == "gel")
    if "[dru]" in filename.lower():
        y[1] = 1
    elif "[nod]" in filename.lower():
        y[1] = 0
    if code in IRMAS_MAP:
        y[INSTRUMENTS.index(IRMAS_MAP[code])] = 1
    return y


def irmas_group(filename):
    stem = Path(filename).stem

    match = re.search(r"(\d+)__\d+$", stem)

    if match:
        return "irmas_recording_" + match.group(1)

    base = re.sub(r"__\d+$", "", stem)
    base = re.sub(r"\[[^]]+\]", "", base)

    return "irmas_recording_" + base


def irmas_rows(root):
    result = []
    for path in sorted(Path(root).rglob("*.wav")):
        code = path.parent.name.lower()
        if code not in IRMAS_CLASSES:
            continue
        result.append(row("irmas_" + path.stem, "irmas",
                          irmas_group(path.name), path,
                          irmas_labels(code, path.name)))
    return balanced_subset(result, 800)


def balanced_subset(rows, limit):
    """Select rare-positive clips first; then fill remaining slots."""
    rng = np.random.default_rng(SEED)
    if len(rows) <= limit:
        return rows
    y = np.array([[r[k] for k in INSTRUMENTS] for r in rows], dtype=float)
    available = set(range(len(rows)))
    counts = np.zeros(len(INSTRUMENTS))
    selected = []
    order = rng.permutation(len(rows))
    rank = {i: n for n, i in enumerate(order)}
    pools = [set(np.where(y[:, i] == 1)[0]) for i in range(y.shape[1])]
    while len(selected) < limit and available:
        candidates = [(counts[j], len(pools[j] & available), j)
                      for j in range(y.shape[1]) if pools[j] & available]
        if candidates:
            j = min(candidates)[2]
            index = min(pools[j] & available, key=lambda i: rank[i])
        else:
            index = min(available, key=lambda i: rank[i])
        available.remove(index)
        selected.append(rows[index])
        counts += (y[index] == 1)
    return selected


def split_rows(df, attempts=300, min_test=200, min_pos=20):
    """Select a fixed, label-balanced group split without model predictions."""
    y = df[INSTRUMENTS].to_numpy(dtype=float)
    groups = df["group_id"].to_numpy()
    source = df["source"].to_numpy()
    best = None
    best_score = float("inf")
    # About 65/15/20. For 1000 clips, 22% test gives a margin above 200.
    test_fraction = max(.20, min_test / len(df) + .02)
    totals = (y == 1).sum(axis=0)
    for seed in range(SEED, SEED + attempts):
        train_val, test = next(GroupShuffleSplit(
            n_splits=1, test_size=test_fraction, random_state=seed
        ).split(y, groups=groups))
        train_sub, val_sub = next(GroupShuffleSplit(
            n_splits=1, test_size=.15 / (1 - test_fraction), random_state=seed
        ).split(y[train_val], groups=groups[train_val]))
        train, val = train_val[train_sub], train_val[val_sub]
        if len(test) < min_test:
            continue
        parts = [train, val, test]
        positives = [(y[p] == 1).sum(axis=0) for p in parts]
        negatives = [(y[p] == 0).sum(axis=0) for p in parts]
        if any(np.any(p < 5) or np.any(n < 5)
               for p, n in zip(positives, negatives)):
            continue
        if np.any(positives[2] < min_pos):
            continue
        if "openmic" in source and np.sum(source[test] == "openmic") < 200:
            continue
        # Prefer the target size and similar class support proportions.
        targets = np.array([1 - .15 - test_fraction, .15, test_fraction])
        proportions = np.array([len(p) / len(df) for p in parts])
        score = 4 * np.abs(proportions - targets).sum()
        for part, pos in zip(parts, positives):
            score += np.abs(pos / totals - len(part) / len(df)).mean()
        if score < best_score:
            best = parts
            best_score = score
    if best is None:
        raise ValueError(
            "No valid group split found with >=200 test clips and >=20 positives "
            "per test instrument. Inspect class/recording counts or collect more "
            "eligible examples (total <=2000). Do not loosen grouping."
        )
    result = np.empty(len(df), dtype=object)
    for name, indices in zip(["train", "val", "test"], best):
        result[indices] = name
    return result


def verify_split(df):
    if len(df) > MAX_CLIPS:
        raise ValueError("More than 2000 dataset clips.")
    if df[["clip_id", "group_id", "source", "split"]].isna().any().any():
        raise ValueError("Missing clip, group, source or split.")
    labels = df[INSTRUMENTS].to_numpy(float)
    known = labels[np.isfinite(labels)]
    if not np.isin(known, [0, 1]).all() or np.isinf(labels).any():
        raise ValueError("Only 0, 1 and NaN labels are supported.")
    if df["clip_id"].duplicated().any():
        raise ValueError("Duplicate clip IDs.")
    if df.groupby("group_id")["split"].nunique().max() != 1:
        raise ValueError("Recording/artist leakage across splits.")
    if set(df["split"]) != {"train", "val", "test"}:
        raise ValueError("Invalid split name.")
    test = df[df.split == "test"]
    if len(test) < 200:
        raise ValueError("Test split has fewer than 200 clips.")
    if ((test[INSTRUMENTS] == 1).sum() < 20).any():
        raise ValueError("Fewer than 20 test positives for at least one instrument.")
    if "openmic" in set(df.source) and (test.source == "openmic").sum() < 200:
        raise ValueError("Combined test split needs at least 200 OpenMIC clips.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["combined", "mtg"], default="combined")
    parser.add_argument("--openmic-dir", type=Path, default=DATA_DIR / "raw/openmic")
    parser.add_argument("--irmas-dir", type=Path, default=DATA_DIR / "raw/irmas")
    parser.add_argument("--force", action="store_true",
                        help="Explicitly replace an existing prepared split.")
    args = parser.parse_args()
    if MANIFEST.exists():
        existing = pd.read_csv(MANIFEST, nrows=1)
        if "split" in existing.columns and not args.force:
            raise SystemExit("Prepared manifest exists. Reuse it; --force replaces it.")
        if {"track_id", "artist_id", "labels"}.issubset(existing.columns):
            backup = DATA_DIR / "mtg_manifest.csv"
            if not backup.exists():
                shutil.copy2(MANIFEST, backup)
    rows = (mtg_rows() if args.source == "mtg" else
            openmic_rows(args.openmic_dir) + irmas_rows(args.irmas_dir))
    df = pd.DataFrame(rows)
    if df.empty or len(df) > MAX_CLIPS:
        raise ValueError("Expected 1 to 2000 selected clips.")
    if args.source == "combined":
        counts = Counter(df.source)
        if counts != {"openmic": 1200, "irmas": 800}:
            raise ValueError(f"Combined route needs 1200 OpenMIC and 800 IRMAS; got {counts}.")
    if df["file_path"].map(lambda p: not (BASE_DIR / p).is_file()).any():
        raise FileNotFoundError("At least one manifest audio file is missing.")
    print("Selected clips:", len(df))
    print("Positive tags:", (df[INSTRUMENTS] == 1).sum().to_dict())
    df["split"] = split_rows(df)
    verify_split(df)
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(MANIFEST, index=False)
    for name, part in df.groupby("split"):
        print(name, len(part), "groups:", part.group_id.nunique())
        print("Positive labels:", (part[INSTRUMENTS] == 1).sum().to_dict())
    print("Saved", MANIFEST)


if __name__ == "__main__":
    main()
