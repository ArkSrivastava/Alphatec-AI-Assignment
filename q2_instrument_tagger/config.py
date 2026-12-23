"""Shared paths and instrument order."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = BASE_DIR / "models"
PLOT_DIR = BASE_DIR / "plots"
OUTPUT_DIR = BASE_DIR / "outputs"
HAND_DIR = BASE_DIR / "hand_labelled"
MANIFEST = DATA_DIR / "manifest.csv"

INSTRUMENTS = [
    "singing_voice", "drums", "bass", "acoustic_guitar",
    "electric_guitar", "piano", "violin", "saxophone",
]
SAMPLE_RATE = 16000
EMBEDDING_SIZE = 1024
SEED = 42
MODEL_URL = "https://tfhub.dev/google/yamnet/1"
MAX_CLIPS = 2000
