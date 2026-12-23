
import os

# Limit CPU threads for macOS compatibility
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import hashlib
import json
from pathlib import Path

import torch
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

torch.set_num_threads(1)
faiss.omp_set_num_threads(1)


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BASE_DIR = Path(__file__).resolve().parent
CHUNKS_FILE = BASE_DIR / "data/chunks.json"
INDEX_FILE = BASE_DIR / "vector_store/index.faiss"
FINGERPRINT_FILE = INDEX_FILE.with_suffix(".sha256")


def build_index():

    with CHUNKS_FILE.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        raise ValueError("No chunks found.")

    print("Loading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    texts = [
        chunk["title"] + "\n" + chunk["text"]
        for chunk in chunks
    ]

    print("Testing embedding model...")

    test_embedding = model.encode(
        ["Alphatec provides audio and video solutions."],
        normalize_embeddings=True
    )

    print("Test embedding shape:", test_embedding.shape)

    print("Generating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=8,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    dimension = embeddings.shape[1]

    print(f"Embedding dimensions: {dimension}")

    print("Creating FAISS index...")

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    INDEX_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    faiss.write_index(index, str(INDEX_FILE))
    FINGERPRINT_FILE.write_text(hashlib.sha256(CHUNKS_FILE.read_bytes()).hexdigest() + "\n", encoding="utf-8")

    print("\nVector index created successfully!")
    print(f"Total chunks: {len(chunks)}")
    print(f"Total vectors: {index.ntotal}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Index saved to: {INDEX_FILE}")


if __name__ == "__main__":
    build_index()
