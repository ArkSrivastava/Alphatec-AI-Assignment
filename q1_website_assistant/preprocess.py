
import json
from pathlib import Path


INPUT_FILE = Path("data/pages.json")
OUTPUT_FILE = Path("data/chunks.json")

CHUNK_SIZE = 100
OVERLAP = 20


def split_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """Split text into smaller overlapping chunks."""

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap.")

    words = text.split()
    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk:
            chunks.append(chunk)

        if end >= len(words):
            break

    return chunks


def preprocess_pages():

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        pages = json.load(file)

    all_chunks = []
    seen_chunks = set()

    for page in pages:

        chunks = split_text(page["text"])

        for chunk in chunks:

            # Remove exact duplicate chunks
            if chunk in seen_chunks:
                continue

            seen_chunks.add(chunk)

            all_chunks.append({
                "id": len(all_chunks),
                "url": page["url"],
                "title": page["title"],
                "text": chunk
            })

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            all_chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Preprocessing completed!")
    print(f"Total pages: {len(pages)}")
    print(f"Total chunks: {len(all_chunks)}")
    print(f"Chunk size: {CHUNK_SIZE} words")
    print(f"Overlap: {OVERLAP} words")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    preprocess_pages()
