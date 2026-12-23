"""Clean the website snapshot and split it into overlapping passages."""
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "data/pages.json"
OUTPUT_FILE = BASE_DIR / "data/chunks.json"
CHUNK_SIZE = 100
OVERLAP = 20
CORE_PAGES = {"/company-profile/", "/team/", "/contact-us/", "/escalation-matrix/",
              "/brands/", "/large-venues/", "/projects/", "/shop-on-amazon/"}


def is_archive(url):
    return bool(re.search(r"/(?:category|author|page|portfolio-category)(?:/|$)",
                          urlsplit(url).path))


def clean_text(text):
    """Remove known WordPress boilerplate, preserving existing line breaks."""
    text = re.sub(r"^\s*Published in:.*?Published on:\s*[A-Za-z]+\s+\d{1,2},?\s+\d{4}\s*",
                  "", text, flags=re.I | re.S)
    text = re.sub(r"\bShare On\b.*$", "", text, flags=re.I | re.S)
    text = re.sub(r"\bLeave a comment\b.*$", "", text, flags=re.I | re.S)
    text = re.sub(r"\bCancel reply\b|You must be logged in to post a comment\.?", "", text, flags=re.I)
    return "\n".join(line for raw in text.splitlines()
                     if (line := " ".join(raw.split())))


def clean_pages(pages):
    for page in pages:
        path = urlsplit(page["url"]).path.rstrip("/") + "/"
        if is_archive(page["url"]):
            continue
        text = clean_text(page["text"])
        if "Annual Tnw Event 20 Speakers Around the World" in text:
            # Known placeholder event template, not reliable website evidence.
            continue
        if not text or (len(text.split()) < 30 and path not in CORE_PAGES):
            continue
        yield {**page, "text": text}


def split_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """Slice by word offsets rather than joining words, retaining line breaks."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap.")
    words = list(re.finditer(r"\S+", text))
    for start in range(0, len(words), chunk_size - overlap):
        end = min(start + chunk_size, len(words))
        yield text[words[start].start():words[end - 1].end()]
        if end == len(words):
            break


def preprocess_pages():
    with INPUT_FILE.open(encoding="utf-8") as file:
        pages = json.load(file)
    cleaned = list(clean_pages(pages))
    chunks, seen = [], set()
    for page in cleaned:
        path = urlsplit(page["url"]).path.rstrip("/") + "/"
        for chunk in split_text(page["text"]):
            if len(chunk.split()) < 20 and path not in CORE_PAGES:
                continue
            key = re.sub(r"[^\w]+", " ", chunk.casefold()).strip()
            if key in seen:
                continue
            seen.add(key)
            chunks.append({"id": len(chunks), "url": page["url"],
                           "title": page["title"], "text": chunk})
    if not chunks:
        raise ValueError("No usable website chunks found.")
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Pages before cleaning: {len(pages)}")
    print(f"Pages retained: {len(cleaned)}")
    print(f"Chunks: {len(chunks)} (100 words, 20 overlap)")
    print(f"Saved to: {OUTPUT_FILE}")
    print("Rebuild the FAISS index with embeddings.py before launching the assistant.")


if __name__ == "__main__":
    preprocess_pages()
