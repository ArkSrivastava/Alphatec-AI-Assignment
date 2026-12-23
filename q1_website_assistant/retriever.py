"""Local semantic and keyword retrieval with reciprocal rank fusion."""
# Import embeddings first: it sets safe CPU thread limits on macOS.
from embeddings import MODEL_NAME, CHUNKS_FILE, INDEX_FILE, FINGERPRINT_FILE
import hashlib
import json
import re
from collections import Counter
from urllib.parse import urlsplit

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

RRF_K = 60
MIN_COSINE = 0.22  # Provisional; evaluate.py --retrieval prints observed scores.


class Retriever:
    def __init__(self):
        print("Loading retrieval system...")
        raw = CHUNKS_FILE.read_bytes()
        if (not FINGERPRINT_FILE.exists()
                or FINGERPRINT_FILE.read_text().strip() != hashlib.sha256(raw).hexdigest()):
            raise ValueError("Index needs rebuilding. Run preprocess.py and embeddings.py.")
        self.chunks = json.loads(raw)
        self.index = faiss.read_index(str(INDEX_FILE))
        if self.index.ntotal != len(self.chunks):
            raise ValueError("Index and chunks do not match. Rebuild embeddings.")
        self.model = SentenceTransformer(MODEL_NAME, device="cpu")
        texts = [c["title"] + " " + c["text"] for c in self.chunks]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        self.last_max_cosine = 0.0
        print(f"Retriever ready! Available chunks: {len(self.chunks)}")

    def preferred_pages(self, query):
        """Soft routing for common intents; multiple pages for compound questions."""
        q = query.lower()
        paths = []
        if re.search(r"\b(founder|who founded|ceo|leadership|managing director|who runs)\b", q):
            paths.append("/team/")
        if ("alphatec" in q or not re.search(r"\b(brand|audio-technica|atlona)\b", q)) and re.search(
                r"\b(founded|founding|established|vision|mission|how (?:big|large)|dealers|company profile|about alphatec)\b", q):
            if not (paths == ["/team/"] and not re.search(r"\b(when|year|date)\b", q)):
                paths.append("/company-profile/")
        if re.search(r"\b(contact|phone|email|head.?office|headquarters?|address|registered office|corporate office|located|offices?)\b", q):
            if not re.search(r"\b(service centres?|dealer network)\b", q):
                paths.append("/contact-us/")
        if re.search(r"\bbrands?\b", q) and not re.search(r"\b(used|venue|venues|project)\b", q):
            paths.append("/brands/")
        if re.search(r"\b(audio[ -]?technica|atlona|coda audio|pioneer dj)\b", q):
            paths.append("/brands/")
        if re.search(r"\baudio[ -]?technica\b", q) and re.search(r"\b(products?|turntables?|manufacture|make)\b", q):
            paths.append("/shop-on-amazon/")
        if re.search(r"\b(large venues?|stadia|stadium|auditorium)\b", q):
            paths.append("/large-venues/")
        return list(dict.fromkeys(paths))

    def preferred_page(self, query):
        paths = self.preferred_pages(query)
        return paths[0] if paths else None

    def search(self, query, top_k=5, preferred=None, min_cosine=MIN_COSINE):
        query = query.strip()
        if not query or top_k <= 0:
            return []
        embedding = np.asarray(self.model.encode([query], normalize_embeddings=True), dtype=np.float32)
        scores, indices = self.index.search(embedding, len(self.chunks))
        self.last_max_cosine = float(scores[0][0])
        if self.last_max_cosine < min_cosine:
            return []
        query_vector = self.vectorizer.transform([query])
        keyword = (self.tfidf_matrix @ query_vector.T).toarray().ravel()
        keyword_order = np.argsort(-keyword, kind="stable")
        keyword_ranks = {int(i): rank for rank, i in enumerate(keyword_order, 1) if keyword[i] > 0}
        preferred_paths = set(self.preferred_pages(query))
        if preferred:
            preferred_paths.add(preferred)
        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), 1):
            if idx < 0:
                continue
            chunk = self.chunks[int(idx)]
            path = urlsplit(chunk["url"]).path.rstrip("/") + "/"
            fused = 1 / (RRF_K + rank)
            if idx in keyword_ranks:
                fused += 1 / (RRF_K + keyword_ranks[idx])
            # Small soft bonus rather than forcing all chunks from one page first.
            if path in preferred_paths:
                fused += 0.006
            if path in {"/coverages/", "/press-releases/", "/register-your-brand/", "/get-offer/"}:
                fused *= 0.75
            results.append({**chunk, "score": float(score),
                            "keyword_score": float(keyword[idx]), "hybrid_score": fused})
        results.sort(key=lambda r: r["hybrid_score"], reverse=True)

        # Guarantee one relevant passage for each matched official intent, then fill
        # from rank-fused results, with at most two passages per URL.
        final, seen, counts = [], set(), Counter()
        for path in self.preferred_pages(query):
            best = next((r for r in results if urlsplit(r["url"]).path.rstrip("/") + "/" == path
                         and r["score"] >= min_cosine), None)
            if best and len(final) < top_k:
                final.append(best)
                seen.add(best["id"])
                counts[best["url"]] += 1
        for result in results:
            if len(final) >= top_k:
                break
            if (result["id"] in seen or counts[result["url"]] >= 2
                    or (result["score"] < min_cosine and result["keyword_score"] <= 0)):
                continue
            final.append(result)
            seen.add(result["id"])
            counts[result["url"]] += 1
        return final


if __name__ == "__main__":
    retriever = Retriever()
    while True:
        query = input("\nEnter your question (or exit): ").strip()
        if query.lower() == "exit":
            break
        results = retriever.search(query)
        print(f"Maximum cosine similarity: {retriever.last_max_cosine:.3f}")
        for i, result in enumerate(results, 1):
            print(f"\n--- Result {i} ---")
            print(f"Title: {result['title']}")
            print(f"Semantic: {result['score']:.4f} | TF-IDF: {result['keyword_score']:.4f} | RRF: {result['hybrid_score']:.4f}")
            print(result["url"])
            print(result["text"])
