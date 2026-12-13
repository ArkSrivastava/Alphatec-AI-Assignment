
from embeddings import MODEL_NAME, CHUNKS_FILE, INDEX_FILE

import json
import re
import faiss
import numpy as np

from collections import Counter
from urllib.parse import urlsplit
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer


class Retriever:

    def __init__(self):

        print("Loading retrieval system...")

        # Load the embedding model
        self.model = SentenceTransformer(
            MODEL_NAME,
            device="cpu"
        )

        # Load FAISS index
        self.index = faiss.read_index(str(INDEX_FILE))

        # Load website chunks
        with CHUNKS_FILE.open("r", encoding="utf-8") as file:
            self.chunks = json.load(file)

        # Validate index and chunks
        if self.index.ntotal != len(self.chunks):
            raise ValueError("Index and chunks do not match.")

        # Prepare text for keyword search
        texts = [
            chunk["title"] + " " + chunk["text"]
            for chunk in self.chunks
        ]

        # Create TF-IDF keyword search index
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        self.tfidf_matrix = self.vectorizer.fit_transform(texts)

        print("Retriever ready!")
        print(f"Available chunks: {len(self.chunks)}")

    def preferred_page(self, query):
        """Identify preferred website pages for common questions."""

        query = query.lower().strip()

        # Founder and leadership information
        if re.search(
            r"\b(who founded|founder|managing director)\b",
            query
        ) and "alphatec" in query:

            return "/team/"

        # General company information
        if re.search(
            r"\b(founded|established|founding year|vision|vission|"
            r"mission|company size|how big|how large|dealers|"
            r"company profile|about alphatec)\b",
            query
        ) and "alphatec" in query:

            return "/company-profile/"

        # Contact and office information
        if re.search(
            r"\b(contact|phone number|email address|"
            r"head office|headquarters|headquaters|"
            r"headquartered|registered office|"
            r"corporate office|offices|headoffice)\b",
            query
        ) and not re.search(
            r"\b(service centres?|dealer|branch)\b",
            query
        ):

            return "/contact-us/"

        # General brand lists and brand counts
        if (
            re.search(r"\bbrands?\b", query)

            and re.search(
                r"\b(what|which|list|all|how many|"
                r"number|count|total|portfolio|"
                r"distribute|distributes)\b",
                query
            )

            and not re.search(
                r"\b(for|used|recommend|best|under|"
                r"venue|venues|compare)\b",
                query
            )
        ):

            return "/brands/"

        return None

    def search(self, query, top_k=5, preferred=None):
        """Retrieve relevant chunks using hybrid search."""

        query = query.strip()

        if not query or top_k <= 0:
            return []

        # Step 1: Generate query embedding
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        # Step 2: Semantic search using FAISS
        scores, indices = self.index.search(
            query_embedding,
            len(self.chunks)
        )

        # Step 3: Keyword search using TF-IDF
        query_vector = self.vectorizer.transform([query])

        keyword_scores = (
            self.tfidf_matrix @ query_vector.T
        ).toarray().flatten()

        results = []

        # Step 4: Calculate hybrid scores
        for score, idx in zip(scores[0], indices[0]):

            if idx < 0:
                continue

            chunk = self.chunks[idx]

            hybrid_score = (
                0.65 * float(score)
                + 0.35 * float(keyword_scores[idx])
            )

            text = chunk["text"].lower()
            url = chunk["url"]
            path = urlsplit(url).path

            # Penalize short news metadata
            if (
                text.startswith("published in:")
                and "share on" in text
                and len(text.split()) < 45
            ):
                hybrid_score *= 0.5

            # Reduce priority of archive pages
            if "/author/" in url or "/category/" in url:
                hybrid_score *= 0.7

            # Reduce priority of media headline pages
            if path in [
                "/coverages/",
                "/press-releases/"
            ]:
                hybrid_score *= 0.8

            # Reduce priority of generic enquiry pages
            if path in [
                "/register-your-brand/",
                "/get-offer/"
            ]:
                hybrid_score *= 0.7

            results.append({
                "id": chunk["id"],
                "title": chunk["title"],
                "url": url,
                "text": chunk["text"],
                "score": float(score),
                "keyword_score": float(keyword_scores[idx]),
                "hybrid_score": hybrid_score
            })

        # Step 5: Identify preferred page
        if preferred is None:
            preferred = self.preferred_page(query)

        # Step 6: Sort results
        results.sort(
            key=lambda item: (
                preferred is not None
                and urlsplit(item["url"]).path == preferred,
                item["hybrid_score"]
            ),
            reverse=True
        )

        # Step 7: Maintain source diversity
        final_results = []

        url_counts = Counter()

        for result in results:

            url = result["url"]

            if (
                preferred == "/brands/"
                and urlsplit(url).path == preferred
            ):
                max_chunks_per_url = 3

            else:
                max_chunks_per_url = 2

            if url_counts[url] >= max_chunks_per_url:
                continue

            final_results.append(result)

            url_counts[url] += 1

            if len(final_results) >= top_k:
                break

        return final_results


# Independent retriever testing
if __name__ == "__main__":

    retriever = Retriever()

    while True:

        query = input(
            "\nEnter your question (or exit): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        results = retriever.search(query)

        preferred = retriever.preferred_page(query)

        if preferred:
            print(f"\nPreferred page: {preferred}")

        for i, result in enumerate(results, 1):

            print(f"\n--- Result {i} ---")
            print(f"Title: {result['title']}")
            print(f"Semantic score: {result['score']:.4f}")
            print(f"Keyword score: {result['keyword_score']:.4f}")
            print(f"Hybrid score: {result['hybrid_score']:.4f}")
            print(f"URL: {result['url']}")
            print(f"Text: {result['text']}")
