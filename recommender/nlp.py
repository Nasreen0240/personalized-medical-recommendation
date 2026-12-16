"""Natural Language Processing and NumPy TF-IDF cosine similarity recommender."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "i",
        "in",
        "is",
        "it",
        "my",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
    }
)

TOKEN_PATTERN = re.compile(r"[a-z]+")


def tokenize(text: str) -> Iterator[str]:
    """Yield normalized lowercase alphabetic tokens excluding common stopwords."""
    for token in TOKEN_PATTERN.findall(text.lower()):
        if len(token) > 1 and token not in STOPWORDS:
            yield token


@dataclass(frozen=True)
class RecommendationResult:
    """Single ranked educational guidance match."""

    item_id: int
    title: str
    category: str
    guidance_summary: str
    lifestyle_notes: str
    similarity_score: float


class TFIDFRecommender:
    """Computes TF-IDF vectors with NumPy and ranks documents by cosine similarity."""

    def __init__(self, documents: list[dict[str, object]]) -> None:
        self._documents = documents
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray = np.array([], dtype=np.float64)
        self._doc_matrix: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._fit()

    def _fit(self) -> None:
        if not self._documents:
            return

        tokenized_docs = [
            list(tokenize(f"{doc['title']} {doc['symptom_keywords']} {doc['guidance_summary']}"))
            for doc in self._documents
        ]

        vocab_terms = sorted({term for tokens in tokenized_docs for term in tokens})
        self._vocab = {term: idx for idx, term in enumerate(vocab_terms)}
        num_docs = len(tokenized_docs)
        num_terms = len(vocab_terms)

        if num_terms == 0:
            self._idf = np.array([], dtype=np.float64)
            self._doc_matrix = np.zeros((num_docs, 0), dtype=np.float64)
            return

        doc_freq = np.zeros(num_terms, dtype=np.float64)
        tf_matrix = np.zeros((num_docs, num_terms), dtype=np.float64)

        for row_idx, tokens in enumerate(tokenized_docs):
            counts = Counter(tokens)
            total = max(len(tokens), 1)
            for term, count in counts.items():
                col_idx = self._vocab[term]
                tf_matrix[row_idx, col_idx] = count / total
                doc_freq[col_idx] += 1.0

        self._idf = np.log((1.0 + num_docs) / (1.0 + doc_freq)) + 1.0
        tfidf = tf_matrix * self._idf

        norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        self._doc_matrix = tfidf / norms

    def recommend(
        self, query_text: str, category_filter: str = "", top_k: int = 3
    ) -> list[RecommendationResult]:
        """Return top-k educational items ranked by cosine similarity to query_text."""
        if not self._documents or not self._vocab:
            return []

        tokens = list(tokenize(query_text))
        if not tokens:
            return []

        query_vec = np.zeros(len(self._vocab), dtype=np.float64)
        counts = Counter(tokens)
        total = len(tokens)
        for term, count in counts.items():
            if term in self._vocab:
                col_idx = self._vocab[term]
                query_vec[col_idx] = (count / total) * self._idf[col_idx]

        norm = math.sqrt(float(np.dot(query_vec, query_vec)))
        if norm == 0.0:
            return []
        query_vec /= norm

        scores = self._doc_matrix @ query_vec
        ranked_indices = np.argsort(scores)[::-1]

        results: list[RecommendationResult] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            doc = self._documents[int(idx)]
            if category_filter and doc["category"] != category_filter:
                continue
            results.append(
                RecommendationResult(
                    item_id=int(doc["id"]),
                    title=str(doc["title"]),
                    category=str(doc["category"]),
                    guidance_summary=str(doc["guidance_summary"]),
                    lifestyle_notes=str(doc["lifestyle_notes"]),
                    similarity_score=round(score, 4),
                )
            )
            if len(results) >= top_k:
                break

        return results
