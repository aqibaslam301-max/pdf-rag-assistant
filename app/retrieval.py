"""TF-IDF retrieval over document chunks, written from scratch.

No vector database and no embedding API are needed for a small,
single-user document set: TF-IDF weights each word by how often it
appears in a chunk versus how rare it is across all chunks, and cosine
similarity ranks the chunks against the question. That keeps the app
fully usable offline and with no API key; an optional LLM layer (see
llm.py) only rewrites the retrieved passages into a fluent answer.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass

from .chunking import Chunk

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "at", "by", "for",
    "with", "to", "in", "on", "is", "are", "was", "were", "be", "been",
    "it", "its", "this", "that", "these", "those", "i", "you", "he",
    "she", "we", "they", "what", "which", "who", "when", "where", "how",
    "do", "does", "did", "can", "could", "should", "would", "will",
    "as", "from", "not", "no", "yes", "so", "than", "then", "there",
}

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-']*")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


class TfidfIndex:
    """An in-memory TF-IDF index over a list of chunks."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._vectors: list[dict[str, float]] = []
        self._idf: dict[str, float] = {}
        self._build()

    def _build(self) -> None:
        doc_freq: Counter[str] = Counter()
        tokenized = [tokenize(chunk.text) for chunk in self.chunks]
        for tokens in tokenized:
            doc_freq.update(set(tokens))
        total = max(len(self.chunks), 1)
        # Smoothed IDF: rare words get a high weight, common words a low one.
        self._idf = {
            term: math.log((1 + total) / (1 + freq)) + 1.0
            for term, freq in doc_freq.items()
        }
        for tokens in tokenized:
            self._vectors.append(self._vectorize(tokens))

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vector = {
            term: (count / len(tokens)) * self._idf.get(term, 1.0)
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {term: value / norm for term, value in vector.items()}

    def search(self, query: str, top_k: int = 4) -> list[SearchResult]:
        query_vector = self._vectorize(tokenize(query))
        if not query_vector:
            return []
        results = []
        for chunk, vector in zip(self.chunks, self._vectors):
            # Both vectors are unit-normalised, so the dot product is the
            # cosine similarity.
            score = sum(
                weight * vector.get(term, 0.0)
                for term, weight in query_vector.items()
            )
            if score > 0:
                results.append(SearchResult(chunk, round(score, 4)))
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]


def extractive_answer(query: str, results: list[SearchResult], max_sentences: int = 3) -> str:
    """Build an answer from the best-matching sentences, no LLM needed."""
    if not results:
        return (
            "I could not find anything about that in the uploaded "
            "document(s). Try rephrasing, or upload a document that "
            "covers the topic."
        )
    query_terms = set(tokenize(query))
    scored: list[tuple[int, int, str]] = []
    order = 0
    for result in results:
        for sentence in _SENTENCE_RE.split(result.chunk.text.replace("\n", " ")):
            sentence = sentence.strip()
            if len(sentence) < 25:
                continue
            overlap = len(query_terms & set(tokenize(sentence)))
            if overlap:
                scored.append((overlap, -order, sentence))
            order += 1
    if not scored:
        return results[0].chunk.text.strip()
    scored.sort(reverse=True)
    picked = sorted(scored[:max_sentences], key=lambda item: -item[1])
    return " ".join(sentence for _, _, sentence in picked)
