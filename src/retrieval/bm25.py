import json

import numpy as np
from rank_bm25 import BM25Okapi

from src.config import CHUNKS_PATH
from src.retrieval.tokenize import tokenize



class BM25Retriever:
    """BM25 over `search_text` (header + body), falling back to `text`."""

    def __init__(self, chunks=None):
        if chunks is None:
            with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
                chunks = json.load(f)
        self.chunks = chunks
        self.bm25 = BM25Okapi(
            [tokenize(c.get("search_text") or c["text"]) for c in self.chunks]
        )

    def score_all(self, query):
        """BM25 score of every chunk (array aligned with self.chunks); lets callers filter before ranking."""
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype="float64")

    def search(self, query, top_k=5):
        scores = np.asarray(self.bm25.get_scores(tokenize(query)))
        ranked = scores.argsort()[::-1][:top_k]
        results = []
        for index in ranked:
            if scores[index] <= 0:
                continue
            result = self.chunks[index].copy()
            result["score"] = float(scores[index])
            results.append(result)
        return results
