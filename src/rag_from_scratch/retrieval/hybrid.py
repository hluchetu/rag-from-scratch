from __future__ import annotations

from typing import Any

from rag_from_scratch.retrieval.bm25 import BM25Retriever
from rag_from_scratch.retrieval.interface import Indexable, Retriever


class HybridRetriever:
    """BM25 + dense retrieval merged with Reciprocal Rank Fusion."""

    def __init__(self, dense: Retriever, bm25: BM25Retriever, rrf_k: int = 60) -> None:
        self.dense = dense
        self.bm25 = bm25
        self.rrf_k = rrf_k

    def index(self, documents: list[str]) -> None:
        self.bm25.index(documents)

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        fetch_k = top_k * 4
        dense_results = self.dense.retrieve(query, top_k=fetch_k)
        bm25_results = self.bm25.retrieve(query, top_k=fetch_k)
        return self._rrf(dense_results, bm25_results, top_k)

    def _rrf(self, dense: list[dict], bm25: list[dict], top_k: int) -> list[dict[str, Any]]:
        scores: dict[str, float] = {}
        for rank, r in enumerate(dense):
            key = r["document"]
            scores[key] = scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        for rank, r in enumerate(bm25):
            key = r["document"]
            scores[key] = scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        ranked = sorted(scores, key=lambda k: scores[k], reverse=True)
        return [{"document": doc, "score": scores[doc]} for doc in ranked[:top_k]]
