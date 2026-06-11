from __future__ import annotations

from typing import Any

from rank_bm25 import BM25Okapi


class BM25Retriever:
    def __init__(self) -> None:
        self._docs: list[str] = []
        self._bm25: BM25Okapi | None = None

    def index(self, documents: list[str]) -> None:
        self._docs = documents
        self._bm25 = BM25Okapi([doc.lower().split() for doc in documents])

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(query.lower().split())
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [
            {"document": self._docs[i], "score": float(scores[i])}
            for i in ranked[:top_k]
        ]
