from __future__ import annotations

from typing import Any

from rag_from_scratch.embedding.interface import EmbeddingModel
from rag_from_scratch.vectorstore.interface import VectorStore


class BasicRetriever:
    def __init__(self, embedder: EmbeddingModel, store: VectorStore) -> None:
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        embedding = self.embedder.embed(query)
        return self.store.query(embedding, top_k=top_k)
