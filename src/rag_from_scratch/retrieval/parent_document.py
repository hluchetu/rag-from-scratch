from __future__ import annotations

from uuid import uuid4
from typing import Any

from rag_from_scratch.chunking.parent_document import ParentDocumentChunks
from rag_from_scratch.embedding.interface import EmbeddingModel
from rag_from_scratch.vectorstore.interface import VectorStore


class ParentDocumentRetriever:
    """
    Indexes small child chunks in the vector store for precise retrieval,
    but returns the full parent chunk to the LLM for context.
    """

    def __init__(self, embedder: EmbeddingModel, vector_store: VectorStore) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self._document_store: dict[str, str] = {}

    def index(self, chunks: ParentDocumentChunks) -> None:
        # store parents — no embedding, just key-value
        self._document_store.update(chunks.parents)

        # group children by parent for batch embedding
        texts = [c["text"] for c in chunks.children]
        if not texts:
            return

        embeddings = self.embedder.embed_many(texts)
        ids = [str(uuid4()) for _ in chunks.children]
        metadatas = [
            {"parent_id": c["parent_id"], "child_index": c["child_index"]}
            for c in chunks.children
        ]

        self.vector_store.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        query_embedding = self.embedder.embed(query)

        # fetch more children than top_k — deduplicate by parent
        child_results = self.vector_store.query(query_embedding, top_k=top_k * 4)

        seen_parents: set[str] = set()
        results = []

        for child in child_results:
            parent_id = child["metadata"].get("parent_id")
            if not parent_id or parent_id in seen_parents:
                continue

            parent_text = self._document_store.get(parent_id)
            if not parent_text:
                continue

            seen_parents.add(parent_id)
            results.append({
                "document": parent_text,
                "parent_id": parent_id,
                "matched_child": child["document"],
                "score": child["score"],
            })

            if len(results) >= top_k:
                break

        return results
