from __future__ import annotations

from typing import Any

from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    def __init__(
        self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ) -> None:
        self.model_name = model_name
        self._model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if not chunks:
            return []

        pairs = [(query, chunk["document"]) for chunk in chunks]
        raw_scores = self._model.predict(pairs)
        scores = raw_scores.tolist() if hasattr(raw_scores, "tolist") else raw_scores

        scored_chunks = []
        for chunk, score in zip(chunks, scores, strict=True):
            reranked_chunk = {**chunk}
            reranked_chunk["retrieval_score"] = chunk.get("score")
            reranked_chunk["rerank_score"] = float(score)
            reranked_chunk["score"] = float(score)
            scored_chunks.append(reranked_chunk)

        return sorted(
            scored_chunks,
            key=lambda chunk: chunk["rerank_score"],
            reverse=True,
        )[:top_k]
