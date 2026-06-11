from __future__ import annotations

from typing import Any, Protocol


class Reranker(Protocol):
    def rerank(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Reranks the given chunks based on their relevance to the query.

        Args:
            query: The input query string.
            chunks: A list of dictionaries, each containing a 'content' key with the chunk content.
            top_k: The number of top relevant chunks to return.

        Returns:
            A list of dictionaries representing the top_k most relevant chunks, sorted by relevance.
        """
        ...
