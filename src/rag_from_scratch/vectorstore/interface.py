from __future__ import annotations

from typing import Any, Protocol


class VectorStore(Protocol):
    def add(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None: ...

    def query(
        self,
        embedding: list[float],
        top_k: int = 5,
    ) -> list[dict[str, Any]]: ...

    def count(self) -> int: ...

    def reset(self) -> None: ...
