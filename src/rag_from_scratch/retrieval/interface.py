from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


class Retriever(Protocol):
    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]: ...


@runtime_checkable
class Indexable(Protocol):
    def index(self, documents: list[str]) -> None: ...
