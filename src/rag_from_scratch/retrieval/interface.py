from __future__ import annotations

from typing import Any, Protocol


class Retriever(Protocol):
    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]: ...
