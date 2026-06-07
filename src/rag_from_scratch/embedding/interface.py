from __future__ import annotations

from typing import Protocol


class EmbeddingModel(Protocol):
    model_name: str

    def embed(self, text: str) -> list[float]: ...
    def embed_many(self, texts: list[str]) -> list[list[float]]: ...
