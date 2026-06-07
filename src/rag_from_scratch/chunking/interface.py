from __future__ import annotations

from typing import Protocol


class ChunkingStrategy(Protocol):
    def chunk(self, text: str) -> list[str]: ...
