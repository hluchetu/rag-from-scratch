from __future__ import annotations

from dataclasses import dataclass

from rag_from_scratch.chunking.interface import ChunkingStrategy
from rag_from_scratch.chunking.fixed import FixedSizeChunker


@dataclass
class ParentDocumentChunks:
    parents: dict[str, str]   # {parent_id -> parent_text}
    children: list[dict]      # [{text, parent_id, child_index}]


class ParentDocumentChunker:
    def __init__(
        self,
        parent_chunker: ChunkingStrategy | None = None,
        child_chunker: ChunkingStrategy | None = None,
    ) -> None:
        self.parent_chunker = parent_chunker or FixedSizeChunker(chunk_size=500, overlap=0)
        self.child_chunker = child_chunker or FixedSizeChunker(chunk_size=200, overlap=20)

    def chunk(self, text: str, source: str = "") -> ParentDocumentChunks:
        parent_texts = self.parent_chunker.chunk(text)
        parents: dict[str, str] = {}
        children: list[dict] = []

        for p_idx, parent_text in enumerate(parent_texts):
            parent_id = f"{source}_parent_{p_idx:03}" if source else f"parent_{p_idx:03}"
            parents[parent_id] = parent_text

            for c_idx, child_text in enumerate(self.child_chunker.chunk(parent_text)):
                children.append({
                    "text": child_text,
                    "parent_id": parent_id,
                    "child_index": c_idx,
                })

        return ParentDocumentChunks(parents=parents, children=children)
