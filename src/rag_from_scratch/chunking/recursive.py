from __future__ import annotations


class RecursiveChunker:
    def __init__(
        self,
        chunk_size: int = 500,
        overlap: int = 50,
        separators: list[str] | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def chunk(self, text: str) -> list[str]:
        if not text.strip():
            return []
        return self._split(text, self.separators)

    def _split(self, text: str, separators: list[str]) -> list[str]:
        separator = separators[0]
        next_separators = separators[1:]

        chunks: list[str] = []
        current = ""

        pieces = text.split(separator) if separator else [text]

        for piece in pieces:
            if len(piece) > self.chunk_size and next_separators:
                if current:
                    chunks.append(current.strip())
                    current = ""
                chunks.extend(self._split(piece, next_separators))
            elif len(current) + len(piece) + len(separator) <= self.chunk_size:
                current = current + separator + piece if current else piece
            else:
                if current:
                    chunks.append(current.strip())
                current = piece

        if current:
            chunks.append(current.strip())

        return [c for c in chunks if c]
