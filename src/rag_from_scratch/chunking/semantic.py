from __future__ import annotations

import spacy

from rag_from_scratch.embedding.interface import EmbeddingModel


class SemanticChunker:
    def __init__(
        self,
        embedder: EmbeddingModel,
        similarity_threshold: float = 0.8,
        min_chunk_size: int = 100,
        max_chunk_size: int = 500,
    ) -> None:
        self.embedder = embedder
        self.similarity_threshold = similarity_threshold
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self._nlp = spacy.blank("en")
        self._nlp.add_pipe("sentencizer")

    def chunk(self, text: str) -> list[str]:
        if not text.strip():
            return []

        sentences = self._split_into_sentences(text)

        if len(sentences) <= 1:
            return sentences

        sentence_embeddings = self.embedder.embed_many(sentences)

        chunks: list[str] = []
        current_chunk = sentences[0]

        for i in range(1, len(sentences)):
            similarity = self._cosine_similarity(
                sentence_embeddings[i - 1],
                sentence_embeddings[i],
            )

            if (
                similarity >= self.similarity_threshold
                and len(current_chunk) + len(sentences[i]) <= self.max_chunk_size
            ):
                current_chunk += " " + sentences[i]
            else:
                if len(current_chunk) >= self.min_chunk_size:
                    chunks.append(current_chunk)
                current_chunk = sentences[i]

        if len(current_chunk) >= self.min_chunk_size:
            chunks.append(current_chunk)

        return chunks

    def _split_into_sentences(self, text: str) -> list[str]:
        doc = self._nlp(text)
        return [sentence.text.strip() for sentence in doc.sents if sentence.text.strip()]

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b, strict=True))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(y * y for y in b) ** 0.5

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot / (norm_a * norm_b)
