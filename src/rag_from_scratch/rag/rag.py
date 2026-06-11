from __future__ import annotations

from uuid import uuid4

from rag_from_scratch.chunking.interface import ChunkingStrategy
from rag_from_scratch.embedding.interface import EmbeddingModel
from rag_from_scratch.generation.generator import Generator
from rag_from_scratch.reranking.interface import Reranker
from rag_from_scratch.retrieval.bm25 import BM25Retriever
from rag_from_scratch.retrieval.hybrid import HybridRetriever
from rag_from_scratch.retrieval.interface import Indexable, Retriever
from rag_from_scratch.retrieval.retriever import BasicRetriever
from rag_from_scratch.vectorstore.interface import VectorStore


class RAG:
    def __init__(
        self,
        chunker: ChunkingStrategy,
        embedder: EmbeddingModel,
        store: VectorStore,
        generator: Generator | None = None,
        reranker: Reranker | None = None,
        retriever: Retriever | None = None,
        top_k: int = 5,
        retrieval_top_k: int | None = None,
    ) -> None:
        self.chunker = chunker
        self.embedder = embedder
        self.store = store
        self.generator = generator
        self.reranker = reranker
        self.top_k = top_k
        self.retrieval_top_k = retrieval_top_k or top_k
        self._indexed_docs: list[str] = []
        dense = BasicRetriever(embedder=embedder, store=store)
        self._retriever: Retriever = retriever or HybridRetriever(dense=dense, bm25=BM25Retriever())

    def index(self, text: str, source: str = "") -> int:
        chunks = self.chunker.chunk(text)
        if not chunks:
            return 0

        embeddings = self.embedder.embed_many(chunks)
        ids = [str(uuid4()) for _ in chunks]
        metadatas = [{"source": source, "chunk_index": i} for i, _ in enumerate(chunks)]

        self.store.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )

        self._indexed_docs.extend(chunks)
        if isinstance(self._retriever, Indexable):
            self._retriever.index(self._indexed_docs)

        return len(chunks)

    def retrieve(self, query: str) -> list[dict]:
        chunks = self._retriever.retrieve(query, top_k=self.retrieval_top_k)
        if self.reranker is None:
            return chunks[: self.top_k]
        return self.reranker.rerank(query=query, chunks=chunks, top_k=self.top_k)

    def query(self, question: str) -> str:
        if self.generator is None:
            raise ValueError("No generator provided. Pass a Generator to RAG.__init__.")
        chunks = self.retrieve(question)
        return self.generator.generate(question=question, chunks=chunks)
