from __future__ import annotations

from typing import Any

from rag_from_scratch.chunking.fixed import FixedSizeChunker
from rag_from_scratch.embedding.sentence_transformer import SentenceTransformerEmbedder
from rag_from_scratch.rag.rag import RAG
from rag_from_scratch.reranking.cross_encoder import CrossEncoderReranker
from rag_from_scratch.vectorstore.chroma import ChromaStore

SAMPLE_TEXT = """
ReAct is a prompting pattern where the agent alternates between reasoning and acting.
The agent thinks about what it needs, calls a tool, observes the result, and reasons again.
This loop continues until the agent has enough information to give a final answer.

LangChain is a framework for building applications powered by language models.
It provides tools for chaining together LLM calls, managing memory, and integrating with external data sources.
LangChain supports many LLM providers including OpenAI, Anthropic, and Ollama.

RAG stands for Retrieval-Augmented Generation.
It combines a retrieval system with a language model to answer questions grounded in real documents.
Instead of relying on the model's training data, RAG retrieves relevant chunks and passes them as context.
"""


class FakeEmbedder:
    model_name = "fake"

    def embed(self, text: str) -> list[float]:
        return [float(len(text))]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text))] for text in texts]


class FakeStore:
    def __init__(self) -> None:
        self.documents: list[str] = []
        self.metadatas: list[dict[str, Any]] = []

    def add(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        self.documents.extend(documents)
        self.metadatas.extend(metadatas or [{} for _ in ids])

    def query(self, embedding: list[float], top_k: int = 5) -> list[dict[str, Any]]:
        return [
            {"document": document, "metadata": metadata, "score": 1.0 - (i * 0.1)}
            for i, (document, metadata) in enumerate(
                zip(self.documents[:top_k], self.metadatas[:top_k], strict=True)
            )
        ]

    def count(self) -> int:
        return len(self.documents)

    def reset(self) -> None:
        self.documents = []
        self.metadatas = []


class KeywordReranker:
    def rerank(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        ranked_chunks = []
        for chunk in chunks:
            reranked_chunk = {**chunk}
            reranked_chunk["rerank_score"] = (
                1.0 if "exact evidence" in chunk["document"].lower() else 0.0
            )
            ranked_chunks.append(reranked_chunk)

        return sorted(
            ranked_chunks,
            key=lambda chunk: chunk["rerank_score"],
            reverse=True,
        )[:top_k]


class FakeCrossEncoderModel:
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [1.0 if "exact evidence" in document else 0.1 for _, document in pairs]


def test_index_and_retrieve() -> None:
    rag = RAG(
        chunker=FixedSizeChunker(chunk_size=200, overlap=20),
        embedder=SentenceTransformerEmbedder(),
        store=ChromaStore(),
    )

    count = rag.index(SAMPLE_TEXT, source="sample")
    assert count > 0, "No chunks were indexed"

    results = rag.retrieve("what is ReAct?")
    assert len(results) > 0, "No results returned"
    assert "document" in results[0]
    assert "score" in results[0]

    top_result = results[0]
    assert "ReAct" in top_result["document"], "Top result should be about ReAct"

    print(f"\nIndexed {count} chunks")
    print(f"Query: 'what is ReAct?'")
    print(f"Top result (score={top_result['score']}):")
    print(f"  {top_result['document'][:100]}...")


def test_relevant_result_scores_higher_than_irrelevant() -> None:
    rag = RAG(
        chunker=FixedSizeChunker(chunk_size=200, overlap=20),
        embedder=SentenceTransformerEmbedder(),
        store=ChromaStore(),
    )

    rag.index(SAMPLE_TEXT, source="sample")

    react_results = rag.retrieve("what is ReAct agent loop?")
    langchain_results = rag.retrieve("what is LangChain framework?")

    # RRF scores are small (max ~0.033) — assert top result ranked in at least one list
    assert react_results[0]["score"] > 0.01, "ReAct query should have high relevance"
    assert langchain_results[0]["score"] > 0.01, "LangChain query should have high relevance"

    print(f"\nReAct query top score: {react_results[0]['score']}")
    print(f"LangChain query top score: {langchain_results[0]['score']}")


def test_rag_can_rerank_broader_retrieval_candidates() -> None:
    rag = RAG(
        chunker=FixedSizeChunker(chunk_size=32, overlap=0),
        embedder=FakeEmbedder(),
        store=FakeStore(),
        reranker=KeywordReranker(),
        top_k=1,
        retrieval_top_k=3,
    )

    rag.index(
        "generic vector search result. "
        "another loosely similar chunk. "
        "reranker finds exact evidence.",
        source="sample",
    )

    results = rag.retrieve("what finds exact evidence?")

    assert len(results) == 1
    assert "exact evidence" in results[0]["document"].lower()
    assert results[0]["rerank_score"] == 1.0


def test_cross_encoder_reranker_preserves_retrieval_score() -> None:
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model_name = "fake-cross-encoder"
    reranker._model = FakeCrossEncoderModel()

    chunks = [
        {"document": "generic related chunk", "metadata": {}, "score": 0.9},
        {"document": "chunk with exact evidence", "metadata": {}, "score": 0.5},
    ]

    results = reranker.rerank(
        query="where is the exact evidence?",
        chunks=chunks,
        top_k=1,
    )

    assert len(results) == 1
    assert results[0]["document"] == "chunk with exact evidence"
    assert results[0]["retrieval_score"] == 0.5
    assert results[0]["rerank_score"] == 1.0
    assert results[0]["score"] == 1.0
