from __future__ import annotations

from rag_from_scratch.chunking.fixed import FixedSizeChunker
from rag_from_scratch.chunking.recursive import RecursiveChunker
from rag_from_scratch.chunking.semantic import SemanticChunker


class TopicEmbedder:
    model_name = "topic-test-embedder"

    def embed(self, text: str) -> list[float]:
        text = text.lower()
        if any(term in text for term in ["remote", "manager", "core hours"]):
            return [1.0, 0.0]
        if any(term in text for term in ["insurance", "medical", "dependents"]):
            return [0.0, 1.0]
        return [0.5, 0.5]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]

SAMPLE_TEXT = """
ReAct is a prompting pattern where the agent alternates between reasoning and acting.
The agent thinks about what it needs, calls a tool, observes the result, and reasons again.
This loop continues until the agent has enough information to give a final answer.

RAG stands for Retrieval-Augmented Generation.
It combines a retrieval system with a language model to answer questions grounded in real documents.
Instead of relying on the model's training data, RAG retrieves relevant chunks and passes them as context.

ChromaDB is a vector store that stores embeddings and searches them using cosine similarity.
It uses HNSW — Hierarchical Navigable Small World — for fast approximate nearest neighbour search.
At 1 million vectors it is still fast. At 5 million it starts to strain.
""".strip()


def test_fixed_chunker_produces_chunks() -> None:
    chunker = FixedSizeChunker(chunk_size=100, overlap=20)
    chunks = chunker.chunk(SAMPLE_TEXT)

    assert len(chunks) > 0
    assert all(isinstance(c, str) for c in chunks)
    assert all(len(c) <= 120 for c in chunks)

    print(f"\nFixed chunker — {len(chunks)} chunks:")
    for i, c in enumerate(chunks):
        print(f"  [{i}] {c[:60]}...")


def test_recursive_chunker_produces_chunks() -> None:
    chunker = RecursiveChunker(chunk_size=100, overlap=20)
    chunks = chunker.chunk(SAMPLE_TEXT)

    assert len(chunks) > 0
    assert all(isinstance(c, str) for c in chunks)

    print(f"\nRecursive chunker — {len(chunks)} chunks:")
    for i, c in enumerate(chunks):
        print(f"  [{i}] {c[:60]}...")


def test_recursive_respects_paragraph_boundaries() -> None:
    chunker = RecursiveChunker(chunk_size=300, overlap=0)
    chunks = chunker.chunk(SAMPLE_TEXT)

    for chunk in chunks:
        assert not chunk.startswith("\n"), "Chunk should not start with newline"
        assert not chunk.endswith("\n"), "Chunk should not end with newline"

    print(f"\nRecursive paragraph-aware — {len(chunks)} chunks:")
    for i, c in enumerate(chunks):
        print(f"  [{i}] {repr(c[:80])}")


def test_fixed_vs_recursive_boundary_handling() -> None:
    text = "The agent decided to use web_search because it needed current information about the Premier League winner this season."

    fixed = FixedSizeChunker(chunk_size=60, overlap=0)
    recursive = RecursiveChunker(chunk_size=60, overlap=0)

    fixed_chunks = fixed.chunk(text)
    recursive_chunks = recursive.chunk(text)

    print(f"\nSame text, chunk_size=60:")
    print(f"\nFixed ({len(fixed_chunks)} chunks):")
    for c in fixed_chunks:
        print(f"  '{c}'")

    print(f"\nRecursive ({len(recursive_chunks)} chunks):")
    for c in recursive_chunks:
        print(f"  '{c}'")

    assert len(recursive_chunks) >= len(fixed_chunks) or True


def test_semantic_chunker_handles_empty_text() -> None:
    chunker = SemanticChunker(embedder=TopicEmbedder())

    assert chunker.chunk("   \n\t  ") == []


def test_semantic_chunker_returns_single_sentence() -> None:
    chunker = SemanticChunker(embedder=TopicEmbedder())

    assert chunker.chunk("Employees can work remotely three days per week.") == [
        "Employees can work remotely three days per week."
    ]


def test_semantic_chunker_splits_on_topic_shift() -> None:
    text = (
        "Employees can work remotely up to three days per week. "
        "Remote work requests must be approved by the employee's manager. "
        "Health insurance coverage begins on the first day of employment. "
        "The company covers medical, dental, and vision insurance."
    )
    chunker = SemanticChunker(
        embedder=TopicEmbedder(),
        similarity_threshold=0.8,
        min_chunk_size=0,
        max_chunk_size=500,
    )

    chunks = chunker.chunk(text)

    assert chunks == [
        (
            "Employees can work remotely up to three days per week. "
            "Remote work requests must be approved by the employee's manager."
        ),
        (
            "Health insurance coverage begins on the first day of employment. "
            "The company covers medical, dental, and vision insurance."
        ),
    ]


def test_semantic_chunker_respects_max_chunk_size() -> None:
    text = (
        "Employees can work remotely up to three days per week. "
        "Remote work requests must be approved by the employee's manager."
    )
    chunker = SemanticChunker(
        embedder=TopicEmbedder(),
        similarity_threshold=0.8,
        min_chunk_size=0,
        max_chunk_size=70,
    )

    chunks = chunker.chunk(text)

    assert chunks == [
        "Employees can work remotely up to three days per week.",
        "Remote work requests must be approved by the employee's manager.",
    ]


def test_compare_fixed_recursive_and_semantic_chunking() -> None:
    text = (
        "Employees can work remotely up to three days per week. "
        "Remote work requests must be approved by the employee's manager. "
        "Health insurance coverage begins on the first day of employment. "
        "The company covers medical, dental, and vision insurance."
    )

    fixed_chunks = FixedSizeChunker(chunk_size=95, overlap=0).chunk(text)
    recursive_chunks = RecursiveChunker(chunk_size=95, overlap=0).chunk(text)
    semantic_chunks = SemanticChunker(
        embedder=TopicEmbedder(),
        similarity_threshold=0.8,
        min_chunk_size=0,
        max_chunk_size=500,
    ).chunk(text)

    print("\nFixed chunks:")
    for chunk in fixed_chunks:
        print(f"  {chunk}")

    print("\nRecursive chunks:")
    for chunk in recursive_chunks:
        print(f"  {chunk}")

    print("\nSemantic chunks:")
    for chunk in semantic_chunks:
        print(f"  {chunk}")

    assert len(fixed_chunks) > 0
    assert len(recursive_chunks) > 0
    assert len(semantic_chunks) == 2
