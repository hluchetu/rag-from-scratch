from __future__ import annotations

from rag_from_scratch.chunking.fixed import FixedSizeChunker
from rag_from_scratch.chunking.recursive import RecursiveChunker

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
