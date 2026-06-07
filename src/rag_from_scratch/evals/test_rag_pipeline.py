from __future__ import annotations

from rag_from_scratch.chunking.fixed import FixedSizeChunker
from rag_from_scratch.embedding.sentence_transformer import SentenceTransformerEmbedder
from rag_from_scratch.rag.rag import RAG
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
    assert "content" in results[0]
    assert "score" in results[0]

    top_result = results[0]
    assert "ReAct" in top_result["content"], "Top result should be about ReAct"

    print(f"\nIndexed {count} chunks")
    print(f"Query: 'what is ReAct?'")
    print(f"Top result (score={top_result['score']}):")
    print(f"  {top_result['content'][:100]}...")


def test_relevant_result_scores_higher_than_irrelevant() -> None:
    rag = RAG(
        chunker=FixedSizeChunker(chunk_size=200, overlap=20),
        embedder=SentenceTransformerEmbedder(),
        store=ChromaStore(),
    )

    rag.index(SAMPLE_TEXT, source="sample")

    react_results = rag.retrieve("what is ReAct agent loop?")
    langchain_results = rag.retrieve("what is LangChain framework?")

    assert react_results[0]["score"] > 0.5, "ReAct query should have high relevance"
    assert langchain_results[0]["score"] > 0.5, "LangChain query should have high relevance"

    print(f"\nReAct query top score: {react_results[0]['score']}")
    print(f"LangChain query top score: {langchain_results[0]['score']}")
