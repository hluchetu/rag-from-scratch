from __future__ import annotations

from rag_from_scratch.chunking.interface import ChunkingStrategy
from rag_from_scratch.chunking.recursive import RecursiveChunker
from rag_from_scratch.llm.interface import LLMClient

CONTEXT_PROMPT = """\
<document>
{document}
</document>

Here is the chunk we want to situate within the whole document:
<chunk>
{chunk}
</chunk>

Please give a short succinct context to situate this chunk within the overall document \
for the purposes of improving search retrieval of the chunk. \
Answer only with the succinct context and nothing else."""


class ContextualChunker:
    """Wraps any base chunker and enriches each chunk with document-level context.

    The LLM reads the full document + each chunk and generates a short context
    sentence that is prepended to the chunk before embedding. This ensures that
    isolated chunks carry enough context to be retrieved accurately.

    DeepSeek (and most LLM APIs) automatically cache repeated prompt prefixes,
    so the full document is only billed once across all chunk calls.
    """

    def __init__(
        self,
        llm: LLMClient,
        base_chunker: ChunkingStrategy | None = None,
    ) -> None:
        self.llm = llm
        self.base_chunker = base_chunker or RecursiveChunker()

    def chunk(self, text: str) -> list[str]:
        raw_chunks = self.base_chunker.chunk(text)
        return [self._enrich(document=text, chunk=chunk) for chunk in raw_chunks]

    def _enrich(self, document: str, chunk: str) -> str:
        prompt = CONTEXT_PROMPT.format(document=document, chunk=chunk)
        context = self.llm.complete(prompt).strip()
        return f"{context}\n\n{chunk}"
