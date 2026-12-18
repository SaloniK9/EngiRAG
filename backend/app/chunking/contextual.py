from typing import Any

from app.chunking.base import ChunkUnit, create_chunk, validate_sizes
from app.chunking.recursive import RecursiveChunker
from app.domain import Chunk, DocumentSegment
from app.embeddings.ollama import OllamaClient, OllamaUnavailableError


class ContextualChunker:
    """Prepend an Ollama-generated situating context to each chunk while storing raw text."""

    strategy = "contextual"

    def __init__(self, ollama: OllamaClient | None = None) -> None:
        self.ollama = ollama

    def chunk(
        self,
        segments: list[DocumentSegment],
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        chunk_unit: ChunkUnit = "chars",
        **options: Any,
    ) -> list[Chunk]:
        validate_sizes(chunk_size, chunk_overlap)
        mode = str(options.get("context_prompt_mode", "summary"))
        if mode not in {"summary", "detailed", "off"}:
            raise ValueError(
                "context_prompt_mode must be 'summary', 'detailed', or 'off'."
            )
        if mode != "off" and self.ollama is None:
            raise OllamaUnavailableError(
                "Ollama client is required for contextual chunking."
            )

        base_chunks = RecursiveChunker().chunk(
            segments, chunk_size, chunk_overlap, chunk_unit
        )
        if not base_chunks:
            return []

        document_excerpt = _build_document_excerpt(segments)
        chunks: list[Chunk] = []
        for ordinal, base_chunk in enumerate(base_chunks):
            if mode == "off":
                context_summary = ""
                contextualized = base_chunk.content
            else:
                prompt = _build_context_prompt(base_chunk, document_excerpt, mode)
                assert self.ollama is not None
                context_summary = self.ollama.generate(prompt).strip()
                contextualized = (
                    f"{context_summary}\n\n{base_chunk.content}"
                    if context_summary
                    else base_chunk.content
                )
            segment = DocumentSegment(
                document_id=base_chunk.document_id,
                document_name=base_chunk.document_name,
                content=base_chunk.content,
                page_number=base_chunk.page_number,
                section_heading=base_chunk.section_heading,
                source_location=base_chunk.source_location,
                metadata=dict(base_chunk.metadata),
            )
            chunks.append(
                create_chunk(
                    segment,
                    contextualized,
                    self.strategy,
                    ordinal,
                    metadata={
                        **base_chunk.metadata,
                        "context_prompt_mode": mode,
                        "context_summary": context_summary,
                        "raw_content": base_chunk.content,
                    },
                    raw_content=base_chunk.content,
                )
            )
        return chunks


def _build_document_excerpt(segments: list[DocumentSegment], max_chars: int = 2000) -> str:
    combined = "\n\n".join(segment.content for segment in segments if segment.content.strip())
    if len(combined) <= max_chars:
        return combined
    return combined[:max_chars].rstrip() + "..."


def _build_context_prompt(chunk: Chunk, document_excerpt: str, mode: str) -> str:
    instruction = (
        "Provide a concise 1-2 sentence context situating this engineering chunk within "
        "its document. Preserve exact part numbers, specifications, values, and units. "
        "Output only the short context."
        if mode == "summary"
        else "Provide a technical 2-3 sentence situating context covering the component, "
        "section role, operating conditions, and exact engineering values/units. "
        "Output only the context."
    )
    return (
        f"{instruction}\n\n"
        f"Document: {chunk.document_name}\n"
        f"Section: {chunk.section_heading or 'N/A'}\n"
        f"Page: {chunk.page_number or 'N/A'}\n"
        f"Document excerpt:\n{document_excerpt}\n\n"
        f"Chunk:\n{chunk.content}\n\nContext:"
    )
