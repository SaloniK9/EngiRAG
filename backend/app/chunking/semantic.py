from typing import Any

from app.chunking.base import (
    ChunkUnit,
    chunk_table_rows,
    cosine_similarity,
    create_chunk,
    measure_text,
    split_sentences,
    split_text,
    validate_sizes,
)
from app.domain import Chunk, DocumentSegment
from app.embeddings.ollama import OllamaClient, OllamaUnavailableError


class SemanticChunker:
    """Group sentences by cosine similarity of Ollama embeddings, splitting below threshold."""

    strategy = "semantic"

    def __init__(
        self,
        ollama: OllamaClient | None = None,
        similarity_threshold: float = 0.75,
    ) -> None:
        self.ollama = ollama
        self.similarity_threshold = similarity_threshold

    def chunk(
        self,
        segments: list[DocumentSegment],
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        chunk_unit: ChunkUnit = "chars",
        **options: Any,
    ) -> list[Chunk]:
        effective_size = int(options.get("max_chunk_size", chunk_size))
        validate_sizes(effective_size, chunk_overlap)
        threshold = float(options.get("similarity_threshold", self.similarity_threshold))
        if not 0.0 < threshold <= 1.0:
            raise ValueError(
                "similarity_threshold must be greater than 0.0 and at most 1.0."
            )
        if self.ollama is None:
            raise OllamaUnavailableError(
                "Ollama client is required for semantic chunking."
            )

        chunks: list[Chunk] = []
        ordinal = 0
        for segment in segments:
            if segment.metadata.get("content_type") == "table":
                table_chunks = chunk_table_rows(
                    segment,
                    effective_size,
                    chunk_overlap,
                    self.strategy,
                    ordinal,
                    chunk_unit,
                )
                chunks.extend(table_chunks)
                ordinal += len(table_chunks)
                continue

            sentences = split_sentences(segment.content)
            if not sentences:
                continue

            vectors = self.ollama.embed(sentences)
            if len(vectors) != len(sentences):
                raise OllamaUnavailableError(
                    "Ollama returned an unexpected number of sentence embeddings."
                )

            groups = _group_by_similarity(
                sentences,
                vectors,
                threshold=threshold,
                chunk_size=effective_size,
                chunk_overlap=chunk_overlap,
                chunk_unit=chunk_unit,
            )
            metadata = {**segment.metadata, "similarity_threshold": threshold}
            for text in groups:
                chunks.append(
                    create_chunk(
                        segment,
                        text,
                        self.strategy,
                        ordinal,
                        metadata=metadata,
                    )
                )
                ordinal += 1
        return chunks


def _group_by_similarity(
    sentences: list[str],
    vectors: list[list[float]],
    *,
    threshold: float,
    chunk_size: int,
    chunk_overlap: int,
    chunk_unit: ChunkUnit,
) -> list[str]:
    groups: list[str] = []
    current: list[str] = []

    def flush_current() -> None:
        if not current:
            return
        joined = " ".join(current).strip()
        if joined:
            if measure_text(joined, chunk_unit) <= chunk_size:
                groups.append(joined)
            else:
                groups.extend(split_text(joined, chunk_size, chunk_overlap, chunk_unit))
        current.clear()

    for index, sentence in enumerate(sentences):
        if measure_text(sentence, chunk_unit) > chunk_size:
            flush_current()
            groups.extend(split_text(sentence, chunk_size, chunk_overlap, chunk_unit))
            continue

        if not current:
            current.append(sentence)
            continue

        similarity = cosine_similarity(vectors[index - 1], vectors[index])
        if similarity < threshold:
            flush_current()
            current.append(sentence)
            continue

        candidate = " ".join([*current, sentence])
        if measure_text(candidate, chunk_unit) > chunk_size:
            previous = list(current)
            flush_current()
            if chunk_overlap > 0:
                overlap_units: list[str] = []
                for prev in reversed(previous):
                    test_overlap = " ".join([prev, *overlap_units])
                    if measure_text(test_overlap, chunk_unit) > chunk_overlap:
                        break
                    overlap_units.insert(0, prev)
                while (
                    overlap_units
                    and measure_text(" ".join([*overlap_units, sentence]), chunk_unit)
                    > chunk_size
                ):
                    overlap_units.pop(0)
                current.extend(overlap_units)
            current.append(sentence)
        else:
            current.append(sentence)

    flush_current()
    return groups
