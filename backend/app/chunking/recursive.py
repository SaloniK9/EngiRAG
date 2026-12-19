from typing import Any

from app.chunking.base import (
    ChunkUnit,
    chunk_table_rows,
    create_chunk,
    measure_text,
    split_text,
    tail_text,
    validate_sizes,
)
from app.domain import Chunk, DocumentSegment


class RecursiveChunker:
    """Split document segments recursively along hierarchical boundaries."""

    strategy = "recursive"
    separators = ("\n\n", "\n", ". ", " ", "")

    def chunk(
        self,
        segments: list[DocumentSegment],
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        chunk_unit: ChunkUnit = "chars",
        **options: Any,
    ) -> list[Chunk]:
        validate_sizes(chunk_size, chunk_overlap)
        chunks: list[Chunk] = []
        ordinal = 0
        content_limit = chunk_size - chunk_overlap
        for segment in segments:
            if segment.metadata.get("content_type") == "table":
                table_chunks = chunk_table_rows(
                    segment,
                    chunk_size,
                    chunk_overlap,
                    self.strategy,
                    ordinal,
                    chunk_unit,
                )
                chunks.extend(table_chunks)
                ordinal += len(table_chunks)
                continue
            parts = _split_recursively(
                segment.content,
                content_limit,
                self.separators,
                chunk_unit,
            )
            previous = ""
            for part in parts:
                overlap = tail_text(previous, chunk_overlap, chunk_unit)
                text = overlap + part
                while overlap and measure_text(text, chunk_unit) > chunk_size:
                    overlap = tail_text(overlap, max(0, chunk_overlap - 1), chunk_unit)
                    text = overlap + part
                chunks.append(create_chunk(segment, text, self.strategy, ordinal))
                ordinal += 1
                previous = text
        return chunks


def _split_recursively(
    text: str,
    limit: int,
    separators: tuple[str, ...],
    chunk_unit: ChunkUnit = "chars",
) -> list[str]:
    if measure_text(text, chunk_unit) <= limit:
        return [text.strip()] if text.strip() else []
    if not separators:
        return split_text(text, limit, 0, chunk_unit)

    separator = separators[0]
    if not separator:
        parts = split_text(text, limit, 0, chunk_unit)
    else:
        parts = text.split(separator)
        if len(parts) == 1:
            return _split_recursively(text, limit, separators[1:], chunk_unit)
        parts = [
            part + (separator if index < len(parts) - 1 else "")
            for index, part in enumerate(parts)
        ]

    merged: list[str] = []
    current = ""
    for part in parts:
        if measure_text(part, chunk_unit) > limit:
            if current.strip():
                merged.append(current.strip())
                current = ""
            merged.extend(_split_recursively(part, limit, separators[1:], chunk_unit))
            continue
        if current and measure_text(current + part, chunk_unit) > limit:
            merged.append(current.strip())
            current = ""
        current += part
    if current.strip():
        merged.append(current.strip())
    return merged
