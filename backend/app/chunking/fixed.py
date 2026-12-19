from typing import Any

from app.chunking.base import (
    ChunkUnit,
    chunk_table_rows,
    create_chunk,
    split_text,
    validate_sizes,
)
from app.domain import Chunk, DocumentSegment

_validate_sizes = validate_sizes


class FixedSizeChunker:
    """Split document segments into fixed character or token windows."""

    strategy = "fixed"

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
            for text in split_text(
                segment.content,
                chunk_size,
                chunk_overlap,
                chunk_unit,
            ):
                chunks.append(create_chunk(segment, text, self.strategy, ordinal))
                ordinal += 1
        return chunks
