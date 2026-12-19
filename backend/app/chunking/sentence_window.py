from typing import Any

from app.chunking.base import (
    ChunkUnit,
    chunk_table_rows,
    create_chunk,
    measure_text,
    split_sentences,
    split_text,
    validate_sizes,
)
from app.domain import Chunk, DocumentSegment


class SentenceWindowChunker:
    """Index individual sentences and retain window metadata for retrieval expansion."""

    strategy = "sentence_window"

    def __init__(self, window_size: int = 2) -> None:
        self.window_size = window_size

    def chunk(
        self,
        segments: list[DocumentSegment],
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        chunk_unit: ChunkUnit = "chars",
        **options: Any,
    ) -> list[Chunk]:
        validate_sizes(chunk_size, chunk_overlap)
        window_size = int(options.get("window_size", self.window_size))
        if window_size < 1:
            raise ValueError("window_size must be at least 1 sentence.")

        chunks: list[Chunk] = []
        ordinal = 0
        sentence_index = 0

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

            for sentence in split_sentences(segment.content):
                parts = (
                    [sentence]
                    if measure_text(sentence, chunk_unit) <= chunk_size
                    else split_text(sentence, chunk_size, chunk_overlap, chunk_unit)
                )
                for part in parts:
                    metadata = {
                        **segment.metadata,
                        "window_size": window_size,
                        "sentence_index": sentence_index,
                    }
                    chunks.append(
                        create_chunk(
                            segment,
                            part,
                            self.strategy,
                            ordinal,
                            metadata=metadata,
                        )
                    )
                    ordinal += 1
                    sentence_index += 1

        return chunks
