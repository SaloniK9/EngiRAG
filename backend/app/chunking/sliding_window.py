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


class SlidingWindowChunker:
    """High-overlap sliding window over sentences (chars) or token spans (tokens)."""

    strategy = "sliding_window"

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

            if chunk_unit == "tokens":
                for text in split_text(
                    segment.content,
                    chunk_size,
                    chunk_overlap,
                    "tokens",
                ):
                    chunks.append(create_chunk(segment, text, self.strategy, ordinal))
                    ordinal += 1
                continue

            sentences = split_sentences(segment.content)
            if len(sentences) <= 1:
                for text in split_text(
                    segment.content,
                    chunk_size,
                    chunk_overlap,
                    chunk_unit,
                ):
                    chunks.append(create_chunk(segment, text, self.strategy, ordinal))
                    ordinal += 1
                continue

            for text in _slide_sentence_windows(
                sentences, chunk_size, chunk_overlap, chunk_unit
            ):
                chunks.append(create_chunk(segment, text, self.strategy, ordinal))
                ordinal += 1

        return chunks


def _slide_sentence_windows(
    sentences: list[str],
    chunk_size: int,
    chunk_overlap: int,
    chunk_unit: ChunkUnit,
) -> list[str]:
    windows: list[str] = []
    start = 0
    while start < len(sentences):
        if measure_text(sentences[start], chunk_unit) > chunk_size:
            windows.extend(split_text(sentences[start], chunk_size, chunk_overlap, chunk_unit))
            start += 1
            continue

        end = start + 1
        while end < len(sentences):
            candidate = " ".join(sentences[start : end + 1])
            if measure_text(candidate, chunk_unit) > chunk_size:
                break
            end += 1

        windows.append(" ".join(sentences[start:end]))
        if end >= len(sentences):
            break

        if chunk_overlap == 0:
            start = end
            continue

        overlap_start = end
        while overlap_start > start + 1:
            candidate_overlap = " ".join(sentences[overlap_start - 1 : end])
            if measure_text(candidate_overlap, chunk_unit) > chunk_overlap:
                break
            overlap_start -= 1
        start = overlap_start if overlap_start < end else end
    return windows
