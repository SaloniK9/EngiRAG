import hashlib
from typing import Any

from app.chunking.base import (
    ChunkUnit,
    chunk_table_rows,
    create_chunk,
    validate_sizes,
)
from app.chunking.recursive import RecursiveChunker
from app.domain import Chunk, DocumentSegment


class ParentChildChunker:
    """Index smaller child chunks while preserving larger parent context in SQLite."""

    strategy = "parent_child"

    def chunk(
        self,
        segments: list[DocumentSegment],
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        chunk_unit: ChunkUnit = "chars",
        **options: Any,
    ) -> list[Chunk]:
        child_size = int(
            options["child_chunk_size"]
            if options.get("child_chunk_size") is not None
            else chunk_size
        )
        child_overlap = int(
            options["child_overlap"]
            if options.get("child_overlap") is not None
            else chunk_overlap
        )
        validate_sizes(child_size, child_overlap)
        raw_parent_size = options.get("parent_chunk_size")
        parent_chunk_size = (
            int(raw_parent_size) if raw_parent_size is not None else child_size * 3
        )
        if parent_chunk_size <= child_size:
            raise ValueError(
                "parent_chunk_size must be greater than child_chunk_size."
            )

        recursive = RecursiveChunker()
        chunks: list[Chunk] = []
        ordinal = 0
        parent_ordinal = 0

        for segment in segments:
            if segment.metadata.get("content_type") == "table":
                parent_chunks = chunk_table_rows(
                    segment,
                    parent_chunk_size,
                    0,
                    self.strategy,
                    parent_ordinal,
                    chunk_unit,
                )
            else:
                parent_chunks = recursive.chunk(
                    [segment],
                    parent_chunk_size,
                    0,
                    chunk_unit,
                )

            for parent in parent_chunks:
                parent_id = hashlib.sha256(
                    f"{segment.document_id}|parent|{parent_ordinal}|{parent.content}".encode(
                        "utf-8"
                    )
                ).hexdigest()[:20]
                parent_ordinal += 1
                parent_segment = DocumentSegment(
                    document_id=segment.document_id,
                    document_name=segment.document_name,
                    content=parent.content,
                    page_number=parent.page_number,
                    section_heading=parent.section_heading,
                    source_location=parent.source_location,
                    metadata=dict(segment.metadata),
                )
                child_metadata = {
                    **segment.metadata,
                    "parent_chunk_size": parent_chunk_size,
                }
                if segment.metadata.get("content_type") == "table":
                    child_chunks = chunk_table_rows(
                        parent_segment,
                        child_size,
                        child_overlap,
                        self.strategy,
                        ordinal,
                        chunk_unit,
                        parent_id=parent_id,
                        parent_content=parent.content,
                    )
                    for child in child_chunks:
                        chunks.append(
                            create_chunk(
                                parent_segment,
                                child.content,
                                self.strategy,
                                ordinal,
                                metadata=child_metadata,
                                parent_id=parent_id,
                                parent_content=parent.content,
                            )
                        )
                        ordinal += 1
                else:
                    child_chunks = recursive.chunk(
                        [parent_segment],
                        child_size,
                        child_overlap,
                        chunk_unit,
                    )
                    for child in child_chunks:
                        chunks.append(
                            create_chunk(
                                parent_segment,
                                child.content,
                                self.strategy,
                                ordinal,
                                metadata=child_metadata,
                                parent_id=parent_id,
                                parent_content=parent.content,
                            )
                        )
                        ordinal += 1

        return chunks
