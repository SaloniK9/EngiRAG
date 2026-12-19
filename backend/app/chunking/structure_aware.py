import re
from typing import Any

from app.chunking.base import (
    ChunkUnit,
    chunk_table_rows,
    create_chunk,
    group_units_by_size,
    measure_text,
    split_sentences,
    validate_sizes,
)
from app.domain import Chunk, DocumentSegment

_MARKDOWN_HEADING = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*$")
_NUMBERED_HEADING = re.compile(r"^\s*(\d+(?:\.\d+)*)[.)]?\s+\S")
_TABLE_CAPTION = re.compile(r"^\s*table(?:\s+\d+)?\s*:", re.IGNORECASE)


class StructureAwareChunker:
    """Split along headings, sections, and table blocks while keeping tables intact."""

    strategy = "structure_aware"

    def chunk(
        self,
        segments: list[DocumentSegment],
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        chunk_unit: ChunkUnit = "chars",
        **options: Any,
    ) -> list[Chunk]:
        effective_size = int(options.get("max_chunk_size", chunk_size))
        preserve_tables = bool(options.get("preserve_tables", True))
        validate_sizes(effective_size, chunk_overlap)
        chunks: list[Chunk] = []
        ordinal = 0

        for segment in segments:
            if segment.metadata.get("content_type") == "table" and preserve_tables:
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

            blocks = _extract_structural_blocks(
                segment.content,
                segment.section_heading,
                detect_tables=preserve_tables,
            )
            for block_kind, heading, hierarchy, block_text in blocks:
                if block_kind == "table" and preserve_tables:
                    if measure_text(block_text, chunk_unit) <= effective_size:
                        metadata = {
                            **segment.metadata,
                            "content_type": "table",
                            "preserve_tables": preserve_tables,
                            **({"section_hierarchy": hierarchy} if hierarchy else {}),
                        }
                        chunks.append(
                            create_chunk(
                                segment,
                                block_text,
                                self.strategy,
                                ordinal,
                                section_heading=heading,
                                metadata=metadata,
                            )
                        )
                        ordinal += 1
                    else:
                        table_segment = DocumentSegment(
                            document_id=segment.document_id,
                            document_name=segment.document_name,
                            content=block_text,
                            page_number=segment.page_number,
                            section_heading=heading,
                            source_location=segment.source_location,
                            metadata={
                                **segment.metadata,
                                "content_type": "table",
                                "preserve_tables": preserve_tables,
                                **({"section_hierarchy": hierarchy} if hierarchy else {}),
                            },
                        )
                        table_chunks = chunk_table_rows(
                            table_segment,
                            effective_size,
                            chunk_overlap,
                            self.strategy,
                            ordinal,
                            chunk_unit,
                        )
                        chunks.extend(table_chunks)
                        ordinal += len(table_chunks)
                    continue

                metadata = {
                    **segment.metadata,
                    "preserve_tables": preserve_tables,
                    **({"section_hierarchy": hierarchy} if hierarchy else {}),
                }
                if measure_text(block_text, chunk_unit) <= effective_size:
                    chunks.append(
                        create_chunk(
                            segment,
                            block_text,
                            self.strategy,
                            ordinal,
                            section_heading=heading,
                            metadata=metadata,
                        )
                    )
                    ordinal += 1
                    continue

                sentences = split_sentences(block_text)
                for text in group_units_by_size(
                    sentences,
                    effective_size,
                    chunk_overlap,
                    chunk_unit,
                    separator=" ",
                ):
                    chunks.append(
                        create_chunk(
                            segment,
                            text,
                            self.strategy,
                            ordinal,
                            section_heading=heading,
                            metadata=metadata,
                        )
                    )
                    ordinal += 1

        return chunks


def _extract_structural_blocks(
    text: str,
    initial_heading: str | None,
    *,
    detect_tables: bool = True,
) -> list[tuple[str, str | None, list[str], str]]:
    lines = text.splitlines()
    blocks: list[tuple[str, str | None, list[str], str]] = []
    current_heading = initial_heading
    hierarchy: list[str] = [initial_heading] if initial_heading else []
    prose_lines: list[str] = []

    def flush_prose() -> None:
        joined = "\n".join(prose_lines).strip()
        if joined:
            blocks.append(("prose", current_heading, list(hierarchy), joined))
        prose_lines.clear()

    index = 0
    while index < len(lines):
        raw_line = lines[index]
        stripped = raw_line.strip()

        if not stripped:
            if prose_lines and prose_lines[-1] != "":
                prose_lines.append("")
            index += 1
            continue

        # Detect inline table blocks (pipe-delimited rows, optionally preceded by a Table: caption).
        is_caption_with_table = (
            _TABLE_CAPTION.match(stripped)
            and index + 1 < len(lines)
            and "|" in lines[index + 1]
        )
        if detect_tables and ("|" in stripped or is_caption_with_table):
            table_lines: list[str] = []
            if is_caption_with_table:
                table_lines.append(stripped)
                index += 1
            while index < len(lines) and "|" in lines[index]:
                row = lines[index].strip()
                if row:
                    table_lines.append(row)
                index += 1
            if len(table_lines) >= 2 or (len(table_lines) == 1 and "|" in table_lines[0]):
                flush_prose()
                blocks.append(
                    ("table", current_heading, list(hierarchy), "\n".join(table_lines))
                )
                continue

        heading_level, heading_text = _parse_heading(stripped)
        if heading_text is not None:
            flush_prose()
            current_heading = heading_text
            if heading_level <= 1:
                hierarchy = [heading_text]
            else:
                hierarchy = [*hierarchy[: heading_level - 1], heading_text]
            prose_lines.append(stripped)
            index += 1
            continue

        prose_lines.append(stripped)
        index += 1

    flush_prose()
    return blocks


def _parse_heading(line: str) -> tuple[int, str | None]:
    markdown_match = _MARKDOWN_HEADING.match(line)
    if markdown_match:
        return len(markdown_match.group(1)), markdown_match.group(2).strip()

    if len(line) > 120 or len(line.split()) > 16:
        return 0, None

    numbered_match = _NUMBERED_HEADING.match(line)
    if numbered_match:
        depth = numbered_match.group(1).count(".") + 1
        return depth, line

    letters = [character for character in line if character.isalpha()]
    if letters and len(letters) >= 3 and all(character.isupper() for character in letters):
        return 1, line

    return 0, None
