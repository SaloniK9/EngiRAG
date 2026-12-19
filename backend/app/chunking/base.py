from collections.abc import Sequence
from functools import lru_cache
import hashlib
import math
import re
from typing import Any, Literal, Protocol

from app.domain import Chunk, DocumentSegment

ChunkUnit = Literal["chars", "tokens"]
ChunkingStrategy = Literal[
    "fixed",
    "recursive",
    "sentence",
    "structure_aware",
    "sliding_window",
    "semantic",
    "parent_child",
    "sentence_window",
    "contextual",
]

_ABBREVIATIONS = frozenset(
    {
        "fig.",
        "eq.",
        "no.",
        "ref.",
        "sec.",
        "tab.",
        "vol.",
        "approx.",
        "e.g.",
        "i.e.",
        "vs.",
        "etc.",
        "dr.",
        "mr.",
        "ms.",
        "mrs.",
        "prof.",
        "inc.",
        "ltd.",
    }
)
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
_PARAGRAPH_SPLIT_PATTERN = re.compile(r"\n\s*\n+")
_SPEC_LINE_PATTERN = re.compile(r"^(?:[-*•]\s+|\d+[.)]\s+|[^:\n]{1,60}:\s+\S)")


class Chunker(Protocol):
    strategy: str

    def chunk(
        self,
        segments: list[DocumentSegment],
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        chunk_unit: ChunkUnit = "chars",
        **options: Any,
    ) -> list[Chunk]: ...


def validate_sizes(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between zero and chunk_size - 1.")


def create_chunk(
    segment: DocumentSegment,
    text: str,
    strategy: str,
    ordinal: int,
    *,
    section_heading: str | None = None,
    source_location: str | None = None,
    metadata: dict[str, Any] | None = None,
    parent_id: str | None = None,
    parent_content: str | None = None,
    raw_content: str | None = None,
) -> Chunk:
    resolved_heading = (
        section_heading if section_heading is not None else segment.section_heading
    )
    resolved_location = (
        source_location if source_location is not None else segment.source_location
    )
    resolved_metadata = (
        dict(metadata) if metadata is not None else dict(segment.metadata)
    )
    parts = [
        segment.document_id,
        str(segment.page_number or ""),
        resolved_heading or "",
        strategy,
        str(ordinal),
        text,
    ]
    if parent_id:
        parts.append(parent_id)
    stable_source = "|".join(parts)
    chunk_id = hashlib.sha256(stable_source.encode("utf-8")).hexdigest()[:20]
    return Chunk(
        id=chunk_id,
        document_id=segment.document_id,
        document_name=segment.document_name,
        content=text,
        page_number=segment.page_number,
        section_heading=resolved_heading,
        source_location=resolved_location,
        chunking_strategy=strategy,
        metadata=resolved_metadata,
        parent_id=parent_id,
        parent_content=parent_content,
        raw_content=raw_content,
        ordinal=ordinal,
    )


def chunk_table_rows(
    segment: DocumentSegment,
    chunk_size: int,
    chunk_overlap: int,
    strategy: str,
    ordinal_start: int,
    chunk_unit: ChunkUnit = "chars",
    *,
    parent_id: str | None = None,
    parent_content: str | None = None,
) -> list[Chunk]:
    rows = [line.strip() for line in segment.content.splitlines() if line.strip()]
    if not rows:
        return []

    header_count = (
        2 if rows[0].casefold().startswith("table") and len(rows) > 1 else 1
    )
    header = rows[:header_count]
    data_rows = rows[header_count:]
    if chunk_unit == "tokens":
        _validate_table_token_sizes(header, data_rows, chunk_size)
    groups: list[list[str]] = []
    current: list[str] = []
    for row in data_rows:
        candidate = "\n".join([*header, *current, row])
        if current and measure_text(candidate, chunk_unit) > chunk_size:
            groups.append(current)
            current = []
        current.append(row)
    if current:
        groups.append(current)
    if not groups:
        groups = [[]]

    chunks: list[Chunk] = []
    previous_rows: list[str] = []
    for index, group in enumerate(groups):
        prefix: list[str] = []
        if index and chunk_overlap:
            for row in reversed(previous_rows):
                candidate_prefix = [row, *prefix]
                if (
                    measure_text("\n".join(candidate_prefix), chunk_unit)
                    > chunk_overlap
                ):
                    break
                prefix.insert(0, row)
        while (
            prefix
            and measure_text("\n".join([*header, *prefix, *group]), chunk_unit)
            > chunk_size
        ):
            prefix.pop(0)
        text = "\n".join([*header, *prefix, *group])
        chunks.append(
            create_chunk(
                segment,
                text,
                strategy,
                ordinal_start + len(chunks),
                parent_id=parent_id,
                parent_content=parent_content,
            )
        )
        previous_rows = [*prefix, *group]
    return chunks


def measure_text(text: str, chunk_unit: ChunkUnit) -> int:
    if chunk_unit == "chars":
        return len(text)
    return len(_encoding().encode(text, disallowed_special=()))


def split_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    chunk_unit: ChunkUnit,
) -> list[str]:
    if chunk_unit == "chars":
        if not text.strip():
            return []
        step = chunk_size - chunk_overlap
        chunks: list[str] = []
        for start in range(0, len(text), step):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append(piece)
            if start + chunk_size >= len(text):
                break
        return chunks

    encoding = _encoding()
    tokens = encoding.encode(text, disallowed_special=())
    if not tokens:
        return []

    byte_offsets = {0: 0}
    byte_position = 0
    for character_index, character in enumerate(text, start=1):
        byte_position += len(character.encode("utf-8"))
        byte_offsets[byte_position] = character_index

    token_boundaries: list[tuple[int, int]] = [(0, 0)]
    byte_position = 0
    for token_index, token in enumerate(tokens, start=1):
        byte_position += len(encoding.decode_single_token_bytes(token))
        character_index = byte_offsets.get(byte_position)
        if character_index is not None:
            token_boundaries.append((token_index, character_index))

    chunks = []
    start_index = 0
    start_character = 0
    while start_index < len(tokens):
        max_end = min(start_index + chunk_size, len(tokens))
        candidates = [
            boundary
            for boundary in token_boundaries
            if start_index < boundary[0] <= max_end
        ]
        if not candidates:
            candidates = [
                boundary for boundary in token_boundaries if boundary[0] > start_index
            ][:1]
        end_index, end_character = candidates[-1]
        chunk_text = text[start_character:end_character]
        while (
            measure_text(chunk_text, "tokens") > chunk_size
            and len(candidates) > 1
        ):
            candidates.pop()
            end_index, end_character = candidates[-1]
            chunk_text = text[start_character:end_character]
        if measure_text(chunk_text, "tokens") > chunk_size:
            raise ValueError(
                "chunk_size is too small to fit the next complete Unicode character "
                "within the requested token limit."
            )
        chunk_text = chunk_text.strip()
        if chunk_text:
            chunks.append(chunk_text)
        if end_index >= len(tokens):
            break
        target_index = max(start_index + 1, end_index - chunk_overlap)
        next_boundary = next(
            (
                boundary
                for boundary in token_boundaries
                if target_index <= boundary[0] <= end_index
            ),
            (end_index, end_character),
        )
        start_index, start_character = next_boundary
    return chunks


def tail_text(text: str, size: int, chunk_unit: ChunkUnit) -> str:
    if size == 0:
        return ""
    if chunk_unit == "chars":
        return text[-size:]
    chunks = split_text(text, size, 0, "tokens")
    return chunks[-1] if chunks else ""


def split_sentences(text: str) -> list[str]:
    """Split text into sentences across paragraphs while preserving engineering values."""
    stripped = text.strip()
    if not stripped:
        return []

    sentences: list[str] = []
    for paragraph in _PARAGRAPH_SPLIT_PATTERN.split(stripped):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
        if len(lines) > 1 and all(_SPEC_LINE_PATTERN.match(line) for line in lines):
            sentences.extend(lines)
            continue
        raw_parts = _SENTENCE_SPLIT_PATTERN.split(paragraph)
        merged: list[str] = []
        for part in raw_parts:
            part = part.strip()
            if not part:
                continue
            if merged and _ends_with_abbreviation(merged[-1]):
                merged[-1] = f"{merged[-1]} {part}"
            else:
                merged.append(part)
        if len(merged) == 1 and len(lines) > 1 and not re.search(r"[.!?]$", lines[0]):
            sentences.extend(lines)
        else:
            sentences.extend(merged)
    return sentences


def group_units_by_size(
    units: Sequence[str],
    chunk_size: int,
    chunk_overlap: int,
    chunk_unit: ChunkUnit,
    separator: str = " ",
) -> list[str]:
    """Pack ordered text units (e.g., sentences) into chunks respecting size and overlap."""
    chunks: list[str] = []
    current: list[str] = []

    for unit in units:
        cleaned = unit.strip()
        if not cleaned:
            continue
        if measure_text(cleaned, chunk_unit) > chunk_size:
            if current:
                chunks.append(separator.join(current))
                current = []
            chunks.extend(split_text(cleaned, chunk_size, chunk_overlap, chunk_unit))
            continue

        candidate = separator.join([*current, cleaned])
        if current and measure_text(candidate, chunk_unit) > chunk_size:
            chunks.append(separator.join(current))
            overlap_units: list[str] = []
            if chunk_overlap > 0:
                for previous in reversed(current):
                    test_overlap = separator.join([previous, *overlap_units])
                    if measure_text(test_overlap, chunk_unit) > chunk_overlap:
                        break
                    overlap_units.insert(0, previous)
                while (
                    overlap_units
                    and measure_text(
                        separator.join([*overlap_units, cleaned]), chunk_unit
                    )
                    > chunk_size
                ):
                    overlap_units.pop(0)
            current = [*overlap_units, cleaned]
        else:
            current.append(cleaned)

    if current:
        chunks.append(separator.join(current))
    return chunks


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("Embedding dimensions do not match.")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def _ends_with_abbreviation(text: str) -> bool:
    last_token = text.rsplit(maxsplit=1)[-1].casefold()
    return last_token in _ABBREVIATIONS


@lru_cache(maxsize=1)
def _encoding():
    try:
        import tiktoken
    except ImportError as error:
        raise ValueError(
            "Token chunking requires the tiktoken package. Install backend requirements."
        ) from error
    return tiktoken.get_encoding("cl100k_base")


def _validate_table_token_sizes(
    header: list[str],
    rows: list[str],
    chunk_size: int,
) -> None:
    if measure_text("\n".join(header), "tokens") > chunk_size:
        raise ValueError("chunk_size is too small to fit a table header in one chunk.")
    if any(measure_text(row, "tokens") > chunk_size for row in rows):
        raise ValueError("chunk_size is too small to fit a complete table row.")
