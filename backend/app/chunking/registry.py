from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.chunking.base import ChunkUnit, Chunker, ChunkingStrategy, validate_sizes
from app.chunking.contextual import ContextualChunker
from app.chunking.fixed import FixedSizeChunker
from app.chunking.parent_child import ParentChildChunker
from app.chunking.recursive import RecursiveChunker
from app.chunking.semantic import SemanticChunker
from app.chunking.sentence import SentenceChunker
from app.chunking.sentence_window import SentenceWindowChunker
from app.chunking.sliding_window import SlidingWindowChunker
from app.chunking.structure_aware import StructureAwareChunker

STRATEGY_METADATA: dict[ChunkingStrategy, dict[str, Any]] = {
    "fixed": {
        "label": "Fixed size",
        "description": "Splits text into fixed character or token windows (~15% default overlap) while keeping table rows intact.",
        "requires_ollama": False,
        "supports_unit": True,
        "parameters": ["chunk_size", "chunk_overlap"],
        "defaults": {
            "chars": {"chunk_size": 1000, "chunk_overlap": 150},
            "tokens": {"chunk_size": 256, "chunk_overlap": 50},
        },
        "fields": [
            {
                "name": "chunk_size",
                "label": "Chunk size",
                "type": "integer",
                "min": 1,
                "max": 10000,
                "unit_aware": True,
            },
            {
                "name": "chunk_overlap",
                "label": "Overlap",
                "type": "integer",
                "min": 0,
                "max": 9999,
                "unit_aware": True,
            },
        ],
    },
    "recursive": {
        "label": "Recursive",
        "description": "Splits hierarchically on paragraphs, lines, and sentences before falling back to smaller spans.",
        "requires_ollama": False,
        "supports_unit": True,
        "parameters": ["chunk_size", "chunk_overlap"],
        "defaults": {
            "chars": {"chunk_size": 1500, "chunk_overlap": 150},
            "tokens": {"chunk_size": 512, "chunk_overlap": 50},
        },
        "fields": [
            {
                "name": "chunk_size",
                "label": "Chunk size",
                "type": "integer",
                "min": 1,
                "max": 10000,
                "unit_aware": True,
            },
            {
                "name": "chunk_overlap",
                "label": "Overlap",
                "type": "integer",
                "min": 0,
                "max": 9999,
                "unit_aware": True,
            },
        ],
    },
    "sliding_window": {
        "label": "Sliding window",
        "description": "Uses a 50% heavy-overlap window over sentences or tokens for maximum cross-boundary continuity.",
        "requires_ollama": False,
        "supports_unit": True,
        "parameters": ["chunk_size", "chunk_overlap"],
        "defaults": {
            "chars": {"chunk_size": 1500, "chunk_overlap": 750},
            "tokens": {"chunk_size": 512, "chunk_overlap": 256},
        },
        "fields": [
            {
                "name": "chunk_size",
                "label": "Chunk size",
                "type": "integer",
                "min": 1,
                "max": 10000,
                "unit_aware": True,
            },
            {
                "name": "chunk_overlap",
                "label": "Overlap",
                "type": "integer",
                "min": 0,
                "max": 9999,
                "unit_aware": True,
            },
        ],
    },
    "sentence": {
        "label": "Sentence",
        "description": "Packs complete sentences within the size budget without splitting mid-sentence; overlap defaults to 0.",
        "requires_ollama": False,
        "supports_unit": True,
        "parameters": ["chunk_size", "chunk_overlap"],
        "defaults": {
            "chars": {"chunk_size": 1500, "chunk_overlap": 0},
            "tokens": {"chunk_size": 512, "chunk_overlap": 0},
        },
        "fields": [
            {
                "name": "chunk_size",
                "label": "Chunk size",
                "type": "integer",
                "min": 1,
                "max": 10000,
                "unit_aware": True,
            },
            {
                "name": "chunk_overlap",
                "label": "Overlap",
                "type": "integer",
                "min": 0,
                "max": 9999,
                "unit_aware": True,
            },
        ],
    },
    "structure_aware": {
        "label": "Structure-aware",
        "description": "Splits along headings and sections with no overlap required and keeps engineering tables intact.",
        "requires_ollama": False,
        "supports_unit": True,
        "parameters": ["max_chunk_size", "preserve_tables"],
        "defaults": {
            "chars": {"max_chunk_size": 2000, "preserve_tables": True},
            "tokens": {"max_chunk_size": 512, "preserve_tables": True},
        },
        "fields": [
            {
                "name": "max_chunk_size",
                "label": "Max chunk size",
                "type": "integer",
                "min": 1,
                "max": 10000,
                "unit_aware": True,
            },
            {
                "name": "preserve_tables",
                "label": "Preserve tables intact",
                "type": "boolean",
                "unit_aware": False,
            },
        ],
    },
    "semantic": {
        "label": "Semantic (Ollama)",
        "description": "Embeds sentences via Ollama and splits where cosine similarity drops below threshold; no overlap required.",
        "requires_ollama": True,
        "supports_unit": True,
        "parameters": ["similarity_threshold", "max_chunk_size"],
        "defaults": {
            "chars": {"similarity_threshold": 0.75, "max_chunk_size": 2000},
            "tokens": {"similarity_threshold": 0.75, "max_chunk_size": 512},
        },
        "fields": [
            {
                "name": "similarity_threshold",
                "label": "Similarity threshold (0 < t <= 1)",
                "type": "number",
                "min": 0.01,
                "max": 1.0,
                "step": 0.05,
                "unit_aware": False,
            },
            {
                "name": "max_chunk_size",
                "label": "Max chunk size",
                "type": "integer",
                "min": 1,
                "max": 10000,
                "unit_aware": True,
            },
        ],
    },
    "parent_child": {
        "label": "Parent-child",
        "description": "Indexes small child chunks for precision and returns larger parent chunks for full context.",
        "requires_ollama": False,
        "supports_unit": True,
        "parameters": ["parent_chunk_size", "child_chunk_size", "child_overlap"],
        "defaults": {
            "chars": {
                "parent_chunk_size": 3000,
                "child_chunk_size": 750,
                "child_overlap": 75,
            },
            "tokens": {
                "parent_chunk_size": 1024,
                "child_chunk_size": 256,
                "child_overlap": 25,
            },
        },
        "fields": [
            {
                "name": "parent_chunk_size",
                "label": "Parent chunk size",
                "type": "integer",
                "min": 2,
                "max": 50000,
                "unit_aware": True,
            },
            {
                "name": "child_chunk_size",
                "label": "Child chunk size",
                "type": "integer",
                "min": 1,
                "max": 10000,
                "unit_aware": True,
            },
            {
                "name": "child_overlap",
                "label": "Child overlap",
                "type": "integer",
                "min": 0,
                "max": 9999,
                "unit_aware": True,
            },
        ],
    },
    "sentence_window": {
        "label": "Sentence window",
        "description": "Indexes individual sentences and expands retrieved hits by surrounding sentence window size.",
        "requires_ollama": False,
        "supports_unit": False,
        "parameters": ["window_size"],
        "defaults": {
            "chars": {"window_size": 2},
            "tokens": {"window_size": 2},
        },
        "fields": [
            {
                "name": "window_size",
                "label": "Window size (sentences)",
                "type": "integer",
                "min": 1,
                "max": 20,
                "unit_aware": False,
            },
        ],
    },
    "contextual": {
        "label": "Contextual (Ollama)",
        "description": "Prepends an Ollama-generated context summary to each chunk while keeping raw text stored.",
        "requires_ollama": True,
        "supports_unit": True,
        "parameters": ["chunk_size", "chunk_overlap", "context_prompt_mode"],
        "defaults": {
            "chars": {
                "chunk_size": 1500,
                "chunk_overlap": 150,
                "context_prompt_mode": "summary",
            },
            "tokens": {
                "chunk_size": 512,
                "chunk_overlap": 50,
                "context_prompt_mode": "summary",
            },
        },
        "fields": [
            {
                "name": "chunk_size",
                "label": "Chunk size",
                "type": "integer",
                "min": 1,
                "max": 10000,
                "unit_aware": True,
            },
            {
                "name": "chunk_overlap",
                "label": "Overlap",
                "type": "integer",
                "min": 0,
                "max": 9999,
                "unit_aware": True,
            },
            {
                "name": "context_prompt_mode",
                "label": "Context prompt mode",
                "type": "select",
                "options": [
                    {"value": "summary", "label": "Short summary (Ollama)"},
                    {"value": "detailed", "label": "Technical detail (Ollama)"},
                    {"value": "off", "label": "Disabled (raw only)"},
                ],
                "unit_aware": False,
            },
        ],
    },
}

CHUNKER_REGISTRY: dict[str, Callable[..., Chunker]] = {
    "fixed": lambda **_: FixedSizeChunker(),
    "recursive": lambda **_: RecursiveChunker(),
    "sentence": lambda **_: SentenceChunker(),
    "structure_aware": lambda **_: StructureAwareChunker(),
    "sliding_window": lambda **_: SlidingWindowChunker(),
    "semantic": lambda ollama=None, **_: SemanticChunker(ollama=ollama),
    "parent_child": lambda **_: ParentChildChunker(),
    "sentence_window": lambda **_: SentenceWindowChunker(),
    "contextual": lambda ollama=None, **_: ContextualChunker(ollama=ollama),
}


@dataclass(frozen=True)
class ResolvedChunkingConfig:
    strategy: ChunkingStrategy
    chunk_unit: ChunkUnit
    chunk_size: int
    chunk_overlap: int
    options: dict[str, Any]
    persisted_params: dict[str, Any]


def get_chunker(strategy: str, *, ollama: Any = None) -> Chunker:
    """Return an initialized chunker for the requested strategy name."""
    factory = CHUNKER_REGISTRY.get(strategy)
    if factory is None:
        available = ", ".join(CHUNKER_REGISTRY)
        raise ValueError(
            f"Unsupported chunking strategy '{strategy}'. Choose from: {available}."
        )
    return factory(ollama=ollama)


def list_chunking_strategies() -> list[dict[str, Any]]:
    return [
        {"id": strategy_id, **meta}
        for strategy_id, meta in STRATEGY_METADATA.items()
    ]


def resolve_chunking_config(
    strategy: str,
    chunk_unit: ChunkUnit = "chars",
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    overlap: int | None = None,
    max_chunk_size: int | None = None,
    preserve_tables: bool | None = None,
    similarity_threshold: float | None = None,
    parent_chunk_size: int | None = None,
    child_chunk_size: int | None = None,
    child_overlap: int | None = None,
    window_size: int | None = None,
    context_prompt_mode: str | None = None,
) -> ResolvedChunkingConfig:
    """Resolve unit-aware defaults and validate strategy-specific bounds."""
    if strategy not in STRATEGY_METADATA:
        available = ", ".join(STRATEGY_METADATA)
        raise ValueError(
            f"Unsupported chunking strategy '{strategy}'. Choose from: {available}."
        )
    if chunk_unit not in {"chars", "tokens"}:
        raise ValueError("chunk_unit must be 'chars' or 'tokens'.")

    defaults = STRATEGY_METADATA[strategy]["defaults"][chunk_unit]  # type: ignore[index]
    resolved_overlap_alias = chunk_overlap if chunk_overlap is not None else overlap

    if strategy in {"fixed", "recursive", "sliding_window", "sentence"}:
        size = int(chunk_size if chunk_size is not None else defaults["chunk_size"])
        ov = int(
            resolved_overlap_alias
            if resolved_overlap_alias is not None
            else defaults["chunk_overlap"]
        )
        _validate_size_bounds(size, ov, max_size=10000)
        return ResolvedChunkingConfig(
            strategy=strategy,  # type: ignore[arg-type]
            chunk_unit=chunk_unit,
            chunk_size=size,
            chunk_overlap=ov,
            options={},
            persisted_params={},
        )

    if strategy == "structure_aware":
        size = int(
            max_chunk_size
            if max_chunk_size is not None
            else (chunk_size if chunk_size is not None else defaults["max_chunk_size"])
        )
        keep_tables = (
            bool(preserve_tables)
            if preserve_tables is not None
            else bool(defaults["preserve_tables"])
        )
        _validate_size_bounds(size, 0, max_size=10000)
        return ResolvedChunkingConfig(
            strategy="structure_aware",
            chunk_unit=chunk_unit,
            chunk_size=size,
            chunk_overlap=0,
            options={"max_chunk_size": size, "preserve_tables": keep_tables},
            persisted_params={
                "max_chunk_size": size,
                "preserve_tables": keep_tables,
            },
        )

    if strategy == "semantic":
        size = int(
            max_chunk_size
            if max_chunk_size is not None
            else (chunk_size if chunk_size is not None else defaults["max_chunk_size"])
        )
        threshold = float(
            similarity_threshold
            if similarity_threshold is not None
            else defaults["similarity_threshold"]
        )
        _validate_size_bounds(size, 0, max_size=10000)
        if not 0.0 < threshold <= 1.0:
            raise ValueError(
                "similarity_threshold must be greater than 0.0 and at most 1.0."
            )
        return ResolvedChunkingConfig(
            strategy="semantic",
            chunk_unit=chunk_unit,
            chunk_size=size,
            chunk_overlap=0,
            options={"similarity_threshold": threshold, "max_chunk_size": size},
            persisted_params={
                "similarity_threshold": threshold,
                "max_chunk_size": size,
            },
        )

    if strategy == "parent_child":
        child_size = int(
            child_chunk_size
            if child_chunk_size is not None
            else (
                chunk_size if chunk_size is not None else defaults["child_chunk_size"]
            )
        )
        c_overlap = int(
            child_overlap
            if child_overlap is not None
            else (
                resolved_overlap_alias
                if resolved_overlap_alias is not None
                else defaults["child_overlap"]
            )
        )
        parent_size = int(
            parent_chunk_size
            if parent_chunk_size is not None
            else defaults["parent_chunk_size"]
        )
        _validate_size_bounds(child_size, c_overlap, max_size=10000)
        if parent_size < 2 or parent_size > 50000:
            raise ValueError("parent_chunk_size must be between 2 and 50000.")
        if child_size >= parent_size:
            raise ValueError("child_chunk_size must be smaller than parent_chunk_size.")
        return ResolvedChunkingConfig(
            strategy="parent_child",
            chunk_unit=chunk_unit,
            chunk_size=child_size,
            chunk_overlap=c_overlap,
            options={
                "parent_chunk_size": parent_size,
                "child_chunk_size": child_size,
                "child_overlap": c_overlap,
            },
            persisted_params={
                "parent_chunk_size": parent_size,
                "child_chunk_size": child_size,
                "child_overlap": c_overlap,
            },
        )

    if strategy == "sentence_window":
        resolved_window = int(
            window_size if window_size is not None else defaults["window_size"]
        )
        if resolved_window < 1 or resolved_window > 20:
            raise ValueError("window_size must be between 1 and 20 sentences.")
        # Sentence window indexes complete sentences regardless of hidden chunk_size/overlap.
        return ResolvedChunkingConfig(
            strategy="sentence_window",
            chunk_unit=chunk_unit,
            chunk_size=10000,
            chunk_overlap=0,
            options={"window_size": resolved_window},
            persisted_params={"window_size": resolved_window},
        )

    # contextual
    size = int(chunk_size if chunk_size is not None else defaults["chunk_size"])
    ov = int(
        resolved_overlap_alias
        if resolved_overlap_alias is not None
        else defaults["chunk_overlap"]
    )
    mode = str(
        context_prompt_mode
        if context_prompt_mode is not None
        else defaults["context_prompt_mode"]
    )
    _validate_size_bounds(size, ov, max_size=10000)
    if mode not in {"summary", "detailed", "off"}:
        raise ValueError(
            "context_prompt_mode must be 'summary', 'detailed', or 'off'."
        )
    return ResolvedChunkingConfig(
        strategy="contextual",
        chunk_unit=chunk_unit,
        chunk_size=size,
        chunk_overlap=ov,
        options={"context_prompt_mode": mode},
        persisted_params={"context_prompt_mode": mode},
    )


def _validate_size_bounds(size: int, overlap: int, *, max_size: int) -> None:
    if size < 1 or size > max_size:
        raise ValueError(f"chunk_size must be between 1 and {max_size}.")
    validate_sizes(size, overlap)
