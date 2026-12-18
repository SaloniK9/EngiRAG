from abc import ABC, abstractmethod
from dataclasses import dataclass
import hashlib
import math
import re
from typing import Any, Literal

from app.domain import Chunk, SearchResult

VectorBackendId = Literal["sqlite_exact", "faiss", "lancedb"]
FaissIndexType = Literal["flat", "hnsw", "ivf", "pq"]

_SAFE_SLUG_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")


class VectorStoreUnavailableError(RuntimeError):
    """Raised when a configured vector store backend or dependency is unavailable."""


@dataclass(frozen=True)
class VectorFilters:
    """Metadata filters applied during vector search and retrieval."""

    doc_ids: tuple[str, ...] | None = None
    file_names: tuple[str, ...] | None = None
    section: str | None = None
    page_range: tuple[int, int] | None = None

    @property
    def is_empty(self) -> bool:
        return (
            not self.doc_ids
            and not self.file_names
            and not self.section
            and self.page_range is None
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_ids": list(self.doc_ids) if self.doc_ids else None,
            "file_names": list(self.file_names) if self.file_names else None,
            "section": self.section,
            "page_range": list(self.page_range) if self.page_range else None,
        }


def normalize_filters(
    *,
    doc_ids: list[str] | tuple[str, ...] | None = None,
    file_names: list[str] | tuple[str, ...] | None = None,
    section: str | None = None,
    page_range: list[int] | tuple[int, int] | None = None,
) -> VectorFilters | None:
    """Validate and normalize metadata filter arguments."""
    clean_doc_ids = tuple(
        item.strip() for item in (doc_ids or ()) if isinstance(item, str) and item.strip()
    ) or None
    clean_file_names = tuple(
        item.strip() for item in (file_names or ()) if isinstance(item, str) and item.strip()
    ) or None
    clean_section = section.strip() if isinstance(section, str) and section.strip() else None

    clean_page_range: tuple[int, int] | None = None
    if page_range is not None:
        if len(page_range) != 2:
            raise ValueError("page_range must contain exactly two integers: [min_page, max_page].")
        start_page, end_page = int(page_range[0]), int(page_range[1])
        if start_page < 1 or end_page < 1:
            raise ValueError("page_range values must be at least 1.")
        if start_page > end_page:
            raise ValueError("page_range start must be less than or equal to end.")
        clean_page_range = (start_page, end_page)

    filters = VectorFilters(
        doc_ids=clean_doc_ids,
        file_names=clean_file_names,
        section=clean_section,
        page_range=clean_page_range,
    )
    return None if filters.is_empty else filters


def matches_filters(chunk: Chunk, filters: VectorFilters | None) -> bool:
    """Return True if a chunk satisfies all supplied metadata filters."""
    if filters is None or filters.is_empty:
        return True
    if filters.doc_ids and chunk.document_id not in filters.doc_ids:
        return False
    if filters.file_names and chunk.document_name not in filters.file_names:
        return False
    if filters.section:
        heading = chunk.section_heading or ""
        if filters.section.casefold() not in heading.casefold():
            return False
    if filters.page_range is not None:
        if chunk.page_number is None:
            return False
        start_page, end_page = filters.page_range
        if chunk.page_number < start_page or chunk.page_number > end_page:
            return False
    return True


def build_index_namespace(
    embedding_model: str,
    target_dimensions: int | None = None,
    suffix: str | None = None,
) -> str:
    """Build a deterministic filesystem/table-safe namespace for (model, target_dimensions)."""
    dim_part = str(target_dimensions) if target_dimensions else "default"
    raw_key = f"{embedding_model}::{dim_part}" + (f"::{suffix}" if suffix else "")
    digest = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:10]
    safe_model = _SAFE_SLUG_PATTERN.sub("_", embedding_model).strip("_") or "model"
    parts = [safe_model[:40], dim_part]
    if suffix:
        parts.append(_SAFE_SLUG_PATTERN.sub("_", suffix).strip("_"))
    parts.append(digest)
    return "__".join(parts)


def l2_normalize_vector(vector: list[float]) -> list[float]:
    """Return an L2-normalized copy of a dense float vector."""
    norm = math.sqrt(sum(float(value) * float(value) for value in vector))
    if norm == 0.0:
        return [0.0 for _ in vector]
    return [float(value) / norm for value in vector]


class BaseVectorStore(ABC):
    """Abstract swappable vector index / storage interface."""

    backend_id: str
    supports_metadata_filtering: bool = True

    def __init__(
        self,
        *,
        embedding_model: str,
        target_dimensions: int | None = None,
    ) -> None:
        self.embedding_model = embedding_model
        self.target_dimensions = target_dimensions

    @abstractmethod
    def index_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Incrementally add or update chunks and their dense vectors in the store."""

    @abstractmethod
    def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: VectorFilters | None = None,
    ) -> list[SearchResult]:
        """Search indexed chunks by vector similarity with optional metadata filters."""

    @abstractmethod
    def delete_document(self, doc_id: str) -> None:
        """Remove all indexed chunks belonging to doc_id."""

    @abstractmethod
    def rebuild(self) -> None:
        """Rebuild or compact the index from persistent storage."""
