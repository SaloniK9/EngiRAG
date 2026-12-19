import json
from pathlib import Path
from typing import Any

import numpy as np

from app.domain import Chunk, SearchResult
from app.storage.repository import SQLiteRepository
from app.vector_stores.base import (
    BaseVectorStore,
    FaissIndexType,
    VectorFilters,
    VectorStoreUnavailableError,
    build_index_namespace,
    l2_normalize_vector,
    matches_filters,
)


try:
    import faiss as _faiss
except ImportError as _faiss_import_error:
    _faiss = None
    _FAISS_IMPORT_ERROR: ImportError | None = _faiss_import_error
else:
    _FAISS_IMPORT_ERROR = None


def _import_faiss() -> Any:
    if _faiss is None:
        raise VectorStoreUnavailableError(
            "FAISS vector backend requires 'faiss-cpu'. Install faiss-cpu to use FAISS indexes."
        ) from _FAISS_IMPORT_ERROR
    return _faiss


class FAISSVectorStore(BaseVectorStore):
    """Persisted FAISS vector store supporting flat, hnsw, ivf, and pq indexes."""

    backend_id = "faiss"
    supports_metadata_filtering = True

    def __init__(
        self,
        indexes_dir: Path,
        *,
        embedding_model: str,
        target_dimensions: int | None = None,
        index_type: FaissIndexType = "flat",
        m_hnsw: int = 32,
        ef_search: int = 64,
        nlist: int = 16,
        nprobe: int = 4,
        m_subquantizers: int = 8,
        repository: SQLiteRepository | None = None,
    ) -> None:
        super().__init__(
            embedding_model=embedding_model,
            target_dimensions=target_dimensions,
        )
        self.indexes_dir = indexes_dir
        self.index_type: FaissIndexType = index_type
        self.m_hnsw = m_hnsw
        self.ef_search = ef_search
        self.nlist = nlist
        self.nprobe = nprobe
        self.m_subquantizers = m_subquantizers
        self.repository = repository

        self.namespace = build_index_namespace(
            embedding_model,
            target_dimensions,
            suffix=index_type,
        )
        self.namespace_dir = self.indexes_dir / self.namespace
        self.index_path = self.namespace_dir / "index.faiss"
        self.vectors_path = self.namespace_dir / "vectors.npy"
        self.mapping_path = self.namespace_dir / "mapping.json"

        self._index: Any | None = None
        self._vectors: np.ndarray | None = None
        self._entries: list[dict[str, Any]] = []
        self._dimensions: int | None = None
        self.effective_index_type: str = index_type
        self.fallback_reason: str | None = None
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.mapping_path.is_file() or not self.vectors_path.is_file():
            self._index = None
            self._vectors = None
            self._entries = []
            self._dimensions = None
            return

        payload = json.loads(self.mapping_path.read_text(encoding="utf-8"))
        self._entries = list(payload.get("entries", []))
        self._dimensions = payload.get("dimensions")
        self.effective_index_type = str(payload.get("effective_index_type", self.index_type))
        self.fallback_reason = payload.get("fallback_reason")
        self._vectors = np.load(self.vectors_path)
        if self._vectors.ndim == 1 and len(self._entries) == 0:
            self._vectors = None
            self._index = None
            return

        faiss = _import_faiss()
        if self.index_path.is_file():
            self._index = faiss.read_index(str(self.index_path))
        elif self._vectors is not None and len(self._entries) > 0:
            self._build_index_from_vectors(self._vectors)

    def _persist(self) -> None:
        if not self._entries or self._vectors is None or self._index is None:
            for path in (self.index_path, self.vectors_path, self.mapping_path):
                path.unlink(missing_ok=True)
            if self.namespace_dir.is_dir() and not any(self.namespace_dir.iterdir()):
                self.namespace_dir.rmdir()
            return

        faiss = _import_faiss()
        self.namespace_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self.index_path))
        np.save(self.vectors_path, self._vectors)
        payload = {
            "embedding_model": self.embedding_model,
            "target_dimensions": self.target_dimensions,
            "index_type": self.index_type,
            "effective_index_type": self.effective_index_type,
            "fallback_reason": self.fallback_reason,
            "dimensions": self._dimensions,
            "params": {
                "M": self.m_hnsw,
                "efSearch": self.ef_search,
                "nlist": self.nlist,
                "nprobe": self.nprobe,
                "m_subquantizers": self.m_subquantizers,
            },
            "entries": self._entries,
        }
        self.mapping_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _build_index_from_vectors(self, matrix: np.ndarray) -> Any:
        faiss = _import_faiss()
        count, dim = matrix.shape
        self._dimensions = int(dim)
        self.fallback_reason = None

        if self.index_type == "flat":
            index = faiss.IndexFlatIP(dim)
            index.add(matrix)
            self.effective_index_type = "flat"
            self._index = index
            return index

        if self.index_type == "hnsw":
            index = faiss.IndexHNSWFlat(dim, self.m_hnsw, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efSearch = self.ef_search
            index.add(matrix)
            self.effective_index_type = "hnsw"
            self._index = index
            return index

        if self.index_type == "ivf":
            effective_nlist = min(self.nlist, count)
            if effective_nlist < self.nlist:
                self.fallback_reason = (
                    f"Adjusted IVF nlist from {self.nlist} to {effective_nlist} "
                    f"for {count} vectors."
                )
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFFlat(
                quantizer, dim, max(1, effective_nlist), faiss.METRIC_INNER_PRODUCT
            )
            index.train(matrix)
            index.add(matrix)
            index.nprobe = min(self.nprobe, max(1, effective_nlist))
            self.effective_index_type = "ivf"
            self._index = index
            return index

        # pq (IndexIVFPQ)
        effective_nlist = min(self.nlist, count)
        effective_m = self._resolve_pq_subquantizers(dim, self.m_subquantizers)
        # 8-bit PQ codebooks require >= 256 training vectors in FAISS.
        if count < max(256, effective_nlist) or effective_m is None:
            self.fallback_reason = (
                f"Fell back to flat index because PQ requires at least 256 vectors "
                f"and a valid subquantizer divisor of {dim} (got count={count}, m={self.m_subquantizers})."
            )
            index = faiss.IndexFlatIP(dim)
            index.add(matrix)
            self.effective_index_type = "flat"
            self._index = index
            return index

        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFPQ(
            quantizer,
            dim,
            max(1, effective_nlist),
            effective_m,
            8,
            faiss.METRIC_INNER_PRODUCT,
        )
        index.train(matrix)
        index.add(matrix)
        index.nprobe = min(self.nprobe, max(1, effective_nlist))
        self.effective_index_type = "pq"
        self._index = index
        return index

    @staticmethod
    def _resolve_pq_subquantizers(dim: int, requested_m: int) -> int | None:
        if requested_m >= 1 and dim % requested_m == 0:
            return requested_m
        for candidate in range(min(requested_m, dim), 0, -1):
            if dim % candidate == 0:
                return candidate
        return None

    @staticmethod
    def _entry_from_chunk(faiss_id: int, chunk: Chunk) -> dict[str, Any]:
        return {
            "faiss_id": faiss_id,
            "chunk_id": chunk.id,
            "document_id": chunk.document_id,
            "document_name": chunk.document_name,
            "content": chunk.content,
            "page_number": chunk.page_number,
            "section_heading": chunk.section_heading,
            "source_location": chunk.source_location,
            "chunking_strategy": chunk.chunking_strategy,
            "metadata": dict(chunk.metadata),
            "parent_id": chunk.parent_id,
            "parent_content": chunk.parent_content,
            "raw_content": chunk.raw_content,
            "ordinal": chunk.ordinal,
        }

    @staticmethod
    def _chunk_from_entry(entry: dict[str, Any]) -> Chunk:
        return Chunk(
            id=str(entry["chunk_id"]),
            document_id=str(entry["document_id"]),
            document_name=str(entry["document_name"]),
            content=str(entry["content"]),
            page_number=entry.get("page_number"),
            section_heading=entry.get("section_heading"),
            source_location=str(entry.get("source_location", "")),
            chunking_strategy=str(entry.get("chunking_strategy", "fixed")),
            metadata=dict(entry.get("metadata") or {}),
            parent_id=entry.get("parent_id"),
            parent_content=entry.get("parent_content"),
            raw_content=entry.get("raw_content"),
            ordinal=int(entry.get("ordinal", 0)),
        )

    def indexed_chunk_ids(self) -> set[str]:
        self._ensure_loaded()
        return {str(entry["chunk_id"]) for entry in self._entries}

    def index_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if not chunks:
            return
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match vector count ({len(vectors)})."
            )
        _import_faiss()
        self._ensure_loaded()

        normalized_rows = [l2_normalize_vector(vector) for vector in vectors]
        dim = len(normalized_rows[0])
        if dim == 0 or any(len(row) != dim for row in normalized_rows):
            raise ValueError("All vectors must have matching non-zero dimensions.")
        if self._dimensions is not None and dim != self._dimensions:
            raise ValueError(
                f"Vector dimension {dim} does not match existing FAISS index dimension {self._dimensions}."
            )

        existing_ids = {str(entry["chunk_id"]) for entry in self._entries}
        new_chunks: list[Chunk] = []
        new_rows: list[list[float]] = []
        for chunk, row in zip(chunks, normalized_rows):
            if chunk.id not in existing_ids:
                existing_ids.add(chunk.id)
                new_chunks.append(chunk)
                new_rows.append(row)

        if not new_chunks:
            return

        new_matrix = np.array(new_rows, dtype="float32")
        if self._vectors is None or not self._entries:
            self._vectors = new_matrix
            self._entries = [
                self._entry_from_chunk(index, chunk)
                for index, chunk in enumerate(new_chunks)
            ]
            self._build_index_from_vectors(self._vectors)
            self._persist()
            return

        start_id = len(self._entries)
        self._vectors = np.vstack([self._vectors, new_matrix])
        for offset, chunk in enumerate(new_chunks):
            self._entries.append(self._entry_from_chunk(start_id + offset, chunk))

        if (
            self.index_type in {"flat", "hnsw"}
            and self._index is not None
            and self.effective_index_type == self.index_type
        ):
            self._index.add(new_matrix)
        elif (
            self.index_type in {"ivf", "pq"}
            and self._index is not None
            and self.effective_index_type == self.index_type
            and getattr(self._index, "is_trained", False)
            and getattr(self._index, "nlist", 0) == min(self.nlist, len(self._entries))
        ):
            self._index.add(new_matrix)
        else:
            self._build_index_from_vectors(self._vectors)

        self._persist()

    def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: VectorFilters | None = None,
    ) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")
        _import_faiss()
        self._ensure_loaded()
        if not self._entries or self._index is None or self._vectors is None:
            return []

        norm_query = l2_normalize_vector(query_vector)
        if self._dimensions is not None and len(norm_query) != self._dimensions:
            raise ValueError(
                f"Query dimension {len(norm_query)} does not match FAISS index dimension {self._dimensions}."
            )

        if self.effective_index_type == "hnsw" and hasattr(self._index, "hnsw"):
            self._index.hnsw.efSearch = self.ef_search
        elif self.effective_index_type in {"ivf", "pq"} and hasattr(self._index, "nprobe"):
            self._index.nprobe = min(self.nprobe, max(1, int(self._index.nlist)))

        query_matrix = np.array([norm_query], dtype="float32")
        total = len(self._entries)
        candidate_chunks = [self._chunk_from_entry(entry) for entry in self._entries]

        if filters is None or filters.is_empty:
            fetch_k = min(top_k, total)
            distances, indices = self._index.search(query_matrix, fetch_k)
            results: list[SearchResult] = []
            for rank_idx, (faiss_id, score) in enumerate(
                zip(indices[0].tolist(), distances[0].tolist()),
                start=1,
            ):
                if faiss_id < 0 or faiss_id >= total:
                    continue
                results.append(
                    SearchResult(
                        chunk=candidate_chunks[faiss_id],
                        score=float(score),
                        rank=len(results) + 1,
                    )
                )
            return results[:top_k]

        matching_indices = {
            index
            for index, chunk in enumerate(candidate_chunks)
            if matches_filters(chunk, filters)
        }
        if not matching_indices:
            return []

        desired = min(top_k, len(matching_indices))
        fetch_k = min(max(top_k * 10, 64), total)
        distances, indices = self._index.search(query_matrix, fetch_k)
        filtered_hits: list[tuple[int, float]] = []
        seen: set[int] = set()
        for faiss_id, score in zip(indices[0].tolist(), distances[0].tolist()):
            if faiss_id < 0 or faiss_id >= total or faiss_id in seen:
                continue
            seen.add(faiss_id)
            if faiss_id in matching_indices:
                filtered_hits.append((faiss_id, float(score)))

        if len(filtered_hits) < desired and fetch_k < total:
            distances, indices = self._index.search(query_matrix, total)
            filtered_hits = []
            seen.clear()
            for faiss_id, score in zip(indices[0].tolist(), distances[0].tolist()):
                if faiss_id < 0 or faiss_id >= total or faiss_id in seen:
                    continue
                seen.add(faiss_id)
                if faiss_id in matching_indices:
                    filtered_hits.append((faiss_id, float(score)))

        return [
            SearchResult(chunk=candidate_chunks[faiss_id], score=score, rank=rank)
            for rank, (faiss_id, score) in enumerate(filtered_hits[:top_k], start=1)
        ]

    def delete_document(self, doc_id: str) -> None:
        self._ensure_loaded()
        if not self._entries or self._vectors is None:
            return

        keep_positions = [
            index
            for index, entry in enumerate(self._entries)
            if entry.get("document_id") != doc_id
        ]
        if len(keep_positions) == len(self._entries):
            return

        if not keep_positions:
            self._entries = []
            self._vectors = None
            self._index = None
            self._dimensions = None
            self._persist()
            return

        self._vectors = self._vectors[keep_positions]
        new_entries: list[dict[str, Any]] = []
        for new_id, old_pos in enumerate(keep_positions):
            entry = dict(self._entries[old_pos])
            entry["faiss_id"] = new_id
            new_entries.append(entry)
        self._entries = new_entries
        self._build_index_from_vectors(self._vectors)
        self._persist()

    def rebuild(self) -> None:
        self._ensure_loaded()
        if self.repository is not None and self._entries and self._vectors is not None:
            valid_chunks = {chunk.id: chunk for chunk in self.repository.get_chunks()}
            keep_positions = [
                index
                for index, entry in enumerate(self._entries)
                if entry.get("chunk_id") in valid_chunks
            ]
            if len(keep_positions) != len(self._entries):
                if not keep_positions:
                    self._entries = []
                    self._vectors = None
                    self._index = None
                    self._dimensions = None
                    self._persist()
                    return
                self._vectors = self._vectors[keep_positions]
                self._entries = [
                    self._entry_from_chunk(new_id, valid_chunks[str(self._entries[old_pos]["chunk_id"])])
                    for new_id, old_pos in enumerate(keep_positions)
                ]
        if self._vectors is not None and self._entries:
            self._build_index_from_vectors(self._vectors)
            self._persist()


def delete_document_from_faiss_indexes(indexes_dir: Path, doc_id: str) -> None:
    """Purge doc_id from every persisted FAISS namespace directory under indexes_dir."""
    if not indexes_dir.is_dir():
        return
    for namespace_dir in indexes_dir.iterdir():
        mapping_path = namespace_dir / "mapping.json"
        if not namespace_dir.is_dir() or not mapping_path.is_file():
            continue
        try:
            payload = json.loads(mapping_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        embedding_model = payload.get("embedding_model")
        index_type = payload.get("index_type", "flat")
        target_dimensions = payload.get("target_dimensions")
        params = payload.get("params") or {}
        if not isinstance(embedding_model, str) or index_type not in {"flat", "hnsw", "ivf", "pq"}:
            continue
        store = FAISSVectorStore(
            indexes_dir,
            embedding_model=embedding_model,
            target_dimensions=target_dimensions,
            index_type=index_type,
            m_hnsw=int(params.get("M", 32)),
            ef_search=int(params.get("efSearch", 64)),
            nlist=int(params.get("nlist", 16)),
            nprobe=int(params.get("nprobe", 4)),
            m_subquantizers=int(params.get("m_subquantizers", 8)),
        )
        store.delete_document(doc_id)
