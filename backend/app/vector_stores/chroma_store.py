import hashlib
import json
from pathlib import Path
import re
from typing import Any, Literal

from app.domain import Chunk, SearchResult
from app.storage.repository import SQLiteRepository
from app.vector_stores.base import (
    BaseVectorStore,
    VectorFilters,
    VectorStoreUnavailableError,
    l2_normalize_vector,
)

_CHROMA_CLIENTS: dict[str, Any] = {}


def _import_chromadb() -> Any:
    try:
        import chromadb
    except ImportError as error:
        raise VectorStoreUnavailableError(
            "Chroma vector backend requires 'chromadb'. Install chromadb to use it."
        ) from error
    return chromadb


def _get_chroma_client(vector_db_dir: Path) -> Any:
    chromadb = _import_chromadb()
    resolved = str(vector_db_dir.resolve())
    client = _CHROMA_CLIENTS.get(resolved)
    if client is None:
        vector_db_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=resolved)
        _CHROMA_CLIENTS[resolved] = client
    return client


def reset_chroma_client_cache(vector_db_dir: Path | None = None) -> None:
    """Clear cached PersistentClient instances (useful for reload tests)."""
    if vector_db_dir is None:
        _CHROMA_CLIENTS.clear()
    else:
        _CHROMA_CLIENTS.pop(str(vector_db_dir.resolve()), None)


def _collection_name(embedding_model: str, target_dimensions: int | None) -> str:
    dim_part = str(target_dimensions) if target_dimensions else "default"
    raw_key = f"{embedding_model}::{dim_part}"
    digest = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:12]
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", embedding_model).strip("_-") or "model"
    name = f"erag_{slug[:24]}_{dim_part}_{digest}"
    return name[:63].strip("_-")


class ChromaVectorStore(BaseVectorStore):
    """Local-first embedded Chroma vector database persisted under RAG_DATA_DIR/vector_db/."""

    backend_id = "chroma"
    supports_metadata_filtering = True

    def __init__(
        self,
        vector_db_dir: Path,
        *,
        embedding_model: str,
        target_dimensions: int | None = None,
        repository: SQLiteRepository | None = None,
    ) -> None:
        super().__init__(
            embedding_model=embedding_model,
            target_dimensions=target_dimensions,
        )
        self.vector_db_dir = vector_db_dir
        self.repository = repository
        self.collection_name = _collection_name(embedding_model, target_dimensions)

    def _get_collection(self) -> Any:
        client = _get_chroma_client(self.vector_db_dir)
        return client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": self.embedding_model,
                "target_dimensions": str(self.target_dimensions or 0),
            },
        )

    def indexed_chunk_ids(self) -> set[str]:
        collection = self._get_collection()
        if collection.count() == 0:
            return set()
        payload = collection.get(include=[])
        return set(payload.get("ids") or [])

    def index_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if not chunks:
            return
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match vector count ({len(vectors)})."
            )
        collection = self._get_collection()
        normalized_vectors = [l2_normalize_vector(vector) for vector in vectors]
        dim = len(normalized_vectors[0])
        if dim == 0 or any(len(row) != dim for row in normalized_vectors):
            raise ValueError("All vectors must have matching non-zero dimensions.")

        metadatas = [
            {
                "document_id": chunk.document_id,
                "document_name": chunk.document_name,
                "section_heading": chunk.section_heading or "",
                "has_section": bool(chunk.section_heading),
                "page_number": int(chunk.page_number) if chunk.page_number is not None else -1,
                "source_location": chunk.source_location,
                "chunking_strategy": chunk.chunking_strategy,
                "parent_id": chunk.parent_id or "",
                "parent_content": chunk.parent_content or "",
                "raw_content": chunk.raw_content or "",
                "ordinal": int(chunk.ordinal),
                "metadata_json": json.dumps(chunk.metadata),
            }
            for chunk in chunks
        ]
        collection.upsert(
            ids=[chunk.id for chunk in chunks],
            embeddings=normalized_vectors,
            documents=[chunk.content for chunk in chunks],
            metadatas=metadatas,
        )

    def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: VectorFilters | None = None,
    ) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")
        collection = self._get_collection()
        total = collection.count()
        if total == 0:
            return []

        where_clause = self._build_where_clause(collection, filters)
        if where_clause is False:
            return []

        if where_clause is not None:
            matching = collection.get(where=where_clause, include=[])
            matching_count = len(matching.get("ids") or [])
            if matching_count == 0:
                return []
            n_results = min(top_k, matching_count)
        else:
            n_results = min(top_k, total)

        norm_query = l2_normalize_vector(query_vector)
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [norm_query],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_clause is not None:
            query_kwargs["where"] = where_clause

        try:
            response = collection.query(**query_kwargs)
        except Exception as error:
            raise ValueError(f"Chroma vector search failed: {error}") from error

        ids = (response.get("ids") or [[]])[0]
        documents = (response.get("documents") or [[]])[0]
        metadatas = (response.get("metadatas") or [[]])[0]
        distances = (response.get("distances") or [[]])[0]

        results: list[SearchResult] = []
        for rank, (chunk_id, content, meta, distance) in enumerate(
            zip(ids, documents, metadatas, distances),
            start=1,
        ):
            meta_dict = dict(meta or {})
            page_raw = meta_dict.get("page_number", -1)
            page_number = int(page_raw) if isinstance(page_raw, int) and page_raw >= 0 else None
            section_heading = str(meta_dict.get("section_heading") or "") or None
            parent_id = str(meta_dict.get("parent_id") or "") or None
            parent_content = str(meta_dict.get("parent_content") or "") or None
            raw_content = str(meta_dict.get("raw_content") or "") or None
            chunk_meta = json.loads(str(meta_dict.get("metadata_json") or "{}"))
            chunk = Chunk(
                id=str(chunk_id),
                document_id=str(meta_dict.get("document_id", "")),
                document_name=str(meta_dict.get("document_name", "")),
                content=str(content or ""),
                page_number=page_number,
                section_heading=section_heading,
                source_location=str(meta_dict.get("source_location", "")),
                chunking_strategy=str(meta_dict.get("chunking_strategy", "fixed")),
                metadata=chunk_meta,
                parent_id=parent_id,
                parent_content=parent_content,
                raw_content=raw_content,
                ordinal=int(meta_dict.get("ordinal", 0)),
            )
            score = 1.0 - float(distance)
            results.append(SearchResult(chunk=chunk, score=score, rank=rank))
        return results

    @staticmethod
    def _build_where_clause(
        collection: Any,
        filters: VectorFilters | None,
    ) -> dict[str, Any] | Literal[False] | None:
        if filters is None or filters.is_empty:
            return None

        conditions: list[dict[str, Any]] = []
        if filters.doc_ids:
            conditions.append({"document_id": {"$in": list(filters.doc_ids)}})
        if filters.file_names:
            conditions.append({"document_name": {"$in": list(filters.file_names)}})
        if filters.page_range is not None:
            start_page, end_page = filters.page_range
            conditions.append({"page_number": {"$gte": start_page}})
            conditions.append({"page_number": {"$lte": end_page}})

        if filters.section:
            pre_where = (
                conditions[0]
                if len(conditions) == 1
                else ({"$and": conditions} if len(conditions) > 1 else None)
            )
            get_kwargs: dict[str, Any] = {"include": ["metadatas"]}
            if pre_where is not None:
                get_kwargs["where"] = pre_where
            existing = collection.get(**get_kwargs)
            needle = filters.section.casefold()
            matching_headings = sorted(
                {
                    str(meta.get("section_heading") or "")
                    for meta in (existing.get("metadatas") or [])
                    if meta
                    and meta.get("has_section")
                    and needle in str(meta.get("section_heading") or "").casefold()
                }
            )
            if not matching_headings:
                return False
            conditions.append({"section_heading": {"$in": matching_headings}})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def delete_document(self, doc_id: str) -> None:
        collection = self._get_collection()
        if collection.count() == 0:
            return
        collection.delete(where={"document_id": doc_id})

    def rebuild(self) -> None:
        collection = self._get_collection()
        if self.repository is None or collection.count() == 0:
            return
        valid_ids = {chunk.id for chunk in self.repository.get_chunks()}
        existing_ids = set((collection.get(include=[]) or {}).get("ids") or [])
        stale_ids = sorted(existing_ids - valid_ids)
        if stale_ids:
            collection.delete(ids=stale_ids)


def delete_document_from_chroma_db(vector_db_dir: Path, doc_id: str) -> None:
    """Purge doc_id from every existing Chroma collection persisted under vector_db_dir."""
    if not vector_db_dir.is_dir():
        return
    try:
        client = _get_chroma_client(vector_db_dir)
    except VectorStoreUnavailableError:
        return
    for collection_info in client.list_collections():
        name = getattr(collection_info, "name", collection_info)
        collection = client.get_collection(name=name)
        if collection.count() > 0:
            collection.delete(where={"document_id": doc_id})
