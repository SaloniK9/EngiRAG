from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.storage.repository import SQLiteRepository
from app.vector_stores.base import BaseVectorStore, FaissIndexType, VectorBackendId
from app.vector_stores.chroma_store import (
    ChromaVectorStore,
    delete_document_from_chroma_db,
)
from app.vector_stores.faiss_store import (
    FAISSVectorStore,
    delete_document_from_faiss_indexes,
)
from app.vector_stores.sqlite_exact import SQLiteExactVectorStore

DEFAULT_VECTOR_BACKEND: VectorBackendId = "sqlite_exact"
DEFAULT_FAISS_INDEX_TYPE: FaissIndexType = "flat"

FAISS_INDEX_SPECS: dict[FaissIndexType, dict[str, Any]] = {
    "flat": {
        "id": "flat",
        "label": "Flat (IndexFlatIP)",
        "description": "Exact inner-product scan over L2-normalized vectors (100% recall).",
        "parameters": [],
        "defaults": {},
        "fields": [],
    },
    "hnsw": {
        "id": "hnsw",
        "label": "HNSW (IndexHNSWFlat)",
        "description": "Hierarchical Navigable Small World graph for fast approximate nearest-neighbor search.",
        "parameters": ["M", "efSearch"],
        "defaults": {"M": 32, "efSearch": 64},
        "fields": [
            {
                "name": "M",
                "label": "Graph degree (M)",
                "type": "integer",
                "min": 2,
                "max": 128,
                "default": 32,
            },
            {
                "name": "efSearch",
                "label": "efSearch",
                "type": "integer",
                "min": 1,
                "max": 2000,
                "default": 64,
            },
        ],
    },
    "ivf": {
        "id": "ivf",
        "label": "IVF (IndexIVFFlat)",
        "description": "Inverted file partitioning into nlist clusters, probing nprobe clusters per query.",
        "parameters": ["nlist", "nprobe"],
        "defaults": {"nlist": 16, "nprobe": 4},
        "fields": [
            {
                "name": "nlist",
                "label": "Clusters (nlist)",
                "type": "integer",
                "min": 1,
                "max": 65536,
                "default": 16,
            },
            {
                "name": "nprobe",
                "label": "Probes (nprobe)",
                "type": "integer",
                "min": 1,
                "max": 65536,
                "default": 4,
            },
        ],
    },
    "pq": {
        "id": "pq",
        "label": "IVFPQ (IndexIVFPQ)",
        "description": "Product-quantized inverted index for compressed storage (falls back to flat on small corpora).",
        "parameters": ["nlist", "nprobe", "m_subquantizers"],
        "defaults": {"nlist": 16, "nprobe": 4, "m_subquantizers": 8},
        "fields": [
            {
                "name": "nlist",
                "label": "Clusters (nlist)",
                "type": "integer",
                "min": 1,
                "max": 65536,
                "default": 16,
            },
            {
                "name": "nprobe",
                "label": "Probes (nprobe)",
                "type": "integer",
                "min": 1,
                "max": 65536,
                "default": 4,
            },
            {
                "name": "m_subquantizers",
                "label": "Subquantizers (m)",
                "type": "integer",
                "min": 1,
                "max": 256,
                "default": 8,
            },
        ],
    },
}

VECTOR_BACKEND_SPECS: dict[str, dict[str, Any]] = {
    "sqlite_exact": {
        "id": "sqlite_exact",
        "label": "SQLite Exact Cosine",
        "description": "Default backward-compatible exact cosine scan over persisted SQLite chunk_embeddings.",
        "is_default": True,
        "supports_metadata_filtering": True,
        "filter_fields": ["doc_ids", "file_names", "section", "page_range"],
        "default_index_type": None,
        "index_types": [],
    },
    "faiss": {
        "id": "faiss",
        "label": "FAISS Local Index",
        "description": "Disk-persisted FAISS ANN/exact index under RAG_DATA_DIR/indexes/, namespaced per model and dimensions.",
        "is_default": False,
        "supports_metadata_filtering": True,
        "filter_fields": ["doc_ids", "file_names", "section", "page_range"],
        "default_index_type": DEFAULT_FAISS_INDEX_TYPE,
        "index_types": list(FAISS_INDEX_SPECS.values()),
    },
    "chroma": {
        "id": "chroma",
        "label": "Chroma Embedded Vector DB",
        "description": "Local-first embedded Chroma vector database persisted under RAG_DATA_DIR/vector_db/ with native metadata filtering.",
        "is_default": False,
        "supports_metadata_filtering": True,
        "filter_fields": ["doc_ids", "file_names", "section", "page_range"],
        "default_index_type": None,
        "index_types": [],
    },
}

CUSTOM_VECTOR_STORE_FACTORIES: dict[str, Callable[..., BaseVectorStore]] = {}

_ALL_TUNING_PARAMS = {"M", "efSearch", "nlist", "nprobe", "m_subquantizers"}


@dataclass(frozen=True)
class ResolvedVectorStoreConfig:
    backend: str
    index_type: FaissIndexType | None
    params: dict[str, int]


def register_vector_store(
    backend_id: str,
    spec: dict[str, Any],
    factory: Callable[..., BaseVectorStore],
) -> None:
    """Register an additional vector store backend (e.g., qdrant)."""
    VECTOR_BACKEND_SPECS[backend_id] = dict(spec)
    CUSTOM_VECTOR_STORE_FACTORIES[backend_id] = factory


def list_vector_backends() -> list[dict[str, Any]]:
    return [dict(spec) for spec in VECTOR_BACKEND_SPECS.values()]


def _parse_int_param(name: str, value: Any, *, min_val: int, max_val: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Index parameter '{name}' must be an integer.")
    if value < min_val or value > max_val:
        raise ValueError(
            f"Index parameter '{name}' must be between {min_val} and {max_val}."
        )
    return int(value)


def resolve_vector_store_config(
    vector_backend: str | None = None,
    index_type: str | None = None,
    index_params: dict[str, Any] | None = None,
) -> ResolvedVectorStoreConfig:
    backend = (vector_backend or DEFAULT_VECTOR_BACKEND).strip()
    if backend not in VECTOR_BACKEND_SPECS:
        available = ", ".join(VECTOR_BACKEND_SPECS)
        raise ValueError(
            f"Unsupported vector_backend '{vector_backend}'. Choose from: {available}."
        )

    raw_params = {
        key: value
        for key, value in (index_params or {}).items()
        if value is not None
    }
    unknown_keys = sorted(set(raw_params) - _ALL_TUNING_PARAMS)
    if unknown_keys:
        raise ValueError(
            f"Unsupported index parameter(s): {', '.join(unknown_keys)}."
        )

    if backend != "faiss":
        if index_type is not None:
            raise ValueError(
                f"Vector backend '{backend}' does not support index_type='{index_type}'."
            )
        if raw_params:
            raise ValueError(
                f"Vector backend '{backend}' does not accept FAISS index parameters: "
                f"{', '.join(sorted(raw_params))}."
            )
        return ResolvedVectorStoreConfig(backend=backend, index_type=None, params={})

    resolved_type_str = (index_type or DEFAULT_FAISS_INDEX_TYPE).strip()
    if resolved_type_str not in FAISS_INDEX_SPECS:
        available_types = ", ".join(FAISS_INDEX_SPECS)
        raise ValueError(
            f"Unsupported FAISS index_type '{index_type}'. Choose from: {available_types}."
        )
    resolved_type: FaissIndexType = resolved_type_str  # type: ignore[assignment]
    spec = FAISS_INDEX_SPECS[resolved_type]
    allowed_params = set(spec["parameters"])
    disallowed = sorted(set(raw_params) - allowed_params)
    if disallowed:
        raise ValueError(
            f"FAISS index_type '{resolved_type}' does not support parameter(s): "
            f"{', '.join(disallowed)}."
        )

    defaults: dict[str, int] = dict(spec["defaults"])
    resolved_params: dict[str, int] = {}
    if resolved_type == "hnsw":
        resolved_params["M"] = _parse_int_param(
            "M", raw_params.get("M", defaults["M"]), min_val=2, max_val=128
        )
        resolved_params["efSearch"] = _parse_int_param(
            "efSearch",
            raw_params.get("efSearch", defaults["efSearch"]),
            min_val=1,
            max_val=2000,
        )
    elif resolved_type in {"ivf", "pq"}:
        nlist = _parse_int_param(
            "nlist", raw_params.get("nlist", defaults["nlist"]), min_val=1, max_val=65536
        )
        nprobe = _parse_int_param(
            "nprobe",
            raw_params.get("nprobe", defaults["nprobe"]),
            min_val=1,
            max_val=65536,
        )
        if nprobe > nlist:
            raise ValueError(
                f"FAISS nprobe ({nprobe}) cannot exceed nlist ({nlist})."
            )
        resolved_params["nlist"] = nlist
        resolved_params["nprobe"] = nprobe
        if resolved_type == "pq":
            resolved_params["m_subquantizers"] = _parse_int_param(
                "m_subquantizers",
                raw_params.get("m_subquantizers", defaults["m_subquantizers"]),
                min_val=1,
                max_val=256,
            )

    return ResolvedVectorStoreConfig(
        backend=backend,
        index_type=resolved_type,
        params=resolved_params,
    )


def get_vector_store(
    vector_backend: str | None = None,
    *,
    repository: SQLiteRepository,
    data_dir: Path,
    embedding_model: str,
    target_dimensions: int | None = None,
    index_type: str | None = None,
    index_params: dict[str, Any] | None = None,
) -> tuple[BaseVectorStore, ResolvedVectorStoreConfig]:
    """Validate config and instantiate the requested vector store backend."""
    resolved = resolve_vector_store_config(
        vector_backend=vector_backend,
        index_type=index_type,
        index_params=index_params,
    )

    if resolved.backend in CUSTOM_VECTOR_STORE_FACTORIES:
        store = CUSTOM_VECTOR_STORE_FACTORIES[resolved.backend](
            repository=repository,
            data_dir=data_dir,
            embedding_model=embedding_model,
            target_dimensions=target_dimensions,
            index_type=resolved.index_type,
            index_params=resolved.params,
        )
        return store, resolved

    if resolved.backend == "sqlite_exact":
        return (
            SQLiteExactVectorStore(
                repository,
                embedding_model=embedding_model,
                target_dimensions=target_dimensions,
            ),
            resolved,
        )

    if resolved.backend == "faiss":
        assert resolved.index_type is not None
        return (
            FAISSVectorStore(
                data_dir / "indexes",
                embedding_model=embedding_model,
                target_dimensions=target_dimensions,
                index_type=resolved.index_type,
                m_hnsw=resolved.params.get("M", 32),
                ef_search=resolved.params.get("efSearch", 64),
                nlist=resolved.params.get("nlist", 16),
                nprobe=resolved.params.get("nprobe", 4),
                m_subquantizers=resolved.params.get("m_subquantizers", 8),
                repository=repository,
            ),
            resolved,
        )

    if resolved.backend == "chroma":
        return (
            ChromaVectorStore(
                data_dir / "vector_db",
                embedding_model=embedding_model,
                target_dimensions=target_dimensions,
                repository=repository,
            ),
            resolved,
        )

    raise ValueError(f"Unsupported vector_backend '{resolved.backend}'.")


def purge_document_from_vector_stores(data_dir: Path, doc_id: str) -> None:
    """Incrementally remove doc_id from all persisted FAISS and Chroma vector stores."""
    delete_document_from_faiss_indexes(data_dir / "indexes", doc_id)
    delete_document_from_chroma_db(data_dir / "vector_db", doc_id)
