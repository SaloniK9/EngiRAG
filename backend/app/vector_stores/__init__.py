from app.vector_stores.base import (
    BaseVectorStore,
    FaissIndexType,
    VectorBackendId,
    VectorFilters,
    VectorStoreUnavailableError,
    build_index_namespace,
    l2_normalize_vector,
    matches_filters,
    normalize_filters,
)
from app.vector_stores.chroma_store import (
    ChromaVectorStore,
    delete_document_from_chroma_db,
    reset_chroma_client_cache,
)
from app.vector_stores.faiss_store import (
    FAISSVectorStore,
    delete_document_from_faiss_indexes,
)
from app.vector_stores.registry import (
    CUSTOM_VECTOR_STORE_FACTORIES,
    DEFAULT_FAISS_INDEX_TYPE,
    DEFAULT_VECTOR_BACKEND,
    FAISS_INDEX_SPECS,
    ResolvedVectorStoreConfig,
    VECTOR_BACKEND_SPECS,
    get_vector_store,
    list_vector_backends,
    purge_document_from_vector_stores,
    register_vector_store,
    resolve_vector_store_config,
)
from app.vector_stores.sqlite_exact import SQLiteExactVectorStore

__all__ = [
    "BaseVectorStore",
    "CUSTOM_VECTOR_STORE_FACTORIES",
    "ChromaVectorStore",
    "DEFAULT_FAISS_INDEX_TYPE",
    "DEFAULT_VECTOR_BACKEND",
    "FAISS_INDEX_SPECS",
    "FAISSVectorStore",
    "FaissIndexType",
    "ResolvedVectorStoreConfig",
    "SQLiteExactVectorStore",
    "VECTOR_BACKEND_SPECS",
    "VectorBackendId",
    "VectorFilters",
    "VectorStoreUnavailableError",
    "build_index_namespace",
    "delete_document_from_chroma_db",
    "delete_document_from_faiss_indexes",
    "get_vector_store",
    "l2_normalize_vector",
    "list_vector_backends",
    "matches_filters",
    "normalize_filters",
    "purge_document_from_vector_stores",
    "register_vector_store",
    "reset_chroma_client_cache",
    "resolve_vector_store_config",
]
