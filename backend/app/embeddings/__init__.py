from app.embeddings.base import (
    BaseEmbedder,
    DenseVector,
    EmbeddingType,
    EmbeddingUnavailableError,
    SparseVector,
    truncate_and_normalize,
)
from app.embeddings.ollama import OllamaClient, OllamaUnavailableError
from app.embeddings.ollama_embedder import OllamaEmbedder
from app.embeddings.registry import (
    DEFAULT_EMBEDDING_MODEL_ID,
    EMBEDDING_MODEL_SPECS,
    get_embedder,
    list_embedding_models,
    normalize_embedding_model_id,
    register_embedder,
    validate_embedding_selection,
)
from app.embeddings.sentence_transformers import SentenceTransformerEmbedder
from app.embeddings.splade import SPLADEEmbedder

__all__ = [
    "BaseEmbedder",
    "DEFAULT_EMBEDDING_MODEL_ID",
    "DenseVector",
    "EMBEDDING_MODEL_SPECS",
    "EmbeddingType",
    "EmbeddingUnavailableError",
    "OllamaClient",
    "OllamaEmbedder",
    "OllamaUnavailableError",
    "SPLADEEmbedder",
    "SentenceTransformerEmbedder",
    "SparseVector",
    "get_embedder",
    "list_embedding_models",
    "normalize_embedding_model_id",
    "register_embedder",
    "truncate_and_normalize",
    "validate_embedding_selection",
]
