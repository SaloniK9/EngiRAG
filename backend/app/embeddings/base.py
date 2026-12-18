from abc import ABC, abstractmethod
import math
from typing import Any, Literal

EmbeddingType = Literal["dense", "matryoshka", "sparse", "multi_vector", "multimodal"]
DenseVector = list[float]
SparseVector = dict[str, float]


class EmbeddingUnavailableError(RuntimeError):
    """Raised when an embedding provider or model cannot be loaded or reached."""


class BaseEmbedder(ABC):
    """Abstract base interface for all dense, matryoshka, sparse, and extensible embedders."""

    model_id: str
    embedding_type: EmbeddingType
    dimensions: int | None
    supports_matryoshka: bool = False
    allowed_dimensions: list[int] | None = None

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[Any]:
        """Embed a batch of document texts into vectors or sparse term dictionaries."""

    def embed_query(self, query: str) -> Any:
        """Embed a single query string."""
        results = self.embed_texts([query])
        if not results:
            raise EmbeddingUnavailableError("Embedder returned no query embedding.")
        return results[0]

    def score(self, query_embedding: Any, document_embedding: Any) -> float:
        """Optional scoring hook for custom embedding types (e.g. multi_vector, multimodal)."""
        raise NotImplementedError(
            f"Embedder '{self.model_id}' ({self.embedding_type}) does not implement custom scoring."
        )


def truncate_and_normalize(
    vector: list[float],
    target_dimensions: int,
) -> list[float]:
    """Slice a Matryoshka vector to target_dimensions and L2-renormalize it."""
    if target_dimensions < 1:
        raise ValueError("target_dimensions must be greater than zero.")
    if len(vector) < target_dimensions:
        raise ValueError(
            f"Embedding vector has {len(vector)} dimensions, fewer than "
            f"requested target_dimensions={target_dimensions}."
        )
    sliced = [float(value) for value in vector[:target_dimensions]]
    norm = math.sqrt(sum(value * value for value in sliced))
    if norm == 0.0:
        return [0.0] * target_dimensions
    return [value / norm for value in sliced]
