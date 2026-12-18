from collections.abc import Callable
from typing import Any

from app.embeddings.base import BaseEmbedder, DenseVector, EmbeddingUnavailableError

_MODEL_CACHE: dict[str, Any] = {}


class SentenceTransformerEmbedder(BaseEmbedder):
    """Local dense embedder powered by sentence-transformers."""

    embedding_type = "dense"
    supports_matryoshka = False
    allowed_dimensions = None

    def __init__(
        self,
        model_id: str,
        *,
        default_dimensions: int | None = None,
        target_dimensions: int | None = None,
        model_loader: Callable[[str], Any] | None = None,
    ) -> None:
        if target_dimensions is not None:
            raise ValueError(
                f"Embedding model '{model_id}' does not support target_dimensions."
            )
        self.model_id = model_id
        self.dimensions = default_dimensions
        self._model_loader = model_loader

    def _get_model(self) -> Any:
        if self._model_loader is not None:
            try:
                return self._model_loader(self.model_id)
            except EmbeddingUnavailableError:
                raise
            except Exception as error:
                raise EmbeddingUnavailableError(
                    f"Could not load local model '{self.model_id}': {error}"
                ) from error

        if self.model_id in _MODEL_CACHE:
            return _MODEL_CACHE[self.model_id]

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise EmbeddingUnavailableError(
                f"Local model '{self.model_id}' requires the sentence-transformers "
                "package. Install sentence-transformers to use local dense models."
            ) from error

        try:
            model = SentenceTransformer(self.model_id)
        except Exception as error:
            raise EmbeddingUnavailableError(
                f"Failed to load SentenceTransformer model '{self.model_id}': {error}"
            ) from error

        _MODEL_CACHE[self.model_id] = model
        return model

    def embed_texts(self, texts: list[str]) -> list[DenseVector]:
        if not texts:
            return []
        model = self._get_model()
        try:
            encoded = model.encode(texts, normalize_embeddings=True)
        except EmbeddingUnavailableError:
            raise
        except Exception as error:
            raise EmbeddingUnavailableError(
                f"Local embedding inference failed for '{self.model_id}': {error}"
            ) from error

        vectors: list[DenseVector] = []
        for row in encoded:
            values = row.tolist() if hasattr(row, "tolist") else list(row)
            vectors.append([float(value) for value in values])
        if self.dimensions is None and vectors:
            self.dimensions = len(vectors[0])
        return vectors
