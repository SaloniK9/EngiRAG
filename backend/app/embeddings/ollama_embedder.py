from app.embeddings.base import (
    BaseEmbedder,
    DenseVector,
    EmbeddingType,
    truncate_and_normalize,
)
from app.embeddings.ollama import OllamaClient, OllamaUnavailableError


class OllamaEmbedder(BaseEmbedder):
    """Dense and Matryoshka embedder backed by a running Ollama instance."""

    def __init__(
        self,
        client: OllamaClient | None,
        *,
        model_id: str = "ollama:nomic-embed-text",
        ollama_model_name: str = "nomic-embed-text",
        default_dimensions: int = 768,
        supports_matryoshka: bool = False,
        allowed_dimensions: list[int] | None = None,
        target_dimensions: int | None = None,
    ) -> None:
        if client is None:
            raise OllamaUnavailableError(
                f"Ollama client is required for embedding model '{model_id}'."
            )
        self.client = client
        self.model_id = model_id
        self.ollama_model_name = ollama_model_name
        self.supports_matryoshka = supports_matryoshka
        self.allowed_dimensions = (
            list(allowed_dimensions) if allowed_dimensions is not None else None
        )
        self.target_dimensions = target_dimensions

        if target_dimensions is not None:
            if not supports_matryoshka:
                raise ValueError(
                    f"Embedding model '{model_id}' does not support target_dimensions."
                )
            if (
                allowed_dimensions is not None
                and target_dimensions not in allowed_dimensions
            ):
                raise ValueError(
                    f"target_dimensions={target_dimensions} is not in allowed_dimensions "
                    f"{allowed_dimensions} for '{model_id}'."
                )
            self.dimensions = target_dimensions
        else:
            self.dimensions = default_dimensions

        self.embedding_type: EmbeddingType = (
            "matryoshka" if supports_matryoshka else "dense"
        )

    def embed_texts(self, texts: list[str]) -> list[DenseVector]:
        if not texts:
            return []
        if (
            self.ollama_model_name == getattr(self.client, "embedding_model", None)
        ):
            vectors = self.client.embed(texts)
        else:
            try:
                vectors = self.client.embed(texts, model=self.ollama_model_name)
            except TypeError:
                # Preserve compatibility with minimal test doubles that define embed(texts).
                vectors = self.client.embed(texts)

        if self.target_dimensions is not None:
            return [
                truncate_and_normalize(vector, self.target_dimensions)
                for vector in vectors
            ]
        return vectors
