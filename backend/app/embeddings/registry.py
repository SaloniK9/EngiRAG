from collections.abc import Callable
from typing import Any

from app.embeddings.base import BaseEmbedder
from app.embeddings.ollama import OllamaClient
from app.embeddings.ollama_embedder import OllamaEmbedder
from app.embeddings.sentence_transformers import SentenceTransformerEmbedder
from app.embeddings.splade import SPLADEEmbedder

DEFAULT_EMBEDDING_MODEL_ID = "ollama:nomic-embed-text"

EMBEDDING_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "ollama:nomic-embed-text": {
        "label": "Ollama · nomic-embed-text",
        "provider": "ollama",
        "ollama_model": "nomic-embed-text",
        "embedding_type": "matryoshka",
        "default_dimensions": 768,
        "supports_matryoshka": True,
        "allowed_dimensions": [128, 256, 512, 768],
        "is_default": True,
        "description": "Matryoshka dense embeddings (768d default; truncatable to 128/256/512/768d for faster search and smaller storage).",
    },
    "ollama:mxbai-embed-large": {
        "label": "Ollama · mxbai-embed-large",
        "provider": "ollama",
        "ollama_model": "mxbai-embed-large",
        "embedding_type": "dense",
        "default_dimensions": 1024,
        "supports_matryoshka": False,
        "allowed_dimensions": None,
        "is_default": False,
        "description": "High-capacity Ollama dense embeddings (1024d; stronger semantic recall at higher compute/storage cost).",
    },
    "sentence-transformers/all-MiniLM-L6-v2": {
        "label": "Local · all-MiniLM-L6-v2",
        "provider": "sentence-transformers",
        "embedding_type": "dense",
        "default_dimensions": 384,
        "supports_matryoshka": False,
        "allowed_dimensions": None,
        "is_default": False,
        "description": "Lightweight local dense embeddings (384d; fast CPU encoding with lower nuance on complex specs).",
    },
    "sentence-transformers/all-mpnet-base-v2": {
        "label": "Local · all-mpnet-base-v2",
        "provider": "sentence-transformers",
        "embedding_type": "dense",
        "default_dimensions": 768,
        "supports_matryoshka": False,
        "allowed_dimensions": None,
        "is_default": False,
        "description": "Balanced local dense embeddings (768d; higher accuracy than MiniLM with slower CPU encoding).",
    },
    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1": {
        "label": "Local · multi-qa-MiniLM-L6-cos-v1",
        "provider": "sentence-transformers",
        "embedding_type": "dense",
        "default_dimensions": 384,
        "supports_matryoshka": False,
        "allowed_dimensions": None,
        "is_default": False,
        "description": "QA-tuned local dense embeddings (384d; optimized for asymmetric question-to-passage matching).",
    },
    "naver/splade-cocondenser-ensembledistil": {
        "label": "Local · SPLADE (sparse)",
        "provider": "transformers",
        "embedding_type": "sparse",
        "default_dimensions": None,
        "supports_matryoshka": False,
        "allowed_dimensions": None,
        "is_default": False,
        "description": "Learned sparse term-weight embeddings (SPLADE; combines exact engineering token matching with learned expansion).",
    },
}

_MODEL_ALIASES: dict[str, str] = {
    "nomic-embed-text": "ollama:nomic-embed-text",
    "mxbai-embed-large": "ollama:mxbai-embed-large",
}

CUSTOM_EMBEDDER_FACTORIES: dict[str, Callable[..., BaseEmbedder]] = {}


def register_embedder(
    model_id: str,
    spec: dict[str, Any],
    factory: Callable[..., BaseEmbedder],
) -> None:
    """Register an additional embedder (e.g., dense, sparse, multi_vector, multimodal)."""
    EMBEDDING_MODEL_SPECS[model_id] = dict(spec)
    CUSTOM_EMBEDDER_FACTORIES[model_id] = factory


def normalize_embedding_model_id(model_id: str | None) -> str:
    if not model_id:
        return DEFAULT_EMBEDDING_MODEL_ID
    return _MODEL_ALIASES.get(model_id, model_id)


def validate_embedding_selection(
    model_id: str | None,
    target_dimensions: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve canonical model ID and validate target_dimensions against model rules."""
    canonical = normalize_embedding_model_id(model_id)
    spec = EMBEDDING_MODEL_SPECS.get(canonical)
    if spec is None:
        available = ", ".join(EMBEDDING_MODEL_SPECS)
        raise ValueError(
            f"Unsupported embedding model '{model_id}'. Choose from: {available}."
        )
    if target_dimensions is not None:
        if not spec.get("supports_matryoshka", False):
            raise ValueError(
                f"Embedding model '{canonical}' does not support target_dimensions."
            )
        allowed = spec.get("allowed_dimensions") or []
        if target_dimensions not in allowed:
            raise ValueError(
                f"target_dimensions={target_dimensions} is not allowed for '{canonical}'. "
                f"Allowed dimensions: {allowed}."
            )
    return canonical, spec


def get_embedder(
    model_id: str | None = None,
    *,
    target_dimensions: int | None = None,
    ollama_client: OllamaClient | None = None,
    sentence_transformer_loader: Callable[[str], Any] | None = None,
    splade_encode_fn: Callable[[list[str]], list[dict[str, float]]] | None = None,
) -> BaseEmbedder:
    """Instantiate a configured embedder by registry ID."""
    canonical, spec = validate_embedding_selection(model_id, target_dimensions)

    if canonical in CUSTOM_EMBEDDER_FACTORIES:
        return CUSTOM_EMBEDDER_FACTORIES[canonical](
            model_id=canonical,
            target_dimensions=target_dimensions,
            ollama_client=ollama_client,
        )

    provider = spec["provider"]
    if provider == "ollama":
        return OllamaEmbedder(
            ollama_client,
            model_id=canonical,
            ollama_model_name=spec["ollama_model"],
            default_dimensions=spec["default_dimensions"],
            supports_matryoshka=bool(spec["supports_matryoshka"]),
            allowed_dimensions=spec.get("allowed_dimensions"),
            target_dimensions=target_dimensions,
        )
    if provider == "sentence-transformers":
        return SentenceTransformerEmbedder(
            canonical,
            default_dimensions=spec.get("default_dimensions"),
            target_dimensions=target_dimensions,
            model_loader=sentence_transformer_loader,
        )
    if provider == "transformers":
        return SPLADEEmbedder(
            canonical,
            target_dimensions=target_dimensions,
            encode_fn=splade_encode_fn,
        )
    raise ValueError(f"Unsupported embedding provider '{provider}' for '{canonical}'.")


def list_embedding_models() -> list[dict[str, Any]]:
    return [
        {
            "id": model_id,
            "label": spec["label"],
            "provider": spec["provider"],
            "embedding_type": spec["embedding_type"],
            "default_dimensions": spec["default_dimensions"],
            "supports_matryoshka": bool(spec["supports_matryoshka"]),
            "allowed_dimensions": spec.get("allowed_dimensions"),
            "is_default": bool(spec.get("is_default", False)),
            "description": spec["description"],
        }
        for model_id, spec in EMBEDDING_MODEL_SPECS.items()
    ]
