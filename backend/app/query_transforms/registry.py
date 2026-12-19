from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.embeddings.ollama import OllamaClient
from app.query_transforms.base import (
    BaseQueryTransformer,
    QueryTransformStrategy,
    TransformedQuery,
)
from app.query_transforms.strategies import (
    DecompositionQueryTransformer,
    HydeQueryTransformer,
    MultiQueryTransformer,
    NoneQueryTransformer,
    RewriteQueryTransformer,
    RoutingQueryTransformer,
    StepBackQueryTransformer,
)

DEFAULT_QUERY_TRANSFORM: QueryTransformStrategy = "none"

QUERY_TRANSFORM_SPECS: dict[str, dict[str, Any]] = {
    "none": {
        "id": "none",
        "label": "None (pass-through)",
        "description": "Searches the original user query directly without LLM transformation.",
        "requires_ollama": False,
        "supports_bm25": True,
        "is_default": True,
        "parameters": [],
        "defaults": {},
        "fields": [],
    },
    "rewrite": {
        "id": "rewrite",
        "label": "Query Rewrite",
        "description": "Clarifies technical phrasing via Ollama while preserving exact model IDs, numbers, and units.",
        "requires_ollama": True,
        "supports_bm25": True,
        "is_default": False,
        "parameters": [],
        "defaults": {},
        "fields": [],
    },
    "multi_query": {
        "id": "multi_query",
        "label": "Multi-Query (RAG-Fusion)",
        "description": "Generates multiple query paraphrases and fuses their retrieved rankings with RRF.",
        "requires_ollama": True,
        "supports_bm25": True,
        "is_default": False,
        "parameters": ["num_queries"],
        "defaults": {"num_queries": 3},
        "fields": [
            {
                "name": "num_queries",
                "label": "Num queries",
                "type": "integer",
                "min": 2,
                "max": 5,
                "default": 3,
            }
        ],
    },
    "hyde": {
        "id": "hyde",
        "label": "HyDE (Hypothetical Doc)",
        "description": "Generates a technical hypothetical passage to embed and match against vector indexes.",
        "requires_ollama": True,
        "supports_bm25": False,
        "is_default": False,
        "parameters": [],
        "defaults": {},
        "fields": [],
    },
    "step_back": {
        "id": "step_back",
        "label": "Step-Back Prompting",
        "description": "Adds one broader conceptual question alongside the specific query and fuses both.",
        "requires_ollama": True,
        "supports_bm25": True,
        "is_default": False,
        "parameters": [],
        "defaults": {},
        "fields": [],
    },
    "decomposition": {
        "id": "decomposition",
        "label": "Query Decomposition",
        "description": "Splits multi-hop questions into independent sub-questions and merges retrieved evidence.",
        "requires_ollama": True,
        "supports_bm25": True,
        "is_default": False,
        "parameters": ["max_sub_queries"],
        "defaults": {"max_sub_queries": 3},
        "fields": [
            {
                "name": "max_sub_queries",
                "label": "Max sub-questions",
                "type": "integer",
                "min": 2,
                "max": 4,
                "default": 3,
            }
        ],
    },
    "routing": {
        "id": "routing",
        "label": "Query Routing",
        "description": "Classifies the query and dispatches to bm25, dense, or hybrid retrieval automatically.",
        "requires_ollama": True,
        "supports_bm25": True,
        "is_default": False,
        "parameters": [],
        "defaults": {},
        "fields": [],
    },
}

CUSTOM_TRANSFORMER_FACTORIES: dict[str, Callable[..., BaseQueryTransformer]] = {}

_ALL_TRANSFORM_PARAMS = {"num_queries", "max_sub_queries"}


@dataclass(frozen=True)
class ResolvedQueryTransformConfig:
    strategy: str
    params: dict[str, int]


def register_query_transformer(
    strategy_id: str,
    spec: dict[str, Any],
    factory: Callable[..., BaseQueryTransformer],
) -> None:
    """Register an additional query transformation strategy."""
    QUERY_TRANSFORM_SPECS[strategy_id] = dict(spec)
    CUSTOM_TRANSFORMER_FACTORIES[strategy_id] = factory


def list_query_transform_strategies() -> list[dict[str, Any]]:
    return [dict(spec) for spec in QUERY_TRANSFORM_SPECS.values()]


def _parse_int_param(name: str, value: Any, *, min_val: int, max_val: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Transform parameter '{name}' must be an integer.")
    if value < min_val or value > max_val:
        raise ValueError(
            f"Transform parameter '{name}' must be between {min_val} and {max_val}."
        )
    return int(value)


def resolve_query_transform_config(
    strategy: str | None = None,
    params: dict[str, Any] | None = None,
    *,
    retrieval_strategy: str | None = None,
) -> ResolvedQueryTransformConfig:
    resolved_strategy = (strategy or DEFAULT_QUERY_TRANSFORM).strip()
    if resolved_strategy not in QUERY_TRANSFORM_SPECS:
        available = ", ".join(QUERY_TRANSFORM_SPECS)
        raise ValueError(
            f"Unsupported query_transform '{strategy}'. Choose from: {available}."
        )

    spec = QUERY_TRANSFORM_SPECS[resolved_strategy]
    if retrieval_strategy == "bm25" and not spec.get("supports_bm25", True):
        raise ValueError(
            f"Query transform '{resolved_strategy}' requires vector embeddings and cannot be used with 'bm25' retrieval."
        )

    raw_params = {
        key: value for key, value in (params or {}).items() if value is not None
    }
    unknown = sorted(set(raw_params) - _ALL_TRANSFORM_PARAMS)
    if unknown:
        raise ValueError(
            f"Unsupported query transform parameter(s): {', '.join(unknown)}."
        )

    allowed = set(spec.get("parameters") or [])
    disallowed = sorted(set(raw_params) - allowed)
    if disallowed:
        raise ValueError(
            f"Query transform '{resolved_strategy}' does not accept parameter(s): "
            f"{', '.join(disallowed)}."
        )

    defaults: dict[str, int] = dict(spec.get("defaults") or {})
    resolved_params: dict[str, int] = {}
    if resolved_strategy == "multi_query":
        resolved_params["num_queries"] = _parse_int_param(
            "num_queries",
            raw_params.get("num_queries", defaults["num_queries"]),
            min_val=2,
            max_val=5,
        )
    elif resolved_strategy == "decomposition":
        resolved_params["max_sub_queries"] = _parse_int_param(
            "max_sub_queries",
            raw_params.get("max_sub_queries", defaults["max_sub_queries"]),
            min_val=2,
            max_val=4,
        )

    return ResolvedQueryTransformConfig(
        strategy=resolved_strategy,
        params=resolved_params,
    )


def get_query_transformer(
    strategy: str | None = None,
    *,
    ollama: OllamaClient | None = None,
) -> BaseQueryTransformer:
    resolved = resolve_query_transform_config(strategy)
    if resolved.strategy in CUSTOM_TRANSFORMER_FACTORIES:
        return CUSTOM_TRANSFORMER_FACTORIES[resolved.strategy](ollama=ollama)
    if resolved.strategy == "none":
        return NoneQueryTransformer()
    if resolved.strategy == "rewrite":
        return RewriteQueryTransformer(ollama=ollama)
    if resolved.strategy == "multi_query":
        return MultiQueryTransformer(ollama=ollama)
    if resolved.strategy == "hyde":
        return HydeQueryTransformer(ollama=ollama)
    if resolved.strategy == "step_back":
        return StepBackQueryTransformer(ollama=ollama)
    if resolved.strategy == "decomposition":
        return DecompositionQueryTransformer(ollama=ollama)
    if resolved.strategy == "routing":
        return RoutingQueryTransformer(ollama=ollama)
    raise ValueError(f"Unsupported query_transform '{resolved.strategy}'.")
