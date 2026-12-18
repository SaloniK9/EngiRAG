from dataclasses import dataclass
from typing import Any

from app.retrieval.ensemble import EnsembleRetriever

DEFAULT_CROSS_ENCODER_MODEL = "BAAI/bge-reranker-base"

RETRIEVAL_STRATEGY_SPECS: dict[str, dict[str, Any]] = {
    "bm25": {
        "id": "bm25",
        "label": "BM25",
        "description": "Exact keyword & engineering identifier/unit lexical ranking.",
        "requires_embeddings": False,
        "requires_ollama": False,
        "parameters": [],
        "defaults": {},
        "fields": [],
    },
    "dense": {
        "id": "dense",
        "label": "Dense",
        "description": "Vector cosine similarity over the active embedding model and vector store.",
        "requires_embeddings": True,
        "requires_ollama": False,
        "parameters": [],
        "defaults": {},
        "fields": [],
    },
    "sparse": {
        "id": "sparse",
        "label": "Sparse · SPLADE",
        "description": "Learned sparse term-weight dot-product scoring (SPLADE).",
        "requires_embeddings": True,
        "requires_ollama": False,
        "parameters": [],
        "defaults": {},
        "fields": [],
    },
    "hybrid": {
        "id": "hybrid",
        "label": "Hybrid · BM25 + Embed (RRF)",
        "description": "Reciprocal Rank Fusion combining BM25 lexical and vector similarity.",
        "requires_embeddings": True,
        "requires_ollama": False,
        "parameters": [],
        "defaults": {},
        "fields": [],
    },
    "dense_sparse": {
        "id": "dense_sparse",
        "label": "Hybrid · Dense + SPLADE (RRF)",
        "description": "Reciprocal Rank Fusion combining dense embeddings with SPLADE sparse vectors.",
        "requires_embeddings": True,
        "requires_ollama": False,
        "parameters": [],
        "defaults": {},
        "fields": [],
    },
    "rerank": {
        "id": "rerank",
        "label": "Hybrid + Reranking",
        "description": "Retrieves hybrid candidates and reranks with the selected reranker (lexical, cross-encoder, or LLM).",
        "requires_embeddings": True,
        "requires_ollama": False,
        "parameters": [],
        "defaults": {},
        "fields": [],
    },
    "mmr": {
        "id": "mmr",
        "label": "MMR (Diverse Dense)",
        "description": "Maximal Marginal Relevance balancing query relevance against inter-chunk diversity.",
        "requires_embeddings": True,
        "requires_ollama": False,
        "parameters": ["fetch_k", "lambda_mult"],
        "defaults": {"fetch_k": 20, "lambda_mult": 0.5},
        "fields": [
            {
                "name": "fetch_k",
                "label": "Candidate pool (fetch_k)",
                "type": "integer",
                "min": 1,
                "max": 200,
                "default": 20,
            },
            {
                "name": "lambda_mult",
                "label": "Relevance vs diversity (lambda_mult)",
                "type": "number",
                "min": 0.0,
                "max": 1.0,
                "step": 0.05,
                "default": 0.5,
            },
        ],
    },
    "self_query": {
        "id": "self_query",
        "label": "Self-Query (Filter + Semantic)",
        "description": "Uses Ollama to extract metadata filters (file, section, pages) and a clean semantic query.",
        "requires_embeddings": True,
        "requires_ollama": True,
        "parameters": [],
        "defaults": {},
        "fields": [],
    },
    "multi_vector": {
        "id": "multi_vector",
        "label": "Multi-Vector (Summary/QA)",
        "description": "Searches concise chunk summaries & questions while returning full parent chunk text.",
        "requires_embeddings": True,
        "requires_ollama": True,
        "parameters": [],
        "defaults": {},
        "fields": [],
    },
    "ensemble": {
        "id": "ensemble",
        "label": "Ensemble (Weighted)",
        "description": "Weighted normalized score fusion across configurable retrievers (bm25, dense, sparse).",
        "requires_embeddings": True,
        "requires_ollama": False,
        "parameters": ["ensemble_retrievers", "ensemble_weights"],
        "defaults": {
            "ensemble_retrievers": ["bm25", "dense"],
            "ensemble_weights": [0.3, 0.7],
        },
        "fields": [
            {
                "name": "ensemble_retrievers",
                "label": "Retrievers",
                "type": "multi_select",
                "options": ["bm25", "dense", "sparse"],
                "default": ["bm25", "dense"],
            },
            {
                "name": "ensemble_weights",
                "label": "Weights",
                "type": "weights",
                "min": 0.0,
                "max": 1.0,
                "step": 0.05,
                "default": [0.3, 0.7],
            },
        ],
    },
    "iterative": {
        "id": "iterative",
        "label": "Iterative (IRCoT)",
        "description": "Interleaves retrieval with Ollama reasoning steps to issue follow-up queries.",
        "requires_embeddings": True,
        "requires_ollama": True,
        "parameters": ["max_steps"],
        "defaults": {"max_steps": 2},
        "fields": [
            {
                "name": "max_steps",
                "label": "Max IRCoT steps",
                "type": "integer",
                "min": 1,
                "max": 5,
                "default": 2,
            }
        ],
    },
    "agentic": {
        "id": "agentic",
        "label": "Agentic Router",
        "description": "Bounded deterministic router across hybrid, dense, graph, and BM25 retrieval tools.",
        "requires_embeddings": True,
        "requires_ollama": False,
        "parameters": [],
        "defaults": {},
        "fields": [],
    },
    "graph": {
        "id": "graph",
        "label": "Graph Entities",
        "description": "Engineering identifier and numeric-unit entity overlap with BM25 fallback.",
        "requires_embeddings": False,
        "requires_ollama": False,
        "parameters": [],
        "defaults": {},
        "fields": [],
    },
}

POST_RETRIEVAL_SPECS: dict[str, Any] = {
    "rerankers": [
        {
            "id": "none",
            "label": "None",
            "description": "Keep retriever ranking directly.",
            "requires_ollama": False,
        },
        {
            "id": "lexical",
            "label": "Lexical (unit-aware)",
            "description": "Deterministic lexical coverage boost with strict unit/number priority.",
            "requires_ollama": False,
        },
        {
            "id": "cross_encoder",
            "label": "Cross-Encoder",
            "description": "Neural cross-encoder relevance scoring (e.g., BAAI/bge-reranker-base) + unit guard.",
            "requires_ollama": False,
            "default_model": DEFAULT_CROSS_ENCODER_MODEL,
            "models": ["BAAI/bge-reranker-base", "BAAI/bge-reranker-large"],
        },
        {
            "id": "llm",
            "label": "LLM Reranker (Ollama)",
            "description": "Scores candidate relevance via the configured Ollama generation model.",
            "requires_ollama": True,
        },
    ],
    "compressors": [
        {
            "id": "none",
            "label": "None",
            "description": "Pass full retrieved chunk text to generation.",
            "requires_ollama": False,
        },
        {
            "id": "extractive",
            "label": "Extractive (sentence filter)",
            "description": "Selects the highest-scoring sentences within max_context_tokens.",
            "requires_ollama": False,
        },
        {
            "id": "summarize",
            "label": "Summarize (Ollama)",
            "description": "Condenses noisy chunks via Ollama while preserving exact numbers and units.",
            "requires_ollama": True,
        },
    ],
    "orderings": [
        {
            "id": "descending",
            "label": "Descending score",
            "description": "Orders chunks strictly from highest to lowest relevance score.",
        },
        {
            "id": "lost_in_middle",
            "label": "Lost in the middle",
            "description": "Places highest-scoring chunks at the start and end of the context window.",
        },
    ],
    "defaults": {
        "reranker": "none",
        "rerank_model": DEFAULT_CROSS_ENCODER_MODEL,
        "compressor": "none",
        "max_context_tokens": 1500,
        "deduplicate": False,
        "ordering": "descending",
    },
    "constraints": {
        "max_context_tokens": {"min": 100, "max": 16000, "default": 1500},
    },
    "compatibility_rules": [
        "mmr requires a dense or matryoshka embedding model (not bm25-only or sparse).",
        "mmr lambda_mult must be between 0.0 and 1.0; fetch_k must be between 1 and 200.",
        "ensemble weights must be non-negative and sum to > 0.",
        "hyde query transform is incompatible with bm25-only retrieval.",
    ],
}

_ALL_RETRIEVAL_PARAMS = {
    "fetch_k",
    "lambda_mult",
    "ensemble_retrievers",
    "ensemble_weights",
    "max_steps",
}


@dataclass(frozen=True)
class ResolvedRetrievalParams:
    strategy: str
    fetch_k: int = 20
    lambda_mult: float = 0.5
    ensemble_retrievers: tuple[str, ...] = ("bm25", "dense")
    ensemble_weights: tuple[float, ...] = (0.3, 0.7)
    max_steps: int = 2


@dataclass(frozen=True)
class ResolvedPostRetrievalConfig:
    reranker: str = "none"
    rerank_model: str = DEFAULT_CROSS_ENCODER_MODEL
    compressor: str = "none"
    max_context_tokens: int = 1500
    deduplicate: bool = False
    ordering: str = "descending"


def list_retrieval_options() -> dict[str, Any]:
    return {
        "retrieval_strategies": [dict(spec) for spec in RETRIEVAL_STRATEGY_SPECS.values()],
        "post_retrieval": dict(POST_RETRIEVAL_SPECS),
    }


def resolve_retrieval_params(
    strategy: str,
    raw_params: dict[str, Any] | None = None,
) -> ResolvedRetrievalParams:
    if strategy not in RETRIEVAL_STRATEGY_SPECS:
        available = ", ".join(RETRIEVAL_STRATEGY_SPECS)
        raise ValueError(
            f"Unsupported retrieval_strategy '{strategy}'. Choose from: {available}."
        )

    cleaned = {k: v for k, v in (raw_params or {}).items() if v is not None}
    unknown = sorted(set(cleaned) - _ALL_RETRIEVAL_PARAMS)
    if unknown:
        raise ValueError(
            f"Unsupported retrieval parameter(s): {', '.join(unknown)}."
        )

    spec = RETRIEVAL_STRATEGY_SPECS[strategy]
    allowed = set(spec.get("parameters") or [])
    disallowed = sorted(set(cleaned) - allowed)
    if disallowed:
        raise ValueError(
            f"Retrieval strategy '{strategy}' does not accept parameter(s): "
            f"{', '.join(disallowed)}."
        )

    if strategy == "mmr":
        fetch_k_raw = cleaned.get("fetch_k", 20)
        if isinstance(fetch_k_raw, bool) or not isinstance(fetch_k_raw, int):
            raise ValueError("fetch_k must be an integer.")
        if fetch_k_raw < 1 or fetch_k_raw > 200:
            raise ValueError("fetch_k must be between 1 and 200.")

        lambda_raw = cleaned.get("lambda_mult", 0.5)
        if isinstance(lambda_raw, bool) or not isinstance(lambda_raw, (int, float)):
            raise ValueError("lambda_mult must be a number between 0.0 and 1.0.")
        lambda_val = float(lambda_raw)
        if not 0.0 <= lambda_val <= 1.0:
            raise ValueError("lambda_mult must be between 0.0 and 1.0.")
        return ResolvedRetrievalParams(
            strategy=strategy,
            fetch_k=fetch_k_raw,
            lambda_mult=lambda_val,
        )

    if strategy == "ensemble":
        retrievers_raw = cleaned.get("ensemble_retrievers", ["bm25", "dense"])
        weights_raw = cleaned.get("ensemble_weights")
        if not isinstance(retrievers_raw, list) or not all(
            isinstance(item, str) for item in retrievers_raw
        ):
            raise ValueError("ensemble_retrievers must be a list of retriever names.")
        if weights_raw is None:
            weights_list = (
                [0.3, 0.7]
                if retrievers_raw == ["bm25", "dense"]
                else [1.0 / len(retrievers_raw)] * len(retrievers_raw)
                if retrievers_raw
                else []
            )
        else:
            if not isinstance(weights_raw, list) or any(
                isinstance(w, bool) or not isinstance(w, (int, float))
                for w in weights_raw
            ):
                raise ValueError("ensemble_weights must be a list of numeric weights.")
            weights_list = [float(w) for w in weights_raw]

        normalized_weights = EnsembleRetriever.validate_weights(
            retrievers_raw, weights_list
        )
        return ResolvedRetrievalParams(
            strategy=strategy,
            ensemble_retrievers=tuple(retrievers_raw),
            ensemble_weights=tuple(normalized_weights),
        )

    if strategy == "iterative":
        max_steps_raw = cleaned.get("max_steps", 2)
        if isinstance(max_steps_raw, bool) or not isinstance(max_steps_raw, int):
            raise ValueError("max_steps must be an integer.")
        if max_steps_raw < 1 or max_steps_raw > 5:
            raise ValueError("max_steps must be between 1 and 5.")
        return ResolvedRetrievalParams(strategy=strategy, max_steps=max_steps_raw)

    return ResolvedRetrievalParams(strategy=strategy)


def resolve_post_retrieval_config(
    *,
    retrieval_strategy: str,
    reranker: str | None = None,
    rerank_model: str | None = None,
    compressor: str | None = None,
    max_context_tokens: int | None = None,
    deduplicate: bool | None = None,
    ordering: str | None = None,
) -> ResolvedPostRetrievalConfig:
    resolved_reranker = reranker
    if resolved_reranker is None:
        resolved_reranker = "lexical" if retrieval_strategy == "rerank" else "none"
    if resolved_reranker not in {"none", "lexical", "cross_encoder", "llm"}:
        raise ValueError(
            f"Unsupported reranker '{resolved_reranker}'. "
            "Choose from: none, lexical, cross_encoder, llm."
        )

    resolved_model = DEFAULT_CROSS_ENCODER_MODEL
    if rerank_model is not None:
        if resolved_reranker != "cross_encoder":
            raise ValueError(
                f"rerank_model is only valid when reranker='cross_encoder' (got reranker='{resolved_reranker}')."
            )
        cleaned_model = rerank_model.strip()
        if not cleaned_model:
            raise ValueError("rerank_model cannot be blank.")
        resolved_model = cleaned_model

    resolved_compressor = compressor or "none"
    if resolved_compressor not in {"none", "extractive", "summarize"}:
        raise ValueError(
            f"Unsupported compressor '{resolved_compressor}'. "
            "Choose from: none, extractive, summarize."
        )

    resolved_tokens = 1500
    if max_context_tokens is not None:
        if isinstance(max_context_tokens, bool) or not isinstance(max_context_tokens, int):
            raise ValueError("max_context_tokens must be an integer.")
        if max_context_tokens < 100 or max_context_tokens > 16000:
            raise ValueError("max_context_tokens must be between 100 and 16000.")
        resolved_tokens = max_context_tokens

    resolved_ordering = ordering or "descending"
    if resolved_ordering not in {"descending", "lost_in_middle"}:
        raise ValueError(
            f"Unsupported ordering '{resolved_ordering}'. "
            "Choose from: descending, lost_in_middle."
        )

    return ResolvedPostRetrievalConfig(
        reranker=resolved_reranker,
        rerank_model=resolved_model,
        compressor=resolved_compressor,
        max_context_tokens=resolved_tokens,
        deduplicate=bool(deduplicate),
        ordering=resolved_ordering,
    )
