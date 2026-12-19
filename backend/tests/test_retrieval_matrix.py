from benchmarks.retrieval_matrix import (
    _build_configurations,
    _summarize_questions,
)


def test_matrix_expands_supported_models_and_records_deferred_strategies() -> None:
    configurations, skipped = _build_configurations(
        ("fixed",),
        (
            "bm25",
            "dense",
            "hybrid",
            "self_query",
            "sparse",
            "graph",
        ),
        ["ollama:nomic-embed-text"],
        (128, 768),
    )

    assert len(configurations) == 6
    assert {
        (item["retrieval_strategy"], item["target_dimensions"])
        for item in configurations
        if item["embedding_model"] is not None
    } == {
        ("dense", 128),
        ("dense", 768),
        ("hybrid", 128),
        ("hybrid", 768),
    }
    assert {item["retrieval_strategy"] for item in skipped} == {
        "self_query",
        "sparse",
    }


def test_matrix_summary_excludes_unanswerable_questions_from_retrieval_metrics() -> None:
    summary = _summarize_questions(
        [
            {
                "category": "basic_factual",
                "metrics": {
                    "recall_at_5": 1.0,
                    "mrr": 1.0,
                    "ndcg_at_5": 1.0,
                },
                "latency_ms": {
                    "api_wall": 14.0,
                    "retrieval": 12.0,
                    "index_lookup": 2.0,
                },
            },
            {
                "category": "unanswerable",
                "metrics": {
                    "recall_at_5": None,
                    "mrr": None,
                    "ndcg_at_5": None,
                },
                "latency_ms": {
                    "api_wall": 11.0,
                    "retrieval": 10.0,
                    "index_lookup": 1.0,
                },
            },
        ]
    )

    assert summary["overall"]["recall_at_5"]["n"] == 1
    assert summary["overall"]["latency_ms"]["index_lookup"]["mean"] == 1.5
    assert summary["unanswerable"]["recall_at_5"]["n"] == 0
    assert summary["unanswerable"]["recall_at_5"]["mean"] is None
