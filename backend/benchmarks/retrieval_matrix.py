import argparse
import csv
import gc
import hashlib
import json
import os
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from app.embeddings import OllamaClient
from app.embeddings.registry import EMBEDDING_MODEL_SPECS
from app.retrieval.options import RETRIEVAL_STRATEGY_SPECS

from benchmarks.dataset import load_dataset
from benchmarks.metrics import (
    mean_reciprocal_rank,
    metric_summary,
    ndcg_at_k,
    recall_at_k,
)


TOP_K = 5
DEFAULT_CHUNKING_STRATEGIES = (
    "fixed",
    "recursive",
    "sliding_window",
    "sentence",
    "structure_aware",
    "semantic",
    "parent_child",
    "sentence_window",
    "contextual",
)
DEFAULT_RETRIEVAL_STRATEGIES = tuple(RETRIEVAL_STRATEGY_SPECS)
RETRIEVALS_REQUIRING_GENERATION = {"self_query", "multi_vector", "iterative"}
RETRIEVALS_NOT_SCREENED = {"sparse", "dense_sparse"}


def run_retrieval_matrix(
    dataset_path: Path,
    source_dir: Path,
    output_path: Path,
    csv_path: Path,
    *,
    chunking_strategies: tuple[str, ...] = DEFAULT_CHUNKING_STRATEGIES,
    retrieval_strategies: tuple[str, ...] = DEFAULT_RETRIEVAL_STRATEGIES,
    embedding_models: tuple[str, ...] | None = None,
    dimensions: tuple[int, ...] | None = None,
    limit: int | None = None,
    question_ids: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    dataset = load_dataset(dataset_path, source_dir)
    if limit is not None and limit < 1:
        raise ValueError("limit must be greater than zero.")
    questions = dataset["questions"]
    if question_ids is not None:
        selected_ids = set(question_ids)
        unknown_ids = selected_ids - {question["id"] for question in questions}
        if unknown_ids:
            raise ValueError(
                f"Unknown question ID(s): {', '.join(sorted(unknown_ids))}."
            )
        questions = [question for question in questions if question["id"] in selected_ids]
    if limit is not None:
        questions = questions[:limit]
    if not questions:
        raise ValueError("Select at least one frozen question.")
    previous_data_dir = os.environ.get("RAG_DATA_DIR")
    results: list[dict[str, Any]] = []
    selected_embeddings: list[str] = []
    ollama_models: list[str] = []
    ollama_available = False
    skipped: list[dict[str, str]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="rag-retrieval-matrix-") as temp_dir:
            scratch = Path(temp_dir)
            os.environ["RAG_DATA_DIR"] = str(scratch / "bootstrap")
            from app.config import (
                EMBEDDING_MODEL,
                GENERATION_MODEL,
                OLLAMA_BASE_URL,
                get_ollama_timeout_seconds,
            )

            ollama = OllamaClient(
                OLLAMA_BASE_URL,
                EMBEDDING_MODEL,
                GENERATION_MODEL,
                timeout=get_ollama_timeout_seconds(),
            )
            health = ollama.health()
            ollama_available = health.get("available") is True
            ollama_models = health.get("models", []) if ollama_available else []
            available_embeddings, unavailable_embedding_reasons = (
                _available_embedding_models(ollama_models)
            )
            if embedding_models is not None:
                selected_embeddings = [
                    model_id
                    for model_id in embedding_models
                    if model_id in available_embeddings
                ]
                for model_id in embedding_models:
                    if model_id not in available_embeddings:
                        unavailable_embedding_reasons[model_id] = (
                            "The requested model is not installed or available in this runtime."
                        )
            else:
                selected_embeddings = available_embeddings
            configurations, skipped = _build_configurations(
                chunking_strategies,
                retrieval_strategies,
                selected_embeddings,
                dimensions,
            )
            for model_id, reason in unavailable_embedding_reasons.items():
                skipped.append(
                    {
                        "embedding_model": model_id,
                        "reason": reason,
                    }
                )
            from fastapi.testclient import TestClient

            from app.main import create_app

            for chunking_strategy in chunking_strategies:
                strategy_configs = [
                    config
                    for config in configurations
                    if config["chunking_strategy"] == chunking_strategy
                ]
                if not strategy_configs:
                    continue
                if (
                    chunking_strategy == "semantic"
                    and EMBEDDING_MODEL not in {
                        str(model).split(":", 1)[0] for model in ollama_models
                    }
                ):
                    skipped.append(
                        {
                            "chunking_strategy": chunking_strategy,
                            "reason": (
                                f"Semantic chunking requires the configured Ollama "
                                f"embedding model '{EMBEDDING_MODEL}'."
                            ),
                        }
                    )
                    continue
                app_data_dir = scratch / chunking_strategy
                with TestClient(create_app(data_dir=app_data_dir, ollama=ollama)) as client:
                    chunk_page_map, upload_latency_ms = _upload_corpus(
                        client,
                        source_dir,
                        [
                            document
                            for document in dataset["source_documents"]
                            if document["name"]
                            in {question["source_document"] for question in questions}
                        ],
                        chunking_strategy,
                    )
                    for configuration in strategy_configs:
                        result = _evaluate_configuration(
                            client,
                            configuration,
                            questions,
                            chunk_page_map,
                        )
                        result["chunk_count"] = sum(
                            len(chunk_ids)
                            for pages in chunk_page_map.values()
                            for chunk_ids in pages.values()
                        )
                        result["upload_latency_ms"] = round(upload_latency_ms, 2)
                        results.append(result)
                        summary = result["summary"]["overall"]
                        print(
                            f"{chunking_strategy}/{configuration['retrieval_strategy']} "
                            f"{configuration.get('embedding_model') or 'no-embedding'} "
                            f"Recall@5={summary['recall_at_5']['mean']} "
                            f"MRR={summary['mrr']['mean']}",
                            flush=True,
                        )
                del client
                gc.collect()
    finally:
        if previous_data_dir is None:
            os.environ.pop("RAG_DATA_DIR", None)
        else:
            os.environ["RAG_DATA_DIR"] = previous_data_dir

    report: dict[str, Any] = {
        "experiment_id": "retrieval-matrix-frozen-v0.1",
        "status": (
            "partial"
            if limit is not None or question_ids is not None
            else "complete_with_skips"
            if skipped
            else "complete"
        ),
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_id": dataset["dataset_id"],
        "dataset_version": dataset["version"],
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "question_ids": [question["id"] for question in questions],
        "configuration": {
            "top_k": TOP_K,
            "chunking_strategies": list(chunking_strategies),
            "retrieval_strategies": list(retrieval_strategies),
            "embedding_models_tested": selected_embeddings,
            "ollama_available": ollama_available,
            "ollama_models": ollama_models,
            "generation": "not run; retrieval-only screening",
        },
        "evaluation": {
            "question_count": len(questions),
            "answerable_question_count": sum(
                question["answerability"] == "answerable" for question in questions
            ),
            "unanswerable_question_count": sum(
                question["answerability"] == "unanswerable" for question in questions
            ),
            "metric_method": (
                "Recall@5, MRR, and nDCG@5 use binary relevance for all chunks "
                "on the frozen question's named source-document pages. Unanswerable "
                "questions have no relevant-page labels and are excluded."
            ),
            "results": results,
            "skipped": skipped,
        },
        "limitations": [
            "This stage measures retrieval only; it does not score answer correctness, faithfulness, or Gemini latency.",
            "Only embedding models available in the local Ollama installation are auto-selected; optional local Sentence Transformers and SPLADE providers are not downloaded.",
            "self_query, multi_vector, and iterative use generation during retrieval and are deferred; sparse and dense_sparse require a SPLADE embedding configuration.",
            "The first dense/hybrid request includes lazy document embedding and caching; report retrieval latency alongside index_lookup and API wall-time values.",
            "Results are specific to the frozen v0.1 PDF set and its source-page relevance labels.",
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    _write_csv(csv_path, results)
    return report


def _available_embedding_models(
    ollama_models: object,
) -> tuple[list[str], dict[str, str]]:
    installed = {
        str(model).split(":", 1)[0]
        for model in ollama_models
        if isinstance(model, str)
    } if isinstance(ollama_models, list) else set()
    available: list[str] = []
    unavailable: dict[str, str] = {}
    for model_id, spec in EMBEDDING_MODEL_SPECS.items():
        if spec.get("provider") != "ollama":
            unavailable[model_id] = (
                "Optional non-Ollama provider is excluded from automatic screening."
            )
            continue
        ollama_model = str(spec["ollama_model"]).split(":", 1)[0]
        if ollama_model in installed:
            available.append(model_id)
        else:
            unavailable[model_id] = (
                f"Ollama model '{spec['ollama_model']}' is not installed."
            )
    return available, unavailable


def _build_configurations(
    chunking_strategies: tuple[str, ...],
    retrieval_strategies: tuple[str, ...],
    embedding_models: list[str],
    dimensions: tuple[int, ...] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    configurations: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for chunking_strategy in chunking_strategies:
        for retrieval_strategy in retrieval_strategies:
            if retrieval_strategy not in RETRIEVAL_STRATEGY_SPECS:
                skipped.append(
                    {
                        "chunking_strategy": chunking_strategy,
                        "retrieval_strategy": retrieval_strategy,
                        "reason": "Unknown retrieval strategy.",
                    }
                )
                continue
            if retrieval_strategy in RETRIEVALS_REQUIRING_GENERATION:
                skipped.append(
                    {
                        "chunking_strategy": chunking_strategy,
                        "retrieval_strategy": retrieval_strategy,
                        "reason": "Uses generation during retrieval; deferred from this retrieval-only stage.",
                    }
                )
                continue
            if retrieval_strategy in RETRIEVALS_NOT_SCREENED:
                skipped.append(
                    {
                        "chunking_strategy": chunking_strategy,
                        "retrieval_strategy": retrieval_strategy,
                        "reason": "Requires a separately configured SPLADE sparse embedder.",
                    }
                )
                continue

            if retrieval_strategy in {"bm25", "graph"}:
                configurations.append(
                    {
                        "chunking_strategy": chunking_strategy,
                        "retrieval_strategy": retrieval_strategy,
                        "embedding_model": None,
                        "target_dimensions": None,
                    }
                )
                continue

            if not embedding_models:
                skipped.append(
                    {
                        "chunking_strategy": chunking_strategy,
                        "retrieval_strategy": retrieval_strategy,
                        "reason": "No compatible embedding model is available.",
                    }
                )
                continue
            for model_id in embedding_models:
                model_spec = EMBEDDING_MODEL_SPECS[model_id]
                allowed_dimensions = model_spec.get("allowed_dimensions")
                if allowed_dimensions:
                    selected_dimensions = (
                        [value for value in dimensions if value in allowed_dimensions]
                        if dimensions is not None
                        else list(allowed_dimensions)
                    )
                    if not selected_dimensions:
                        skipped.append(
                            {
                                "chunking_strategy": chunking_strategy,
                                "retrieval_strategy": retrieval_strategy,
                                "embedding_model": model_id,
                                "reason": "No requested Matryoshka dimensions are supported.",
                            }
                        )
                        continue
                else:
                    selected_dimensions = [None]
                for target_dimensions in selected_dimensions:
                    configurations.append(
                        {
                            "chunking_strategy": chunking_strategy,
                            "retrieval_strategy": retrieval_strategy,
                            "embedding_model": model_id,
                            "target_dimensions": target_dimensions,
                        }
                    )
    return configurations, skipped


def _upload_corpus(
    client: Any,
    source_dir: Path,
    source_documents: list[dict[str, Any]],
    chunking_strategy: str,
) -> tuple[dict[str, dict[int, set[str]]], float]:
    page_chunks: dict[str, dict[int, set[str]]] = {}
    upload_started = time.perf_counter()
    for document in source_documents:
        path = source_dir / document["name"]
        form_data: dict[str, str] = {
            "chunking_strategy": chunking_strategy,
            "chunk_unit": "chars",
        }
        if chunking_strategy == "contextual":
            form_data["context_prompt_mode"] = "off"
        response = client.post(
            "/api/documents",
            files={"file": (path.name, path.read_bytes(), "application/pdf")},
            data=form_data,
        )
        if response.status_code != 201:
            raise RuntimeError(
                f"Could not index {path.name} with {chunking_strategy}: "
                f"{response.status_code} {response.text}"
            )
        document_id = response.json()["document"]["id"]
        chunks_response = client.get(f"/api/documents/{document_id}/chunks")
        if chunks_response.status_code != 200:
            raise RuntimeError(
                f"Could not read chunks for {path.name}: "
                f"{chunks_response.status_code} {chunks_response.text}"
            )
        by_page: dict[int, set[str]] = {}
        for chunk in chunks_response.json():
            page_number = chunk.get("page_number")
            chunk_id = chunk.get("id")
            if isinstance(page_number, int) and isinstance(chunk_id, str):
                by_page.setdefault(page_number, set()).add(chunk_id)
        page_chunks[path.name] = by_page
    return page_chunks, (time.perf_counter() - upload_started) * 1000


def _evaluate_configuration(
    client: Any,
    configuration: dict[str, Any],
    questions: list[dict[str, Any]],
    page_chunks: dict[str, dict[int, set[str]]],
) -> dict[str, Any]:
    question_results: list[dict[str, Any]] = []
    for question in questions:
        payload: dict[str, Any] = {
            "query": question["question"],
            "retrieval_strategy": configuration["retrieval_strategy"],
            "top_k": TOP_K,
        }
        if configuration["embedding_model"] is not None:
            payload["embedding_model"] = configuration["embedding_model"]
        if configuration["target_dimensions"] is not None:
            payload["target_dimensions"] = configuration["target_dimensions"]
        if configuration["retrieval_strategy"] == "rerank":
            payload["reranker"] = "lexical"

        started = time.perf_counter()
        response = client.post("/api/retrieve", json=payload)
        wall_latency_ms = (time.perf_counter() - started) * 1000
        if response.status_code != 200:
            raise RuntimeError(
                f"Retrieval failed for {configuration}: "
                f"{response.status_code} {response.text}"
            )
        data = response.json()
        sources = data["sources"]
        retrieved_ids = [source["chunk_id"] for source in sources]
        relevant_ids: set[str] = set()
        if question["answerability"] == "answerable":
            relevant_ids = set().union(
                *(
                    page_chunks.get(question["source_document"], {}).get(page, set())
                    for page in question["source_pages"]
                )
            )
            if not relevant_ids:
                raise RuntimeError(
                    f"No relevant indexed chunks found for {question['id']} "
                    f"under {configuration['chunking_strategy']}."
                )
        metrics = {
            "recall_at_5": recall_at_k(retrieved_ids, relevant_ids, TOP_K),
            "mrr": mean_reciprocal_rank(retrieved_ids, relevant_ids),
            "ndcg_at_5": ndcg_at_k(retrieved_ids, relevant_ids, TOP_K),
        }
        timings = data.get("timings_ms", {})
        question_results.append(
            {
                "question_id": question["id"],
                "category": question["category"],
                "answerability": question["answerability"],
                "retrieved_chunk_ids": retrieved_ids,
                "relevant_chunk_count": len(relevant_ids),
                "metrics": metrics,
                "latency_ms": {
                    "api_wall": round(wall_latency_ms, 2),
                    "retrieval": timings.get("retrieval", round(wall_latency_ms, 2)),
                    "index_lookup": timings.get("index_lookup", 0.0),
                },
            }
        )

    return {
        **configuration,
        "question_count": len(question_results),
        "summary": _summarize_questions(question_results),
        "questions": question_results,
    }


def _summarize_questions(
    questions: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {"overall": questions}
    for question in questions:
        groups.setdefault(question["category"], []).append(question)

    summaries: dict[str, dict[str, Any]] = {}
    for category, items in groups.items():
        metrics = {
            metric: metric_summary(
                [item["metrics"][metric] for item in items]
            )
            for metric in ("recall_at_5", "mrr", "ndcg_at_5")
        }
        latencies = {
            key: [float(item["latency_ms"][key]) for item in items]
            for key in ("api_wall", "retrieval", "index_lookup")
        }
        summaries[category] = {
            "question_count": len(items),
            **metrics,
            "latency_ms": {
                name: {
                    "mean": round(statistics.mean(values), 2) if values else None,
                    "median": round(statistics.median(values), 2) if values else None,
                }
                for name, values in latencies.items()
            },
        }
    return summaries


def _write_csv(path: Path, results: list[dict[str, Any]]) -> None:
    fieldnames = [
        "chunking_strategy",
        "retrieval_strategy",
        "embedding_model",
        "target_dimensions",
        "category",
        "question_count",
        "recall_at_5_mean",
        "recall_at_5_ci95_low",
        "recall_at_5_ci95_high",
        "mrr_mean",
        "ndcg_at_5_mean",
        "api_wall_latency_mean_ms",
        "retrieval_latency_mean_ms",
        "index_lookup_latency_mean_ms",
    ]
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            for category, summary in result["summary"].items():
                recall = summary["recall_at_5"]
                interval = recall["ci95"] or [None, None]
                writer.writerow(
                    {
                        "chunking_strategy": result["chunking_strategy"],
                        "retrieval_strategy": result["retrieval_strategy"],
                        "embedding_model": result["embedding_model"],
                        "target_dimensions": result["target_dimensions"],
                        "category": category,
                        "question_count": summary["question_count"],
                        "recall_at_5_mean": recall["mean"],
                        "recall_at_5_ci95_low": interval[0],
                        "recall_at_5_ci95_high": interval[1],
                        "mrr_mean": summary["mrr"]["mean"],
                        "ndcg_at_5_mean": summary["ndcg_at_5"]["mean"],
                        "api_wall_latency_mean_ms": summary["latency_ms"][
                            "api_wall"
                        ]["mean"],
                        "retrieval_latency_mean_ms": summary["latency_ms"][
                            "retrieval"
                        ]["mean"],
                        "index_lookup_latency_mean_ms": summary["latency_ms"][
                            "index_lookup"
                        ]["mean"],
                    }
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Screen retrieval configurations on the frozen v0.1 dataset."
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--chunking-strategies",
        default=",".join(DEFAULT_CHUNKING_STRATEGIES),
    )
    parser.add_argument(
        "--retrieval-strategies",
        default=",".join(DEFAULT_RETRIEVAL_STRATEGIES),
    )
    parser.add_argument("--embedding-models")
    parser.add_argument("--dimensions")
    parser.add_argument("--question-ids")
    args = parser.parse_args()
    run_retrieval_matrix(
        args.dataset,
        args.source_dir,
        args.output,
        args.csv,
        chunking_strategies=tuple(args.chunking_strategies.split(",")),
        retrieval_strategies=tuple(args.retrieval_strategies.split(",")),
        embedding_models=(
            tuple(args.embedding_models.split(","))
            if args.embedding_models
            else None
        ),
        dimensions=(
            tuple(int(value) for value in args.dimensions.split(","))
            if args.dimensions
            else None
        ),
        limit=args.limit,
        question_ids=(
            tuple(args.question_ids.split(",")) if args.question_ids else None
        ),
    )


if __name__ == "__main__":
    main()
