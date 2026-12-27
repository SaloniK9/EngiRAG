"""Full-scale, reproducible EngiRAG retrieval benchmark across all 10 PDFs & 50 frozen questions.

Reuses existing EngiRAG ingestion caches, chunkers, PipelineSearch/study_indexes,
LexicalReranker, GraphRetriever, page_scores, and metrics.metric_summary (95% bootstrap CIs).
Never modifies the frozen dataset, live SQLite database, or previous pilot outputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.chunking import get_chunker
from app.config import GENERATION_MODEL, OLLAMA_BASE_URL
from app.domain import Chunk, DocumentSegment, SearchResult
from app.embeddings.ollama import OllamaClient
from app.retrieval.graph import GraphRetriever
from app.retrieval.post_retrieval import LexicalReranker
from app.study_engine import page_scores
from app.study_indexes import build_index, terms, unit_vectors
from app.study_pipelines import PipelineSearch, fuse, ranked
from benchmarks.dataset import load_dataset
from benchmarks.metrics import metric_summary

DATA_DIR = PROJECT_ROOT / "evaluation_dataset"
SOURCE_DIR = PROJECT_ROOT / "Engineering-RAG-Documents"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
CACHE_DIR = EXPERIMENTS_DIR / "cache"

CATEGORIES = [
    "basic_factual",
    "numerical_unit",
    "table_based",
    "multi_section",
    "comparison",
    "unanswerable",
]


def load_full_corpus(manifest: dict[str, Any]) -> tuple[list[DocumentSegment], list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    segments: list[DocumentSegment] = []
    for src in manifest["source_documents"]:
        name = src["name"]
        digest = src["sha256"]
        cache_path = DATA_DIR / f"{digest}.json"
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Missing parsed PDF cache for {name}: {cache_path}. Run cache_pdfs.py first."
            )
        records = json.loads(cache_path.read_text(encoding="utf8"))
        if not records:
            raise ValueError(f"Empty cache for {name}")
        if any(r["document_id"] != digest or r["document_name"] != name for r in records):
            raise ValueError(f"Corrupt cache metadata for {name}")
        segments.extend(DocumentSegment(**r) for r in records)

    available = {(s.document_name, s.page_number) for s in segments}
    questions = manifest["questions"]
    missing_pages = []
    for q in questions:
        for p in q["source_pages"]:
            if (q["source_document"], p) not in available:
                missing_pages.append((q["id"], q["source_document"], p))
    if missing_pages:
        raise ValueError(f"Reference pages missing from parsed corpus: {missing_pages}")
    return segments, questions, round((time.perf_counter() - t0) * 1000, 3)


def chunk_corpus(
    strategy: str,
    segments: list[DocumentSegment],
    size: int = 1000,
    overlap: int = 150,
    unit: str = "chars",
    window: int = 2,
    parent_size: int | None = None,
) -> tuple[list[Chunk], float]:
    t0 = time.perf_counter()
    by_doc: dict[str, list[DocumentSegment]] = defaultdict(list)
    for s in segments:
        by_doc[s.document_id].append(s)
    splitter = get_chunker(strategy)
    chunks: list[Chunk] = []
    for group in by_doc.values():
        chunks.extend(
            splitter.chunk(
                group,
                size,
                overlap,
                window_size=window,
                preserve_tables=True,
                parent_chunk_size=parent_size,
                chunk_unit=unit,
            )
        )
    split_ms = round((time.perf_counter() - t0) * 1000, 3)
    return chunks, split_ms


def summarize_rows(
    rows: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    seed: int = 20261105,
    bootstrap_samples: int = 2000,
) -> dict[str, Any]:
    recall_vals = [r["metrics"]["recall"] if r["metrics"] else None for r in rows]
    mrr_vals = [r["metrics"]["mrr"] if r["metrics"] else None for r in rows]
    ndcg_vals = [r["metrics"]["ndcg"] if r["metrics"] else None for r in rows]
    overall = {
        "recall_at_5": metric_summary(recall_vals, seed, bootstrap_samples),
        "mrr": metric_summary(mrr_vals, seed, bootstrap_samples),
        "ndcg_at_5": metric_summary(ndcg_vals, seed, bootstrap_samples),
        "mean_query_ms": round(mean(r["ms"] for r in rows), 3) if rows else None,
        "median_query_ms": round(float(np.median([r["ms"] for r in rows])), 3) if rows else None,
        "p95_query_ms": round(float(np.percentile([r["ms"] for r in rows], 95)), 3) if rows else None,
        "mean_context_chars": round(mean(r["context_chars"] for r in rows), 1) if rows else None,
        "total_questions": len(rows),
        "scored_questions": sum(1 for r in rows if r["metrics"] is not None),
        "unanswerable_questions": sum(1 for q in questions if q["answerability"] == "unanswerable"),
        "error_count": sum(1 for r in rows if r.get("error")),
    }
    by_category: dict[str, Any] = {}
    for cat in CATEGORIES:
        idxs = [i for i, q in enumerate(questions) if q["category"] == cat]
        by_category[cat] = {
            "total": len(idxs),
            "recall_at_5": metric_summary([recall_vals[i] for i in idxs], seed, bootstrap_samples),
            "mrr": metric_summary([mrr_vals[i] for i in idxs], seed, bootstrap_samples),
            "ndcg_at_5": metric_summary([ndcg_vals[i] for i in idxs], seed, bootstrap_samples),
        }
    by_document: dict[str, Any] = {}
    docs = sorted({q["source_document"] for q in questions})
    for doc in docs:
        idxs = [i for i, q in enumerate(questions) if q["source_document"] == doc]
        by_document[doc] = {
            "total": len(idxs),
            "recall_at_5": metric_summary([recall_vals[i] for i in idxs], seed, bootstrap_samples),
            "mrr": metric_summary([mrr_vals[i] for i in idxs], seed, bootstrap_samples),
            "ndcg_at_5": metric_summary([ndcg_vals[i] for i in idxs], seed, bootstrap_samples),
        }
    return {"overall": overall, "by_category": by_category, "by_document": by_document}


def normalize_scores(pairs: list[tuple[int, float]]) -> dict[int, float]:
    if not pairs:
        return {}
    vals = [s for _, s in pairs]
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-12:
        return {i: 1.0 if s > 0 else 0.0 for i, s in pairs}
    return {i: (s - lo) / (hi - lo) for i, s in pairs}


def mmr_dense(
    scores: np.ndarray,
    matrix: np.ndarray,
    k: int,
    fetch_k: int = 20,
    lambda_mult: float = 0.5,
) -> list[tuple[int, float]]:
    order = np.argsort(-scores)[:fetch_k].tolist()
    selected: list[tuple[int, float]] = []
    remaining = list(order)
    while remaining and len(selected) < k:
        best_i = remaining[0]
        best_val = -1e18
        for idx in remaining:
            rel = float(scores[idx])
            if not selected:
                val = rel
            else:
                redundancy = max(float(matrix[idx] @ matrix[s_i]) for s_i, _ in selected)
                val = lambda_mult * rel - (1.0 - lambda_mult) * redundancy
            if val > best_val:
                best_val = val
                best_i = idx
        selected.append((best_i, float(scores[best_i])))
        remaining.remove(best_i)
    return selected


def lexical_rerank_hits(
    query: str,
    hits: list[tuple[int, float]],
    chunks: list[Chunk],
    k: int,
) -> list[tuple[int, float]]:
    reranker = LexicalReranker()
    candidates = [SearchResult(chunks[i], float(s), r) for r, (i, s) in enumerate(hits, 1)]
    id_to_idx = {chunks[i].id: i for i, _ in hits}
    ordered = reranker.rerank(query, candidates, k)
    return [(id_to_idx[r.chunk.id], float(r.score)) for r in ordered]


def make_hits_row(
    q: dict[str, Any],
    selected: list[tuple[int, float]],
    chunks: list[Chunk],
    k: int,
    ms: float,
    error: str | None = None,
) -> dict[str, Any]:
    hits = [{"i": i, "score": round(float(s), 6)} for i, s in selected[:k]]
    metrics = page_scores(q, hits, chunks, k) if not error else None
    ctx_chars = sum(len(chunks[h["i"]].content) for h in hits)
    row: dict[str, Any] = {
        "id": q["id"],
        "category": q["category"],
        "source_document": q["source_document"],
        "answerability": q["answerability"],
        "hits": [
            {
                "doc": chunks[h["i"]].document_name,
                "page": chunks[h["i"]].page_number,
                "score": h["score"],
            }
            for h in hits
        ],
        "metrics": metrics,
        "context_chars": ctx_chars,
        "ms": round(ms, 3),
    }
    if error:
        row["error"] = error
    elif q["answerability"] != "answerable":
        row["unscored_reason"] = "unanswerable_no_gold_pages"
    return row


def run_model_free(
    segments: list[DocumentSegment],
    questions: list[dict[str, Any]],
    k: int = 5,
) -> list[dict[str, Any]]:
    chunker_specs = [
        {"strategy": "fixed", "size": 1000, "overlap": 150, "unit": "chars", "label": "fixed(1000/150)"},
        {"strategy": "recursive", "size": 1000, "overlap": 150, "unit": "chars", "label": "recursive(1000/150)"},
        {"strategy": "structure_aware", "size": 1000, "overlap": 150, "unit": "chars", "label": "structure_aware(1000/150)"},
        {"strategy": "sentence", "size": 1000, "overlap": 150, "unit": "chars", "label": "sentence(1000/150)"},
        {"strategy": "sliding_window", "size": 1000, "overlap": 400, "unit": "chars", "label": "sliding_window(1000/400)"},
        {"strategy": "parent_child", "size": 1000, "overlap": 150, "unit": "chars", "parent_size": 3000, "label": "parent_child(1000/150,p=3000)"},
        {"strategy": "sentence_window", "size": 1000, "overlap": 150, "unit": "chars", "window": 2, "label": "sentence_window(w=2)"},
    ]
    core_methods = ["BM25", "TF-IDF", "Lexical fusion", "Page-first", "Corrective retrieval"]
    extra_methods = ["MMR", "Two-stage rerank", "Feedback", "Decomposition", "Graph walk", "Adaptive routing"]
    pilot_chunkers = {"fixed", "recursive", "structure_aware"}

    results: list[dict[str, Any]] = []
    for cspec in chunker_specs:
        chunks, split_ms = chunk_corpus(
            cspec["strategy"],
            segments,
            size=cspec["size"],
            overlap=cspec["overlap"],
            unit=cspec["unit"],
            window=cspec.get("window", 2),
            parent_size=cspec.get("parent_size"),
        )
        print(f"\n[Chunker] {cspec['label']}: {len(chunks)} chunks in {split_ms:.1f} ms", flush=True)

        # Run standard PipelineSearch methods
        methods = list(core_methods) + (extra_methods if cspec["strategy"] in pilot_chunkers else [])
        bm25_fn = None
        bm25_build_ms = 0.0
        for method in methods:
            t_b = time.perf_counter()
            search = PipelineSearch(method, chunks, None, lambda *a: None)
            build_ms = round((time.perf_counter() - t_b) * 1000, 3)
            if method == "BM25":
                bm25_fn = search.bm
                bm25_build_ms = build_ms
            rows = []
            for q in questions:
                t_q = time.perf_counter()
                try:
                    raw_hits, _ = search.retrieve(q["question"], k)
                    sel = [(h["i"], h["score"]) for h in raw_hits]
                    rows.append(make_hits_row(q, sel, chunks, k, (time.perf_counter() - t_q) * 1000))
                except Exception as exc:
                    rows.append(make_hits_row(q, [], chunks, k, (time.perf_counter() - t_q) * 1000, str(exc)))
            summary = summarize_rows(rows, questions)
            r5 = summary["overall"]["recall_at_5"]["mean"]
            mrr = summary["overall"]["mrr"]["mean"]
            ndcg = summary["overall"]["ndcg_at_5"]["mean"]
            print(f"  {method:24s} | R@5={r5:.4f} MRR={mrr:.4f} NDCG={ndcg:.4f} | build={build_ms:7.1f}ms q={summary['overall']['mean_query_ms']:6.2f}ms", flush=True)
            results.append({
                "config_id": f"{cspec['strategy']}__{method.lower().replace(' ', '_').replace('-', '_')}",
                "family": "model_free",
                "chunking": cspec["strategy"],
                "chunk_label": cspec["label"],
                "chunk_params": {k2: v2 for k2, v2 in cspec.items() if k2 != "label"},
                "retrieval": method,
                "embedding": None,
                "dimensions": None,
                "num_chunks": len(chunks),
                "split_ms": split_ms,
                "embed_ms": 0.0,
                "build_ms": build_ms,
                "summary": summary,
                "rows": rows,
            })

        # BM25 + LexicalReranker (pilot chunkers)
        if cspec["strategy"] in pilot_chunkers and bm25_fn is not None:
            rows = []
            for q in questions:
                t_q = time.perf_counter()
                try:
                    cands = ranked(bm25_fn(q["question"]), max(15, 3 * k))
                    sel = lexical_rerank_hits(q["question"], cands, chunks, k)
                    rows.append(make_hits_row(q, sel, chunks, k, (time.perf_counter() - t_q) * 1000))
                except Exception as exc:
                    rows.append(make_hits_row(q, [], chunks, k, (time.perf_counter() - t_q) * 1000, str(exc)))
            summary = summarize_rows(rows, questions)
            print(
                f"  {'BM25 + Lexical rerank':24s} | R@5={summary['overall']['recall_at_5']['mean']:.4f} "
                f"MRR={summary['overall']['mrr']['mean']:.4f} NDCG={summary['overall']['ndcg_at_5']['mean']:.4f} "
                f"| build={bm25_build_ms:7.1f}ms q={summary['overall']['mean_query_ms']:6.2f}ms",
                flush=True,
            )
            results.append({
                "config_id": f"{cspec['strategy']}__bm25_lexical_rerank",
                "family": "model_free_rerank",
                "chunking": cspec["strategy"],
                "chunk_label": cspec["label"],
                "chunk_params": {k2: v2 for k2, v2 in cspec.items() if k2 != "label"},
                "retrieval": "BM25 + Lexical rerank",
                "embedding": None,
                "dimensions": None,
                "num_chunks": len(chunks),
                "split_ms": split_ms,
                "embed_ms": 0.0,
                "build_ms": bm25_build_ms,
                "summary": summary,
                "rows": rows,
            })

            # Library · Graph Entities (with BM25 fallback)
            graph_ret = GraphRetriever()
            id_to_idx = {c.id: idx for idx, c in enumerate(chunks)}
            rows = []
            for q in questions:
                t_q = time.perf_counter()
                try:
                    g_hits = graph_ret.retrieve(q["question"], chunks, k)
                    sel = [(id_to_idx[h.chunk.id], float(h.score)) for h in g_hits]
                    if len(sel) < k:
                        seen = {i for i, _ in sel}
                        for i, s in ranked(bm25_fn(q["question"]), max(20, 4 * k)):
                            if i not in seen:
                                sel.append((i, float(s)))
                                seen.add(i)
                            if len(sel) >= k:
                                break
                    rows.append(make_hits_row(q, sel, chunks, k, (time.perf_counter() - t_q) * 1000))
                except Exception as exc:
                    rows.append(make_hits_row(q, [], chunks, k, (time.perf_counter() - t_q) * 1000, str(exc)))
            summary = summarize_rows(rows, questions)
            print(
                f"  {'Library Graph Entities':24s} | R@5={summary['overall']['recall_at_5']['mean']:.4f} "
                f"MRR={summary['overall']['mrr']['mean']:.4f} NDCG={summary['overall']['ndcg_at_5']['mean']:.4f} "
                f"| build={bm25_build_ms:7.1f}ms q={summary['overall']['mean_query_ms']:6.2f}ms",
                flush=True,
            )
            results.append({
                "config_id": f"{cspec['strategy']}__library_graph_entities",
                "family": "model_free_library",
                "chunking": cspec["strategy"],
                "chunk_label": cspec["label"],
                "chunk_params": {k2: v2 for k2, v2 in cspec.items() if k2 != "label"},
                "retrieval": "Library · Graph Entities",
                "embedding": None,
                "dimensions": None,
                "num_chunks": len(chunks),
                "split_ms": split_ms,
                "embed_ms": 0.0,
                "build_ms": bm25_build_ms,
                "summary": summary,
                "rows": rows,
            })

    return results


def embed_with_cache(
    cache_key: str,
    texts: list[str],
    client: OllamaClient,
    batch_size: int = 32,
) -> tuple[np.ndarray, float, bool]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256("\n\x00".join(texts).encode("utf8")).hexdigest()[:16]
    cache_path = CACHE_DIR / f"{cache_key}_{digest}.npz"
    if cache_path.exists():
        data = np.load(cache_path)
        matrix = data["matrix"].astype(np.float32)
        embed_ms = float(data["embed_ms"])
        if matrix.shape[0] == len(texts):
            print(f"  [CACHE HIT] {cache_path.name} shape={matrix.shape} (orig embed_ms={embed_ms:.0f})", flush=True)
            return matrix, embed_ms, True

    print(f"  [EMBEDDING] {cache_key}: {len(texts)} items (batch={batch_size})...", flush=True)
    t0 = time.perf_counter()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        vectors.extend(client.embed(batch))
        done = min(start + batch_size, len(texts))
        if done % 640 == 0 or done == len(texts):
            elapsed_s = time.perf_counter() - t0
            rate = done / max(elapsed_s, 1e-6)
            eta = (len(texts) - done) / max(rate, 1e-6)
            print(f"    {done}/{len(texts)} ({elapsed_s:.1f}s elapsed, {rate:.1f}/s, ETA {eta:.0f}s)", flush=True)
    matrix = unit_vectors(vectors)
    embed_ms = round((time.perf_counter() - t0) * 1000, 3)
    np.savez_compressed(cache_path, matrix=matrix, embed_ms=np.array(embed_ms, dtype=np.float64))
    print(f"  [SAVED] {cache_path.name} shape={matrix.shape} in {embed_ms/1000:.1f}s", flush=True)
    return matrix, embed_ms, False


def truncate_norm(matrix: np.ndarray, dim: int) -> np.ndarray:
    sub = matrix[:, :dim]
    return sub / np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-12)


def run_neural_suite(
    segments: list[DocumentSegment],
    questions: list[dict[str, Any]],
    chunkers: list[str],
    model: str = "nomic-embed-text",
    k: int = 5,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    client = OllamaClient(base_url=OLLAMA_BASE_URL, embedding_model=model, generation_model=GENERATION_MODEL)
    q_texts = [q["question"] for q in questions]
    q_mat_full, q_embed_ms, _ = embed_with_cache(f"queries_50_{model}", q_texts, client, batch_size=25)
    per_q_embed_ms = q_embed_ms / max(len(questions), 1)

    results: list[dict[str, Any]] = []
    for strategy in chunkers:
        chunks, split_ms = chunk_corpus(strategy, segments, size=1000, overlap=150, unit="chars")
        label = f"{strategy}(1000/150)"
        print(f"\n[Neural Chunker] {label}: {len(chunks)} chunks", flush=True)

        # Build BM25 once for this chunker
        t_b = time.perf_counter()
        bm_search = PipelineSearch("BM25", chunks, None, lambda *a: None)
        bm_build_ms = round((time.perf_counter() - t_b) * 1000, 3)

        # Embed chunks (cached!)
        doc_mat_full, doc_embed_ms, from_cache = embed_with_cache(
            f"chunks_{strategy}_1000_150_{model}",
            [c.content for c in chunks],
            client,
            batch_size=batch_size,
        )

        # Dimensions to test: full Matryoshka sweep on 'fixed', 768 on others
        dims = [768, 512, 256, 128] if strategy == "fixed" else [768]
        limit = max(30, 4 * k)

        for dim in dims:
            d_mat = truncate_norm(doc_mat_full, dim) if dim < doc_mat_full.shape[1] else doc_mat_full
            q_mat = truncate_norm(q_mat_full, dim) if dim < q_mat_full.shape[1] else q_mat_full

            # 1) Dense
            rows_dense = []
            for qi, q in enumerate(questions):
                t_q = time.perf_counter()
                scores = d_mat @ q_mat[qi]
                order = np.argsort(-scores)[:k].tolist()
                sel = [(i, float(scores[i])) for i in order]
                ms = (time.perf_counter() - t_q) * 1000 + per_q_embed_ms
                rows_dense.append(make_hits_row(q, sel, chunks, k, ms))
            s_dense = summarize_rows(rows_dense, questions)
            print(f"  Dense ({dim}d)              | R@5={s_dense['overall']['recall_at_5']['mean']:.4f} MRR={s_dense['overall']['mrr']['mean']:.4f} NDCG={s_dense['overall']['ndcg_at_5']['mean']:.4f}", flush=True)
            results.append({
                "config_id": f"{strategy}__dense_{model}_{dim}d",
                "family": "dense",
                "chunking": strategy,
                "chunk_label": label,
                "chunk_params": {"strategy": strategy, "size": 1000, "overlap": 150, "unit": "chars"},
                "retrieval": f"Dense ({dim}d)",
                "embedding": f"ollama:{model}",
                "dimensions": dim,
                "embedding_from_cache": from_cache,
                "num_chunks": len(chunks),
                "split_ms": split_ms,
                "embed_ms": doc_embed_ms,
                "build_ms": 0.0,
                "summary": s_dense,
                "rows": rows_dense,
            })

            # 2) Hybrid fusion (BM25 + Dense RRF)
            rows_hyb = []
            for qi, q in enumerate(questions):
                t_q = time.perf_counter()
                bm_hits = ranked(bm_search.bm(q["question"]), limit, False)
                scores = d_mat @ q_mat[qi]
                d_hits = [(int(i), float(scores[i])) for i in np.argsort(-scores)[:limit]]
                sel = fuse(bm_hits, d_hits)[:k]
                ms = (time.perf_counter() - t_q) * 1000 + per_q_embed_ms
                rows_hyb.append(make_hits_row(q, sel, chunks, k, ms))
            s_hyb = summarize_rows(rows_hyb, questions)
            print(f"  Hybrid RRF ({dim}d)         | R@5={s_hyb['overall']['recall_at_5']['mean']:.4f} MRR={s_hyb['overall']['mrr']['mean']:.4f} NDCG={s_hyb['overall']['ndcg_at_5']['mean']:.4f}", flush=True)
            results.append({
                "config_id": f"{strategy}__hybrid_rrf_{model}_{dim}d",
                "family": "hybrid",
                "chunking": strategy,
                "chunk_label": label,
                "chunk_params": {"strategy": strategy, "size": 1000, "overlap": 150, "unit": "chars"},
                "retrieval": f"Hybrid fusion RRF ({dim}d)",
                "embedding": f"ollama:{model}",
                "dimensions": dim,
                "embedding_from_cache": from_cache,
                "num_chunks": len(chunks),
                "split_ms": split_ms,
                "embed_ms": doc_embed_ms,
                "build_ms": bm_build_ms,
                "summary": s_hyb,
                "rows": rows_hyb,
            })

            if dim != 768:
                continue

            # 3) Dense + Lexical Rerank (top-15 -> top-5)
            rows_dr = []
            for qi, q in enumerate(questions):
                t_q = time.perf_counter()
                scores = d_mat @ q_mat[qi]
                cands = [(int(i), float(scores[i])) for i in np.argsort(-scores)[:15]]
                sel = lexical_rerank_hits(q["question"], cands, chunks, k)
                ms = (time.perf_counter() - t_q) * 1000 + per_q_embed_ms
                rows_dr.append(make_hits_row(q, sel, chunks, k, ms))
            s_dr = summarize_rows(rows_dr, questions)
            print(f"  Dense + Lexical rerank    | R@5={s_dr['overall']['recall_at_5']['mean']:.4f} MRR={s_dr['overall']['mrr']['mean']:.4f} NDCG={s_dr['overall']['ndcg_at_5']['mean']:.4f}", flush=True)
            results.append({
                "config_id": f"{strategy}__dense_lexical_rerank_{model}_768d",
                "family": "dense_rerank",
                "chunking": strategy,
                "chunk_label": label,
                "chunk_params": {"strategy": strategy, "size": 1000, "overlap": 150, "unit": "chars"},
                "retrieval": "Dense + Lexical rerank",
                "embedding": f"ollama:{model}",
                "dimensions": 768,
                "embedding_from_cache": from_cache,
                "num_chunks": len(chunks),
                "split_ms": split_ms,
                "embed_ms": doc_embed_ms,
                "build_ms": 0.0,
                "summary": s_dr,
                "rows": rows_dr,
            })

            # 4) Hybrid RRF + Lexical Rerank (top-15 -> top-5)
            rows_hr = []
            for qi, q in enumerate(questions):
                t_q = time.perf_counter()
                bm_hits = ranked(bm_search.bm(q["question"]), limit, False)
                scores = d_mat @ q_mat[qi]
                d_hits = [(int(i), float(scores[i])) for i in np.argsort(-scores)[:limit]]
                cands = fuse(bm_hits, d_hits)[:15]
                sel = lexical_rerank_hits(q["question"], cands, chunks, k)
                ms = (time.perf_counter() - t_q) * 1000 + per_q_embed_ms
                rows_hr.append(make_hits_row(q, sel, chunks, k, ms))
            s_hr = summarize_rows(rows_hr, questions)
            print(f"  Hybrid + Lexical rerank   | R@5={s_hr['overall']['recall_at_5']['mean']:.4f} MRR={s_hr['overall']['mrr']['mean']:.4f} NDCG={s_hr['overall']['ndcg_at_5']['mean']:.4f}", flush=True)
            results.append({
                "config_id": f"{strategy}__hybrid_lexical_rerank_{model}_768d",
                "family": "hybrid_rerank",
                "chunking": strategy,
                "chunk_label": label,
                "chunk_params": {"strategy": strategy, "size": 1000, "overlap": 150, "unit": "chars"},
                "retrieval": "Hybrid + Lexical rerank",
                "embedding": f"ollama:{model}",
                "dimensions": 768,
                "embedding_from_cache": from_cache,
                "num_chunks": len(chunks),
                "split_ms": split_ms,
                "embed_ms": doc_embed_ms,
                "build_ms": bm_build_ms,
                "summary": s_hr,
                "rows": rows_hr,
            })

            # 5) Dense MMR (lambda=0.5, fetch_k=20)
            rows_mmr = []
            for qi, q in enumerate(questions):
                t_q = time.perf_counter()
                scores = d_mat @ q_mat[qi]
                sel = mmr_dense(scores, d_mat, k, fetch_k=20, lambda_mult=0.5)
                ms = (time.perf_counter() - t_q) * 1000 + per_q_embed_ms
                rows_mmr.append(make_hits_row(q, sel, chunks, k, ms))
            s_mmr = summarize_rows(rows_mmr, questions)
            print(f"  Dense MMR (lam=0.5)       | R@5={s_mmr['overall']['recall_at_5']['mean']:.4f} MRR={s_mmr['overall']['mrr']['mean']:.4f} NDCG={s_mmr['overall']['ndcg_at_5']['mean']:.4f}", flush=True)
            results.append({
                "config_id": f"{strategy}__dense_mmr_{model}_768d",
                "family": "dense_mmr",
                "chunking": strategy,
                "chunk_label": label,
                "chunk_params": {"strategy": strategy, "size": 1000, "overlap": 150, "unit": "chars"},
                "retrieval": "Library · MMR (Diverse Dense)",
                "embedding": f"ollama:{model}",
                "dimensions": 768,
                "embedding_from_cache": from_cache,
                "num_chunks": len(chunks),
                "split_ms": split_ms,
                "embed_ms": doc_embed_ms,
                "build_ms": 0.0,
                "summary": s_mmr,
                "rows": rows_mmr,
            })

            # 6) Ensemble Weighted (BM25 + Dense, min-max normalized)
            for dense_w in (0.7, 0.5):
                bm_w = round(1.0 - dense_w, 2)
                rows_ens = []
                for qi, q in enumerate(questions):
                    t_q = time.perf_counter()
                    bm_hits = ranked(bm_search.bm(q["question"]), limit, False)
                    scores = d_mat @ q_mat[qi]
                    d_hits = [(int(i), float(scores[i])) for i in np.argsort(-scores)[:limit]]
                    bn = normalize_scores(bm_hits)
                    dn = normalize_scores(d_hits)
                    fused: Counter[int] = Counter()
                    for idx, val in bn.items():
                        fused[idx] += bm_w * val
                    for idx, val in dn.items():
                        fused[idx] += dense_w * val
                    sel = fused.most_common(k)
                    ms = (time.perf_counter() - t_q) * 1000 + per_q_embed_ms
                    rows_ens.append(make_hits_row(q, sel, chunks, k, ms))
                s_ens = summarize_rows(rows_ens, questions)
                rname = f"Ensemble ({bm_w:.1f} BM25 / {dense_w:.1f} Dense)"
                print(f"  {rname:25s} | R@5={s_ens['overall']['recall_at_5']['mean']:.4f} MRR={s_ens['overall']['mrr']['mean']:.4f} NDCG={s_ens['overall']['ndcg_at_5']['mean']:.4f}", flush=True)
                results.append({
                    "config_id": f"{strategy}__ensemble_{int(bm_w*10)}_{int(dense_w*10)}_{model}_768d",
                    "family": "ensemble",
                    "chunking": strategy,
                    "chunk_label": label,
                    "chunk_params": {"strategy": strategy, "size": 1000, "overlap": 150, "unit": "chars"},
                    "retrieval": rname,
                    "embedding": f"ollama:{model}",
                    "dimensions": 768,
                    "embedding_from_cache": from_cache,
                    "num_chunks": len(chunks),
                    "split_ms": split_ms,
                    "embed_ms": doc_embed_ms,
                    "build_ms": bm_build_ms,
                    "summary": s_ens,
                    "rows": rows_ens,
                })

            # 7) Library · Agentic Router (deterministic routing across graph/hybrid/dense/bm25)
            graph_ret = GraphRetriever()
            id_to_idx = {c.id: idx for idx, c in enumerate(chunks)}
            rows_ag = []
            for qi, q in enumerate(questions):
                t_q = time.perf_counter()
                text_l = q["question"].casefold()
                if any(w in text_l for w in ("compare", "difference", "versus", "vs", "table")):
                    bm_hits = ranked(bm_search.bm(q["question"]), limit, False)
                    scores = d_mat @ q_mat[qi]
                    d_hits = [(int(i), float(scores[i])) for i in np.argsort(-scores)[:limit]]
                    sel = fuse(bm_hits, d_hits)[:k]
                elif any(c.isdigit() for c in text_l) and any(u in text_l for u in ("v", "ma", "ua", "mhz", "khz", "hpa", "pa", "c", "g", "kb", "mb", "bit")):
                    g_hits = graph_ret.retrieve(q["question"], chunks, k)
                    sel = [(id_to_idx[h.chunk.id], float(h.score)) for h in g_hits]
                    if len(sel) < k:
                        bm_hits = ranked(bm_search.bm(q["question"]), limit, False)
                        scores = d_mat @ q_mat[qi]
                        d_hits = [(int(i), float(scores[i])) for i in np.argsort(-scores)[:limit]]
                        seen = {i for i, _ in sel}
                        for i, s in fuse(bm_hits, d_hits):
                            if i not in seen:
                                sel.append((i, float(s)))
                                seen.add(i)
                            if len(sel) >= k:
                                break
                else:
                    bm_hits = ranked(bm_search.bm(q["question"]), limit, False)
                    scores = d_mat @ q_mat[qi]
                    d_hits = [(int(i), float(scores[i])) for i in np.argsort(-scores)[:limit]]
                    sel = fuse(bm_hits, d_hits)[:k]
                ms = (time.perf_counter() - t_q) * 1000 + per_q_embed_ms
                rows_ag.append(make_hits_row(q, sel, chunks, k, ms))
            s_ag = summarize_rows(rows_ag, questions)
            print(f"  Agentic Router            | R@5={s_ag['overall']['recall_at_5']['mean']:.4f} MRR={s_ag['overall']['mrr']['mean']:.4f} NDCG={s_ag['overall']['ndcg_at_5']['mean']:.4f}", flush=True)
            results.append({
                "config_id": f"{strategy}__agentic_router_{model}_768d",
                "family": "agentic",
                "chunking": strategy,
                "chunk_label": label,
                "chunk_params": {"strategy": strategy, "size": 1000, "overlap": 150, "unit": "chars"},
                "retrieval": "Library · Agentic Router",
                "embedding": f"ollama:{model}",
                "dimensions": 768,
                "embedding_from_cache": from_cache,
                "num_chunks": len(chunks),
                "split_ms": split_ms,
                "embed_ms": doc_embed_ms,
                "build_ms": bm_build_ms,
                "summary": s_ag,
                "rows": rows_ag,
            })

    return results


def write_outputs(all_results: list[dict[str, Any]], meta: dict[str, Any], prefix: str) -> None:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = EXPERIMENTS_DIR / f"{prefix}_results.json"
    json_path.write_text(
        json.dumps({"metadata": meta, "configurations": all_results}, indent=2),
        encoding="utf8",
    )

    sum_path = EXPERIMENTS_DIR / f"{prefix}_summary.csv"
    with sum_path.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "config_id", "family", "chunking", "chunk_label", "retrieval", "embedding", "dimensions",
            "num_chunks", "scored", "unanswerable", "errors",
            "recall_at_5", "recall_ci_low", "recall_ci_high",
            "mrr", "mrr_ci_low", "mrr_ci_high",
            "ndcg_at_5", "ndcg_ci_low", "ndcg_ci_high",
            "split_ms", "embed_ms", "build_ms", "mean_query_ms", "p95_query_ms", "mean_context_chars",
        ])
        for r in all_results:
            ov = r["summary"]["overall"]
            rec, mrr, nd = ov["recall_at_5"], ov["mrr"], ov["ndcg_at_5"]
            w.writerow([
                r["config_id"], r["family"], r["chunking"], r["chunk_label"], r["retrieval"],
                r["embedding"] or "none", r["dimensions"] or "",
                r["num_chunks"], ov["scored_questions"], ov["unanswerable_questions"], ov["error_count"],
                round(rec["mean"], 5) if rec["mean"] is not None else "",
                round(rec["ci95"][0], 5) if rec["ci95"] else "",
                round(rec["ci95"][1], 5) if rec["ci95"] else "",
                round(mrr["mean"], 5) if mrr["mean"] is not None else "",
                round(mrr["ci95"][0], 5) if mrr["ci95"] else "",
                round(mrr["ci95"][1], 5) if mrr["ci95"] else "",
                round(nd["mean"], 5) if nd["mean"] is not None else "",
                round(nd["ci95"][0], 5) if nd["ci95"] else "",
                round(nd["ci95"][1], 5) if nd["ci95"] else "",
                r["split_ms"], r["embed_ms"], r["build_ms"], ov["mean_query_ms"], ov["p95_query_ms"], ov["mean_context_chars"],
            ])

    cat_path = EXPERIMENTS_DIR / f"{prefix}_category.csv"
    with cat_path.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config_id", "chunk_label", "retrieval", "embedding", "category", "n_scored", "recall_at_5", "mrr", "ndcg_at_5"])
        for r in all_results:
            for cat, stats in r["summary"]["by_category"].items():
                w.writerow([
                    r["config_id"], r["chunk_label"], r["retrieval"], r["embedding"] or "none", cat,
                    stats["recall_at_5"]["n"],
                    round(stats["recall_at_5"]["mean"], 5) if stats["recall_at_5"]["mean"] is not None else "",
                    round(stats["mrr"]["mean"], 5) if stats["mrr"]["mean"] is not None else "",
                    round(stats["ndcg_at_5"]["mean"], 5) if stats["ndcg_at_5"]["mean"] is not None else "",
                ])

    doc_path = EXPERIMENTS_DIR / f"{prefix}_document.csv"
    with doc_path.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config_id", "chunk_label", "retrieval", "embedding", "document", "n_scored", "recall_at_5", "mrr", "ndcg_at_5"])
        for r in all_results:
            for doc, stats in r["summary"]["by_document"].items():
                w.writerow([
                    r["config_id"], r["chunk_label"], r["retrieval"], r["embedding"] or "none", doc,
                    stats["recall_at_5"]["n"],
                    round(stats["recall_at_5"]["mean"], 5) if stats["recall_at_5"]["mean"] is not None else "",
                    round(stats["mrr"]["mean"], 5) if stats["mrr"]["mean"] is not None else "",
                    round(stats["ndcg_at_5"]["mean"], 5) if stats["ndcg_at_5"]["mean"] is not None else "",
                ])
    print(f"\n[SAVED] {json_path}\n[SAVED] {sum_path}\n[SAVED] {cat_path}\n[SAVED] {doc_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["model-free", "neural", "both"], default="model-free")
    parser.add_argument("--neural-chunkers", nargs="+", default=["fixed"])
    parser.add_argument("--model", default="nomic-embed-text")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--prefix", default="full_benchmark")
    args = parser.parse_args()

    manifest = load_dataset(DATA_DIR / "questions_v0.1.json", SOURCE_DIR)
    segments, questions, read_ms = load_full_corpus(manifest)
    print(f"Loaded 10 PDFs ({len(segments)} segments, {read_ms:.1f} ms) and {len(questions)} questions.", flush=True)

    meta = {
        "dataset_id": manifest["dataset_id"],
        "dataset_version": manifest["version"],
        "dataset_sha256": hashlib.sha256((DATA_DIR / "questions_v0.1.json").read_bytes()).hexdigest(),
        "document_count": len(manifest["source_documents"]),
        "total_pages": manifest["scope"]["page_count"],
        "question_count": len(questions),
        "k": 5,
        "chunk_size": 1000,
        "overlap": 150,
        "generate": False,
        "bootstrap_seed": 20261105,
        "bootstrap_samples": 2000,
        "read_ms": read_ms,
        "mode": args.mode,
    }

    results: list[dict[str, Any]] = []
    if args.mode in {"model-free", "both"}:
        results.extend(run_model_free(segments, questions, k=5))
    if args.mode in {"neural", "both"}:
        results.extend(
            run_neural_suite(
                segments,
                questions,
                chunkers=args.neural_chunkers,
                model=args.model,
                k=5,
                batch_size=args.batch_size,
            )
        )
    write_outputs(results, meta, args.prefix)


if __name__ == "__main__":
    main()
