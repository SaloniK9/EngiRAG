"""Adapters between the document retrievers and the reproducible study runner."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from app.storage.repository import SQLiteRepository
from app.vector_stores import reset_chroma_client_cache
from app.domain import SearchResult
from app.generation import get_generator, get_faithfulness_verifier
from app.generation.generator import (
    build_prompt_for_template,
    format_evidence_blocks,
    _token_len,
)
from app.retrieval.post_retrieval import apply_post_retrieval_pipeline

LIBRARY = json.loads(Path(__file__).with_name("library_methods.json").read_text())


class DocumentSearch:
    """Give the existing retrieval service its own corpus, cache and index namespace."""

    def __init__(self, settings, chunks, run_library):
        self.temporary = TemporaryDirectory(prefix="engirag-")
        self.path = Path(self.temporary.name)
        self.repo = SQLiteRepository(self.path / "study.sqlite3", self.path / "inputs")
        self.run_library = run_library
        self.positions = {c.id: i for i, c in enumerate(chunks)}
        self.chunks = chunks
        self.dimension = 0
        self.indexes = {}
        for doc_id in dict.fromkeys(c.document_id for c in chunks):
            selected = [c for c in chunks if c.document_id == doc_id]
            self.repo.add_document(
                doc_id,
                selected[0].document_name,
                self.path / doc_id,
                {},
                [],
                selected,
                settings.strategy,
                settings.size,
                settings.overlap,
                settings.unit,
                {"window_size": settings.window},
            )

    def close(self):
        reset_chroma_client_cache(self.path / "vector_db")
        self.temporary.cleanup()

    def retrieve(self, settings, query, k, row):
        strategy = LIBRARY[settings.index]["id"]
        options = dict(
            query=query,
            top_k=k,
            retrieval_strategy=strategy,
            reranker=settings.reranker,
            compressor=settings.compressor,
            ordering="descending",
            query_transform=settings.transform,
            max_context_tokens=settings.budget,
            deduplicate=settings.deduplicate,
        )
        if strategy == "rerank" and settings.reranker == "none":
            options["reranker"] = "lexical"
        if strategy not in {"bm25", "graph", "sparse"}:
            options.update(
                embedding_model=settings.embedding or None,
                target_dimensions=settings.dimensions,
            )
            if strategy not in {"multi_vector", "mmr", "iterative"}:
                options.update(
                    vector_backend=settings.backend,
                    index_type=settings.faiss if settings.backend == "faiss" else None,
                )
        if settings.transform == "multi_query":
            options["num_queries"] = settings.num_queries
        if settings.transform == "decomposition":
            options["max_sub_queries"] = settings.max_sub_queries
        if strategy == "ensemble":
            options.update(
                ensemble_retrievers=["bm25", "dense"],
                ensemble_weights=[1 - settings.dense_weight, settings.dense_weight],
            )
        if strategy == "mmr":
            options.update(
                fetch_k=max(settings.fetch_k, k), lambda_mult=settings.diversity
            )
        if strategy == "iterative":
            options["max_steps"] = settings.steps
        response = self.run_library(options, self.repo, self.path)
        trace = [
            f"Document retriever · {response['retrieval_strategy']}",
            *response["agent_trace"],
        ]
        trace += response["query_transform"]["queries"]
        trace.append("Post-processing · " + json.dumps(response["post_retrieval"]))
        hits = []
        for source in response["sources"]:
            i = self.positions[source["chunk_id"]]
            h = dict(
                i=i,
                score=source["score"],
                first_score=source["before_score"],
                before_rank=source["before_rank"],
            )
            text = source["content"]
            if text != self.chunks[i].content:
                h["context"] = text
            hits.append(h)
        row.update(
            trace=trace,
            hits=hits,
            models=response["models"],
            index=response["index"],
            stages=response["timings_ms"],
            rerank_ms=response["timings_ms"]["rerank"],
        )


def sources_for(row, chunks):
    return [
        SearchResult(
            replace(chunks[h["i"]], content=h["context"])
            if "context" in h
            else chunks[h["i"]],
            h["score"],
            rank,
        )
        for rank, h in enumerate(row["hits"], 1)
    ]


def prepare_context(settings, query, row, chunks, client):
    """Measure retrieval separately from the evidence order used by the answer model."""
    raw = sources_for(row, chunks)
    output = apply_post_retrieval_pipeline(
        query=query,
        candidates=raw,
        top_k=max(1, len(raw)),
        reranker="none",
        compressor=settings.compressor,
        max_context_tokens=settings.budget,
        deduplicate=settings.deduplicate,
        ordering="descending",
        ollama=client,
    )
    lookup = {c.chunk.id: h for c, h in zip(raw, row["hits"])}
    row["hits"] = [
        dict(lookup[r.chunk.id], context=r.chunk.content) for r in output.results
    ]
    row["trace"].append(
        f"Context · {settings.compressor}, deduplication {settings.deduplicate}"
    )


def answer(settings, query, row, chunks, client):
    sources = sources_for(row, chunks)
    prompt, cut = build_prompt_for_template(
        settings.template, query, sources, context_window_tokens=settings.context_limit
    )
    row.update(prompt=prompt, truncated=cut)
    start = perf_counter()
    generated = get_generator(settings.template, ollama=client).generate(
        query,
        sources,
        temperature=settings.temperature,
        context_window_tokens=settings.context_limit,
    )
    if not generated.answer.strip():
        raise ValueError("Blank model response")
    row.update(
        answer=generated.answer,
        quotes=generated.quotes,
        structured=generated.structured_data,
        generation_ms=round(1000 * (perf_counter() - start), 3),
    )
    if settings.verifier != "none":
        # Verify only the truncated evidence that was actually passed to the generator.
        text, _ = format_evidence_blocks(
            sources,
            max_evidence_tokens=max(
                128, settings.context_limit - 320 - _token_len(query)
            ),
        )
        verifier = get_faithfulness_verifier(settings.verifier, ollama=client)
        row["verification"] = verifier.verify(
            text, generated.answer, threshold=settings.min_support
        ).to_dict()
