"""Optional reranking and context expansion, separate from the 21 base methods."""

from collections import defaultdict

from time import perf_counter

from app.chunking import expand_retrieved_context, get_chunker
from app.domain import SearchResult
from app.embeddings import get_embedder
from app.query_transforms import get_query_transformer
from app.study_pipelines import fuse


from app.retrieval.post_retrieval import (
    CrossEncoderReranker,
    LexicalReranker,
    LLMReranker,
)


class StudyClient:
    """Use a selected encoder while leaving the generator unchanged."""

    def __init__(self, client, settings):
        self.client = client
        self.encoder = (
            get_embedder(
                settings.embedding or None,
                target_dimensions=settings.dimensions,
                ollama_client=client,
            )
            if settings.embedding or settings.dimensions
            else None
        )

    def embed(self, texts):
        return (
            self.encoder.embed_texts(texts)
            if self.encoder
            else self.client.embed(texts)
        )

    def __getattr__(self, name):
        return getattr(self.client, name)


def split_documents(settings, segments, client, checkpoint):
    # Keep generated contextual prefixes and parent groups inside one source.
    documents = defaultdict(list)
    for s in segments:
        documents[s.document_id].append(s)
    chunks = []
    splitter = get_chunker(settings.strategy, ollama=client)
    for group in documents.values():
        if settings.strategy in {"semantic", "contextual"}:
            checkpoint(
                "Splitting " + group[0].document_name + " · " + settings.strategy
            )
        chunks.extend(
            splitter.chunk(
                group,
                settings.size,
                settings.overlap,
                similarity_threshold=settings.threshold,
                window_size=settings.window,
                preserve_tables=settings.preserve_tables,
                context_prompt_mode=settings.context_prompt_mode,
                parent_chunk_size=settings.parent_size,
                chunk_unit=settings.unit,
            )
        )
    return chunks


def retrieve(search, settings, query, k, row):
    method = settings.reranker
    depth = k if method == "none" else min(30, 3 * k)
    if settings.transform == "none":
        hits, trace = search.retrieve(query, depth)
    else:
        params = {
            "multi_query": {"num_queries": settings.num_queries},
            "decomposition": {"max_sub_queries": settings.max_sub_queries},
        }.get(settings.transform, {})
        transformed = get_query_transformer(
            settings.transform, ollama=search.client
        ).transform(query, **params)
        queries = list(dict.fromkeys(transformed.queries)) or [query]
        rankings = []
        by_index = {}
        trace = ["Query transform · " + settings.transform, *queries]
        for variant in queries:
            candidates, notes = search.retrieve(variant, depth)
            trace.extend(notes)
            rankings.append([(h["i"], h["score"]) for h in candidates])
            for hit in candidates:
                by_index.setdefault(hit["i"], hit)
        if len(rankings) == 1:
            hits = list(by_index.values())
        else:
            hits = [
                dict(by_index[i], score=score) for i, score in fuse(*rankings)[:depth]
            ]
            trace.append("Reciprocal rank fusion across transformed queries")
    chunks = search.chunks
    if method != "none":
        start = perf_counter()
        ranker = {
            "lexical": LexicalReranker,
            "cross_encoder": CrossEncoderReranker,
            "llm": lambda: LLMReranker(search.client),
        }[method]()
        candidates = [
            SearchResult(chunks[h["i"]], h["score"], n) for n, h in enumerate(hits, 1)
        ]
        by_id = {chunks[h["i"]].id: h for h in hits}
        original_rank = {r.chunk.id: r.rank for r in candidates}
        ordered = ranker.rerank(query, candidates, k)
        hits = [
            dict(
                by_id[r.chunk.id],
                before_rank=original_rank[r.chunk.id],
                first_score=by_id[r.chunk.id]["score"],
                score=float(r.score),
            )
            for r in ordered
        ]
        row["rerank_ms"] = round(1000 * (perf_counter() - start), 3)
        trace.append(
            f"{method} reranking · {len(candidates)} candidates → {len(hits)} hits · {row['rerank_ms']} ms"
        )
    # Explicit compression / neighboring-window methods take precedence.
    if settings.strategy in {"parent_child", "sentence_window"} and not any(
        "context" in h for h in hits
    ):
        matches = [
            SearchResult(chunks[h["i"]], h["score"], n) for n, h in enumerate(hits, 1)
        ]
        by_id = {r.chunk.id: h for r, h in zip(matches, hits)}
        hits = [
            dict(by_id[r.chunk.id], context=r.chunk.content)
            for r in expand_retrieved_context(matches, chunks)
        ]
        trace.append(
            settings.strategy + " · expanded context and removed duplicate groups"
        )
    row.update(hits=hits, trace=trace)
