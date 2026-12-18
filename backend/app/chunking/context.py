from dataclasses import replace
from typing import Any

from app.domain import Chunk, SearchResult


def expand_retrieved_context(
    results: list[SearchResult],
    all_chunks: list[Chunk],
    documents_by_id: dict[str, dict[str, Any]] | None = None,
    window_size_override: int | None = None,
) -> list[SearchResult]:
    """Expand parent-child and sentence-window hits to full parent/surrounding context."""
    if not results:
        return []

    sentence_chunks_by_doc: dict[str, list[Chunk]] = {}
    sentence_positions: dict[str, int] = {}
    for chunk in sorted(all_chunks, key=lambda item: (item.document_id, item.ordinal, item.id)):
        if (
            chunk.chunking_strategy == "sentence_window"
            and chunk.metadata.get("content_type") != "table"
        ):
            doc_list = sentence_chunks_by_doc.setdefault(chunk.document_id, [])
            sentence_positions[chunk.id] = len(doc_list)
            doc_list.append(chunk)

    expanded: list[SearchResult] = []
    seen_parent_keys: set[tuple[str, str]] = set()
    seen_window_keys: set[tuple[str, str]] = set()

    for result in results:
        chunk = result.chunk
        if chunk.chunking_strategy == "parent_child" and chunk.parent_content:
            parent_key = (chunk.document_id, chunk.parent_id or chunk.parent_content)
            if parent_key in seen_parent_keys:
                continue
            seen_parent_keys.add(parent_key)
            expanded_chunk = replace(
                chunk,
                content=chunk.parent_content,
                metadata={**chunk.metadata, "matched_content": chunk.content},
            )
            expanded.append(
                SearchResult(
                    chunk=expanded_chunk,
                    score=result.score,
                    rank=len(expanded) + 1,
                )
            )
            continue

        if (
            chunk.chunking_strategy == "sentence_window"
            and chunk.id in sentence_positions
        ):
            window_size = _resolve_window_size(
                chunk, documents_by_id, window_size_override
            )
            doc_sentences = sentence_chunks_by_doc[chunk.document_id]
            pos = sentence_positions[chunk.id]
            start = max(0, pos - window_size)
            end = min(len(doc_sentences), pos + window_size + 1)
            window_text = " ".join(item.content for item in doc_sentences[start:end])
            window_key = (chunk.document_id, f"{start}:{end}")
            if window_key in seen_window_keys:
                continue
            seen_window_keys.add(window_key)
            expanded_chunk = replace(
                chunk,
                content=window_text,
                metadata={
                    **chunk.metadata,
                    "matched_content": chunk.content,
                    "window_size": window_size,
                },
            )
            expanded.append(
                SearchResult(
                    chunk=expanded_chunk,
                    score=result.score,
                    rank=len(expanded) + 1,
                )
            )
            continue

        expanded.append(
            SearchResult(
                chunk=chunk,
                score=result.score,
                rank=len(expanded) + 1,
            )
        )

    return expanded


def _resolve_window_size(
    chunk: Chunk,
    documents_by_id: dict[str, dict[str, Any]] | None,
    override: int | None,
) -> int:
    if override is not None:
        return max(0, int(override))
    if "window_size" in chunk.metadata:
        return max(0, int(chunk.metadata["window_size"]))
    if documents_by_id and chunk.document_id in documents_by_id:
        params = documents_by_id[chunk.document_id].get("chunking_params") or {}
        if "window_size" in params:
            return max(0, int(params["window_size"]))
    return 2
