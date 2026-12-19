from collections.abc import Callable
from dataclasses import replace
import hashlib
import math
from typing import Any

from app.domain import Chunk, SearchResult
from app.embeddings.base import BaseEmbedder
from app.embeddings.ollama import OllamaClient, OllamaUnavailableError
from app.storage.repository import SQLiteRepository


def generate_chunk_representations(
    chunks: list[Chunk],
    *,
    ollama: OllamaClient | None = None,
    generator_fn: Callable[[Chunk], list[str]] | None = None,
) -> list[tuple[str, str, str, str]]:
    """Generate concise summary/hypothetical-question representations for chunks."""
    if not chunks:
        return []
    rows: list[tuple[str, str, str, str]] = []
    for chunk in chunks:
        if generator_fn is not None:
            reps = [item.strip() for item in generator_fn(chunk) if item and item.strip()]
        else:
            if ollama is None:
                raise OllamaUnavailableError(
                    "Ollama client is required to generate multi-vector chunk representations."
                )
            prompt = (
                "Generate 2 concise search representations for the engineering chunk below:\n"
                "1) A 1-sentence technical summary preserving exact part numbers, values, and units.\n"
                "2) A direct technical question this chunk answers.\n"
                "Output exactly 2 lines with no numbering or commentary.\n\n"
                f"Section: {chunk.section_heading or 'N/A'}\n"
                f"Chunk:\n{chunk.content}\n\nRepresentations:"
            )
            raw = ollama.generate(prompt)
            reps = [
                line.lstrip("0123456789.-• ").strip()
                for line in raw.splitlines()
                if line.strip()
            ][:2]
        if not reps:
            reps = [chunk.content]
        for index, rep_text in enumerate(reps):
            rep_type = "summary" if index == 0 else "hypothetical_question"
            rep_id = hashlib.sha256(
                f"{chunk.id}:{rep_type}:{index}".encode("utf-8")
            ).hexdigest()[:24]
            rows.append((rep_id, chunk.id, rep_type, rep_text))
    return rows


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        raise ValueError("Embedding dimensions do not match for multi-vector search.")
    left_norm = math.sqrt(sum(v * v for v in left))
    right_norm = math.sqrt(sum(v * v for v in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


class MultiVectorRetriever:
    """Search over summary/question chunk representations and return parent chunk text."""

    def __init__(
        self,
        repository: SQLiteRepository,
        embedder: BaseEmbedder,
        *,
        ollama: OllamaClient | None = None,
        target_dimensions: int | None = None,
        representation_generator: Callable[[Chunk], list[str]] | None = None,
    ) -> None:
        self.repository = repository
        self.embedder = embedder
        self.ollama = ollama
        self.target_dimensions = target_dimensions
        self.representation_generator = representation_generator

    def ensure_representations(self, chunks: list[Chunk]) -> dict[str, list[dict[str, str]]]:
        chunk_ids = [chunk.id for chunk in chunks]
        existing = self.repository.get_chunk_representations(chunk_ids)
        missing = [chunk for chunk in chunks if not existing.get(chunk.id)]
        if missing:
            generated = generate_chunk_representations(
                missing,
                ollama=self.ollama,
                generator_fn=self.representation_generator,
            )
            self.repository.save_chunk_representations(generated)
            existing = self.repository.get_chunk_representations(chunk_ids)
        return existing

    def retrieve(
        self,
        query: str,
        chunks: list[Chunk],
        top_k: int,
    ) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")
        if not chunks:
            return []

        reps_by_chunk = self.ensure_representations(chunks)
        all_reps: list[dict[str, Any]] = []
        chunk_by_id = {chunk.id: chunk for chunk in chunks}
        for chunk in chunks:
            for rep in reps_by_chunk.get(chunk.id, []):
                all_reps.append(rep)

        if not all_reps:
            return []

        rep_ids = [rep["id"] for rep in all_reps]
        cached_vectors = self.repository.get_representation_embeddings(
            self.embedder.model_id,
            rep_ids,
            target_dimensions=self.target_dimensions,
        )
        missing_reps = [rep for rep in all_reps if rep["id"] not in cached_vectors]
        if missing_reps:
            vectors = self.embedder.embed_texts([rep["content"] for rep in missing_reps])
            if len(vectors) != len(missing_reps):
                raise ValueError(
                    "Embedder returned unexpected vector count for multi-vector representations."
                )
            new_entries = {
                rep["id"]: [float(v) for v in vec]
                for rep, vec in zip(missing_reps, vectors)
            }
            cached_vectors.update(new_entries)
            self.repository.save_representation_embeddings(
                self.embedder.model_id,
                new_entries,
                target_dimensions=self.target_dimensions,
            )

        query_vec = [float(v) for v in self.embedder.embed_query(query)]
        best_by_chunk: dict[str, tuple[float, str]] = {}
        for rep in all_reps:
            vec = cached_vectors.get(rep["id"])
            if vec is None:
                continue
            score = _cosine(query_vec, vec)
            chunk_id = rep["chunk_id"]
            prev = best_by_chunk.get(chunk_id)
            if prev is None or score > prev[0]:
                best_by_chunk[chunk_id] = (score, rep["content"])

        ranked = sorted(
            best_by_chunk.items(),
            key=lambda item: (-item[1][0], item[0]),
        )
        results: list[SearchResult] = []
        for rank, (chunk_id, (score, matched_rep)) in enumerate(ranked[:top_k], start=1):
            base_chunk = chunk_by_id[chunk_id]
            enriched_chunk = replace(
                base_chunk,
                metadata={
                    **base_chunk.metadata,
                    "matched_content": matched_rep,
                    "matched_representation": matched_rep,
                },
            )
            results.append(SearchResult(chunk=enriched_chunk, score=score, rank=rank))
        return results
