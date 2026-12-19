from collections.abc import Callable

from app.domain import Chunk, SearchResult
from app.embeddings.base import SparseVector

SparseEmbedFunction = Callable[[list[str]], list[SparseVector]]


class SparseRetriever:
    """Learned sparse retrieval using dot-product scoring over term-weight dictionaries."""

    def __init__(self, embed: SparseEmbedFunction | None = None) -> None:
        self.embed = embed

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
        if self.embed is None:
            raise ValueError("SparseRetriever.retrieve requires an embed function.")
        vectors = self.embed([query, *(chunk.content for chunk in chunks)])
        return self.rank(chunks, top_k, vectors)

    @staticmethod
    def rank(
        chunks: list[Chunk],
        top_k: int,
        vectors: list[SparseVector],
    ) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")
        if not chunks:
            return []
        if len(vectors) != len(chunks) + 1:
            raise ValueError(
                "Sparse embedding provider returned an unexpected number of vectors."
            )
        query_vector = vectors[0]
        if not isinstance(query_vector, dict):
            raise ValueError("Sparse query embedding must be a term-weight dictionary.")

        scored: list[tuple[int, float]] = []
        for index, doc_vector in enumerate(vectors[1:]):
            if not isinstance(doc_vector, dict):
                raise ValueError(
                    "Sparse chunk embedding must be a term-weight dictionary."
                )
            score = sum(
                float(weight) * float(doc_vector.get(term, 0.0))
                for term, weight in query_vector.items()
            )
            scored.append((index, score))

        ranked = sorted(scored, key=lambda item: (-item[1], item[0]))
        return [
            SearchResult(chunk=chunks[index], score=score, rank=rank)
            for rank, (index, score) in enumerate(ranked[:top_k], start=1)
        ]
