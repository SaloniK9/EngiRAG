from app.domain import Chunk, SearchResult
from app.retrieval.dense import DenseRetriever
from app.storage.repository import SQLiteRepository
from app.vector_stores.base import BaseVectorStore, VectorFilters, matches_filters


class SQLiteExactVectorStore(BaseVectorStore):
    """Default backward-compatible exact cosine scan backed by SQLite chunk_embeddings."""

    backend_id = "sqlite_exact"
    supports_metadata_filtering = True

    def __init__(
        self,
        repository: SQLiteRepository,
        *,
        embedding_model: str,
        target_dimensions: int | None = None,
    ) -> None:
        super().__init__(
            embedding_model=embedding_model,
            target_dimensions=target_dimensions,
        )
        self.repository = repository

    def index_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if not chunks:
            return
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match vector count ({len(vectors)})."
            )
        embedding_type = "matryoshka" if self.target_dimensions is not None else "dense"
        self.repository.save_chunk_embeddings(
            self.embedding_model,
            {chunk.id: vector for chunk, vector in zip(chunks, vectors)},
            target_dimensions=self.target_dimensions,
            embedding_type=embedding_type,
        )

    def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: VectorFilters | None = None,
    ) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")
        all_chunks = self.repository.get_chunks()
        filtered_chunks = [
            chunk for chunk in all_chunks if matches_filters(chunk, filters)
        ]
        if not filtered_chunks:
            return []

        cached = self.repository.get_chunk_embeddings(
            self.embedding_model,
            [chunk.id for chunk in filtered_chunks],
            target_dimensions=self.target_dimensions,
        )
        indexed_chunks = [chunk for chunk in filtered_chunks if chunk.id in cached]
        if not indexed_chunks:
            return []

        vectors = [query_vector, *(cached[chunk.id] for chunk in indexed_chunks)]
        return DenseRetriever(lambda _: []).rank(indexed_chunks, top_k, vectors)

    def delete_document(self, doc_id: str) -> None:
        # SQLite ON DELETE CASCADE removes chunk_embeddings when documents/chunks are deleted.
        _ = doc_id

    def rebuild(self) -> None:
        # Exact SQLite scan reads directly from chunk_embeddings with no secondary index state.
        return None
