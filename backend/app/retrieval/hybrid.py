from app.domain import SearchResult


class HybridRetriever:
    def __init__(self, rrf_k: int = 60) -> None:
        if rrf_k < 0:
            raise ValueError("rrf_k must be greater than or equal to zero.")
        self.rrf_k = rrf_k

    def fuse(
        self,
        ranking_lists: list[list[SearchResult]],
        top_k: int,
    ) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")

        fused: dict[str, float] = {}
        chunks = {}
        for ranking in ranking_lists:
            for position, result in enumerate(ranking, start=1):
                chunk_id = result.chunk.id
                fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (
                    self.rrf_k + position
                )
                chunks[chunk_id] = result.chunk

        ranked = sorted(
            fused.items(),
            key=lambda item: (-item[1], item[0]),
        )
        return [
            SearchResult(chunk=chunks[chunk_id], score=score, rank=rank)
            for rank, (chunk_id, score) in enumerate(ranked[:top_k], start=1)
        ]
