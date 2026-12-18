from app.domain import Chunk, SearchResult


def _normalize_scores(results: list[SearchResult]) -> dict[str, tuple[float, Chunk]]:
    if not results:
        return {}
    scores = [item.score for item in results]
    max_score = max(scores)
    min_score = min(scores)
    span = max_score - min_score
    normalized: dict[str, tuple[float, Chunk]] = {}
    for item in results:
        if span > 0:
            norm = (item.score - min_score) / span
        elif max_score > 0:
            norm = 1.0
        else:
            norm = 0.0
        prev = normalized.get(item.chunk.id)
        if prev is None or norm > prev[0]:
            normalized[item.chunk.id] = (norm, item.chunk)
    return normalized


class EnsembleRetriever:
    """Weighted score-fusion retriever across configurable retrievers (bm25, dense, sparse)."""

    @staticmethod
    def validate_weights(
        retrievers: list[str],
        weights: list[float],
    ) -> list[float]:
        if not retrievers:
            raise ValueError("ensemble_retrievers must contain at least one retriever.")
        allowed = {"bm25", "dense", "sparse"}
        unknown = [name for name in retrievers if name not in allowed]
        if unknown:
            raise ValueError(
                f"Unsupported ensemble retriever(s): {', '.join(unknown)}. "
                "Choose from: bm25, dense, sparse."
            )
        if len(retrievers) != len(weights):
            raise ValueError(
                f"ensemble_weights length ({len(weights)}) must match "
                f"ensemble_retrievers length ({len(retrievers)})."
            )
        if any(weight < 0.0 for weight in weights):
            raise ValueError("ensemble_weights values must be non-negative.")
        total = sum(weights)
        if total <= 0.0:
            raise ValueError("ensemble_weights must sum to a value greater than 0.")
        return [float(weight) / total for weight in weights]

    def fuse(
        self,
        ranking_lists: list[list[SearchResult]],
        weights: list[float],
        top_k: int,
    ) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")
        if len(ranking_lists) != len(weights):
            raise ValueError("Number of ranking lists must match number of weights.")
        total_weight = sum(weights)
        if total_weight <= 0.0:
            raise ValueError("Ensemble weights must sum to greater than 0.")
        norm_weights = [float(w) / total_weight for w in weights]

        fused_scores: dict[str, float] = {}
        chunks_by_id: dict[str, Chunk] = {}
        for ranking, weight in zip(ranking_lists, norm_weights):
            if weight == 0.0 or not ranking:
                continue
            normalized = _normalize_scores(ranking)
            for chunk_id, (norm_score, chunk) in normalized.items():
                fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + (
                    weight * norm_score
                )
                chunks_by_id[chunk_id] = chunk

        ranked = sorted(
            fused_scores.items(),
            key=lambda item: (-item[1], item[0]),
        )
        return [
            SearchResult(chunk=chunks_by_id[chunk_id], score=score, rank=rank)
            for rank, (chunk_id, score) in enumerate(ranked[:top_k], start=1)
        ]
