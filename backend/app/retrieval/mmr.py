import math

from app.domain import Chunk, SearchResult


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        raise ValueError("Embedding dimensions do not match for MMR scoring.")
    left_norm = math.sqrt(sum(v * v for v in left))
    right_norm = math.sqrt(sum(v * v for v in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


class MMRRetriever:
    """Maximal Marginal Relevance retriever balancing relevance and diversity."""

    def rank(
        self,
        query_vector: list[float],
        chunks: list[Chunk],
        chunk_vectors: dict[str, list[float]],
        top_k: int,
        *,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
    ) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")
        if fetch_k < 1:
            raise ValueError("fetch_k must be at least 1.")
        if not 0.0 <= lambda_mult <= 1.0:
            raise ValueError("lambda_mult must be between 0.0 and 1.0.")
        if not chunks:
            return []

        candidates: list[tuple[int, Chunk, list[float], float]] = []
        for idx, chunk in enumerate(chunks):
            vec = chunk_vectors.get(chunk.id)
            if vec is None:
                continue
            sim = _cosine(query_vector, vec)
            candidates.append((idx, chunk, vec, sim))

        if not candidates:
            return []

        candidates.sort(key=lambda item: (-item[3], item[0]))
        pool = candidates[: min(fetch_k, len(candidates))]

        selected: list[tuple[Chunk, list[float], float]] = []
        remaining = list(pool)

        while remaining and len(selected) < top_k:
            best_pos = 0
            best_mmr = float("-inf")
            for pos, (_, _, vec, rel_sim) in enumerate(remaining):
                if not selected:
                    mmr_score = rel_sim
                else:
                    max_sim_to_selected = max(
                        _cosine(vec, sel_vec) for _, sel_vec, _ in selected
                    )
                    mmr_score = (
                        lambda_mult * rel_sim
                        - (1.0 - lambda_mult) * max_sim_to_selected
                    )
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_pos = pos
            _, chosen_chunk, chosen_vec, _ = remaining.pop(best_pos)
            selected.append((chosen_chunk, chosen_vec, best_mmr))

        return [
            SearchResult(chunk=chunk, score=float(score), rank=rank)
            for rank, (chunk, _, score) in enumerate(selected, start=1)
        ]
