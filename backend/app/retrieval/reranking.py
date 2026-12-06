import re

from app.domain import SearchResult


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[._/%+-][A-Za-z0-9]+)*|[^\w\s]")


class LexicalReranker:
    """Small deterministic reranker for local, offline deployment."""

    def rerank(self, query: str, candidates: list[SearchResult], top_k: int) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")

        query_terms = set(_TOKEN_PATTERN.findall(query.casefold()))
        scored: list[tuple[float, int, SearchResult]] = []
        for original_rank, result in enumerate(candidates, start=1):
            candidate_text = " ".join(
                (
                    result.chunk.section_heading or "",
                    result.chunk.content,
                    result.chunk.document_name,
                )
            )
            candidate_terms = set(_TOKEN_PATTERN.findall(candidate_text.casefold()))
            overlap = len(query_terms & candidate_terms)
            coverage = overlap / len(query_terms) if query_terms else 0.0
            score = (coverage * 10.0) + result.score
            scored.append((score, original_rank, result))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            SearchResult(chunk=result.chunk, score=score, rank=rank)
            for rank, (score, _, result) in enumerate(scored[:top_k], start=1)
        ]
