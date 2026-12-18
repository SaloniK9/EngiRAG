from collections.abc import Callable
from dataclasses import dataclass, replace
import json
import re
import time
from typing import Any

import tiktoken

from app.domain import SearchResult
from app.embeddings.ollama import OllamaClient, OllamaUnavailableError
from app.query_transforms.strategies import _extract_exact_value_units

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[._/%+-][A-Za-z0-9]+)*|[^\w\s]")
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+|\n+")
_CROSS_ENCODER_CACHE: dict[str, Any] = {}
_ENCODING = tiktoken.get_encoding("cl100k_base")


class RerankerUnavailableError(RuntimeError):
    """Raised when a cross-encoder or reranker backend cannot be loaded or invoked."""


@dataclass(frozen=True)
class RankedItemMetadata:
    before_rank: int
    after_rank: int
    before_score: float
    after_score: float


@dataclass(frozen=True)
class PostRetrievalOutput:
    results: list[SearchResult]
    rank_metadata: dict[str, RankedItemMetadata]
    rerank_ms: float
    compression_ms: float


def _exact_unit_adjustment(query: str, text: str) -> float:
    """Apply a strong exact case-sensitive numeric+unit priority adjustment."""
    expected = _extract_exact_value_units(query)
    if not expected:
        return 0.0
    delta = 0.0
    for _, number, unit in expected:
        exact_pat = re.compile(rf"(?<!\w){re.escape(number)}\s*{re.escape(unit)}(?!\w)")
        ci_pat = re.compile(
            rf"(?<!\w){re.escape(number)}\s*{re.escape(unit)}(?!\w)",
            flags=re.IGNORECASE,
        )
        if exact_pat.search(text):
            delta += 5.0
        elif ci_pat.search(text):
            delta -= 5.0
    return delta


class LexicalReranker:
    """Deterministic lexical overlap reranker preserving exact engineering units."""

    def rerank(
        self,
        query: str,
        candidates: list[SearchResult],
        top_k: int,
    ) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")
        if not candidates:
            return []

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
            unit_adj = _exact_unit_adjustment(query, candidate_text)
            score = (coverage * 10.0) + result.score + unit_adj
            scored.append((score, original_rank, result))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            SearchResult(chunk=result.chunk, score=score, rank=rank)
            for rank, (score, _, result) in enumerate(scored[:top_k], start=1)
        ]


class CrossEncoderReranker:
    """Cross-encoder reranker (e.g., BAAI/bge-reranker-base) via sentence-transformers."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        *,
        model_loader: Callable[[str], Any] | None = None,
        predict_fn: Callable[[list[tuple[str, str]]], list[float]] | None = None,
    ) -> None:
        self.model_name = model_name
        self._model_loader = model_loader
        self._predict_fn = predict_fn

    def _get_model(self) -> Any:
        if self._model_loader is not None:
            try:
                return self._model_loader(self.model_name)
            except RerankerUnavailableError:
                raise
            except Exception as error:
                raise RerankerUnavailableError(
                    f"Could not load cross-encoder model '{self.model_name}': {error}"
                ) from error

        if self.model_name in _CROSS_ENCODER_CACHE:
            return _CROSS_ENCODER_CACHE[self.model_name]

        try:
            from sentence_transformers import CrossEncoder
        except ImportError as error:
            raise RerankerUnavailableError(
                f"Cross-encoder reranker '{self.model_name}' requires the "
                "'sentence-transformers' package. Install sentence-transformers or "
                "select 'lexical' reranking."
            ) from error

        try:
            model = CrossEncoder(self.model_name)
        except Exception as error:
            raise RerankerUnavailableError(
                f"Failed to load CrossEncoder '{self.model_name}': {error}"
            ) from error

        _CROSS_ENCODER_CACHE[self.model_name] = model
        return model

    def rerank(
        self,
        query: str,
        candidates: list[SearchResult],
        top_k: int,
    ) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")
        if not candidates:
            return []

        pairs = [(query, result.chunk.content) for result in candidates]
        if self._predict_fn is not None:
            try:
                raw_scores = self._predict_fn(pairs)
            except RerankerUnavailableError:
                raise
            except Exception as error:
                raise RerankerUnavailableError(
                    f"Cross-encoder scoring failed for '{self.model_name}': {error}"
                ) from error
        else:
            model = self._get_model()
            try:
                raw_scores = model.predict(pairs)
            except Exception as error:
                raise RerankerUnavailableError(
                    f"Cross-encoder prediction failed for '{self.model_name}': {error}"
                ) from error

        score_list = (
            raw_scores.tolist()
            if hasattr(raw_scores, "tolist")
            else list(raw_scores)
        )
        if len(score_list) != len(candidates):
            raise RerankerUnavailableError(
                f"Cross-encoder '{self.model_name}' returned {len(score_list)} scores "
                f"for {len(candidates)} candidates."
            )

        scored: list[tuple[float, int, SearchResult]] = []
        for idx, (result, ce_score) in enumerate(zip(candidates, score_list), start=1):
            adjusted = float(ce_score) + _exact_unit_adjustment(
                query, result.chunk.content
            )
            scored.append((adjusted, idx, result))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            SearchResult(chunk=result.chunk, score=score, rank=rank)
            for rank, (score, _, result) in enumerate(scored[:top_k], start=1)
        ]


class LLMReranker:
    """Ollama-backed relevance scorer for candidate chunks."""

    def __init__(self, ollama: OllamaClient | None = None) -> None:
        self.ollama = ollama

    def rerank(
        self,
        query: str,
        candidates: list[SearchResult],
        top_k: int,
    ) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")
        if not candidates:
            return []
        if self.ollama is None:
            raise OllamaUnavailableError(
                "Ollama client is required for 'llm' reranking."
            )

        candidate_lines = "\n".join(
            f"[{idx}] {result.chunk.content[:400].replace(chr(10), ' ')}"
            for idx, result in enumerate(candidates, start=1)
        )
        prompt = (
            "Score each candidate engineering passage from 0.0 to 10.0 for how directly "
            "it answers the question. Preserve strict unit/value matches (e.g. 10 MPa vs 10 mPa).\n"
            'Respond ONLY with JSON mapping candidate index to score, e.g. {"1": 9.5, "2": 2.0}.\n\n'
            f"Question: {query}\n\nCandidates:\n{candidate_lines}\n\nScores JSON:"
        )
        raw = self.ollama.generate(prompt)
        parsed_scores = _parse_llm_rerank_scores(raw)

        scored: list[tuple[float, int, SearchResult]] = []
        for idx, result in enumerate(candidates, start=1):
            base_score = parsed_scores.get(idx, result.score)
            adjusted = float(base_score) + _exact_unit_adjustment(
                query, result.chunk.content
            )
            scored.append((adjusted, idx, result))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            SearchResult(chunk=result.chunk, score=score, rank=rank)
            for rank, (score, _, result) in enumerate(scored[:top_k], start=1)
        ]


def _parse_llm_rerank_scores(raw: str) -> dict[int, float]:
    match = re.search(r"\{.*\}", raw.strip(), flags=re.DOTALL)
    if not match:
        return {}
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, dict):
        return {}
    parsed: dict[int, float] = {}
    for key, val in payload.items():
        try:
            idx = int(str(key).strip().strip("[]S"))
            parsed[idx] = float(val)
        except (TypeError, ValueError):
            continue
    return parsed


def deduplicate_results(
    results: list[SearchResult],
    *,
    similarity_threshold: float = 0.85,
) -> list[SearchResult]:
    """Remove duplicate or near-identical overlapping chunks while keeping unit distinctions."""
    if not results:
        return []
    kept: list[SearchResult] = []
    kept_tokens: list[set[str]] = []
    kept_units: list[list[tuple[str, str, str]]] = []
    seen_ids: set[str] = set()

    for result in results:
        if result.chunk.id in seen_ids:
            continue
        tokens = set(_TOKEN_PATTERN.findall(result.chunk.content))
        units = _extract_exact_value_units(result.chunk.content)
        is_duplicate = False
        for existing_tokens, existing_units in zip(kept_tokens, kept_units):
            if units != existing_units:
                continue
            union = tokens | existing_tokens
            if not union:
                is_duplicate = True
                break
            jaccard = len(tokens & existing_tokens) / len(union)
            if jaccard >= similarity_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            seen_ids.add(result.chunk.id)
            kept.append(result)
            kept_tokens.append(tokens)
            kept_units.append(units)

    return [
        SearchResult(chunk=item.chunk, score=item.score, rank=rank)
        for rank, item in enumerate(kept, start=1)
    ]


def _token_count(text: str) -> int:
    return len(_ENCODING.encode(text))


def _trim_to_token_budget(text: str, budget: int) -> str:
    if budget <= 0:
        return ""
    tokens = _ENCODING.encode(text)
    if len(tokens) <= budget:
        return text
    return _ENCODING.decode(tokens[:budget]).strip()


def compress_results(
    query: str,
    results: list[SearchResult],
    *,
    compressor: str,
    max_context_tokens: int = 1500,
    ollama: OllamaClient | None = None,
) -> list[SearchResult]:
    """Compress retrieved chunks to fit max_context_tokens using extractive or LLM summarization."""
    if compressor == "none" or not results:
        return results
    if max_context_tokens < 100:
        raise ValueError("max_context_tokens must be at least 100.")

    if compressor == "summarize":
        if ollama is None:
            raise OllamaUnavailableError(
                "Ollama client is required for 'summarize' context compression."
            )
        remaining_budget = max_context_tokens
        compressed: list[SearchResult] = []
        for idx, result in enumerate(results):
            if remaining_budget <= 20:
                break
            chunks_left = max(1, len(results) - idx)
            target_tokens = max(40, remaining_budget // chunks_left)
            prompt = (
                f"Compress this engineering document chunk into concise factual notes "
                f"(under ~{target_tokens} tokens) relevant to the question. "
                "STRICTLY preserve all model numbers, numeric values, signs, and "
                "case-sensitive units (e.g., 10 MPa vs 10 mPa). Output only the compressed text.\n\n"
                f"Question: {query}\n\nChunk:\n{result.chunk.content}\n\nCompressed:"
            )
            summary = ollama.generate(prompt).strip() or result.chunk.content
            summary = _trim_to_token_budget(summary, remaining_budget)
            used = _token_count(summary)
            remaining_budget = max(0, remaining_budget - used)
            new_chunk = replace(
                result.chunk,
                content=summary,
                raw_content=result.chunk.raw_content or result.chunk.content,
            )
            compressed.append(
                SearchResult(chunk=new_chunk, score=result.score, rank=result.rank)
            )
        return compressed

    if compressor == "extractive":
        query_terms = set(_TOKEN_PATTERN.findall(query.casefold()))
        remaining_budget = max_context_tokens
        compressed = []
        for idx, result in enumerate(results):
            if remaining_budget <= 10:
                break
            sentences = [
                part.strip()
                for part in _SENTENCE_SPLIT_PATTERN.split(result.chunk.content)
                if part.strip()
            ]
            if not sentences:
                continue
            scored_sentences: list[tuple[float, int, str]] = []
            for s_idx, sentence in enumerate(sentences):
                s_terms = set(_TOKEN_PATTERN.findall(sentence.casefold()))
                overlap = len(query_terms & s_terms) / len(query_terms) if query_terms else 0.0
                unit_adj = _exact_unit_adjustment(query, sentence)
                scored_sentences.append((overlap * 10.0 + unit_adj, s_idx, sentence))
            scored_sentences.sort(key=lambda item: (-item[0], item[1]))
            relevant_sentences = [item for item in scored_sentences if item[0] > 0.0]
            candidate_sentences = relevant_sentences or scored_sentences

            chunks_left = max(1, len(results) - idx)
            per_chunk_budget = max(30, min(remaining_budget, remaining_budget // chunks_left + 40))
            picked: list[tuple[int, str]] = []
            used_for_chunk = 0
            for _, s_idx, sentence in candidate_sentences:
                cost = _token_count(sentence)
                if not picked or used_for_chunk + cost <= per_chunk_budget:
                    if used_for_chunk + cost > remaining_budget and picked:
                        continue
                    picked.append((s_idx, sentence))
                    used_for_chunk += cost
                if used_for_chunk >= per_chunk_budget:
                    break
            picked.sort(key=lambda item: item[0])
            text = " ".join(s for _, s in picked).strip()
            text = _trim_to_token_budget(text, remaining_budget)
            if not text:
                continue
            remaining_budget = max(0, remaining_budget - _token_count(text))
            new_chunk = replace(
                result.chunk,
                content=text,
                raw_content=result.chunk.raw_content or result.chunk.content,
            )
            compressed.append(
                SearchResult(chunk=new_chunk, score=result.score, rank=result.rank)
            )
        return compressed

    raise ValueError(
        f"Unsupported compressor '{compressor}'. Choose from: none, extractive, summarize."
    )


def order_results(
    results: list[SearchResult],
    *,
    ordering: str = "descending",
) -> list[SearchResult]:
    """Order retrieved chunks as 'descending' or 'lost_in_middle' (best at start & end)."""
    if ordering == "descending":
        return [
            SearchResult(chunk=item.chunk, score=item.score, rank=rank)
            for rank, item in enumerate(results, start=1)
        ]
    if ordering != "lost_in_middle":
        raise ValueError(
            f"Unsupported ordering '{ordering}'. Choose from: descending, lost_in_middle."
        )
    if len(results) <= 2:
        return [
            SearchResult(chunk=item.chunk, score=item.score, rank=rank)
            for rank, item in enumerate(results, start=1)
        ]

    front: list[SearchResult] = []
    back: list[SearchResult] = []
    for index, item in enumerate(results):
        if index % 2 == 0:
            front.append(item)
        else:
            back.append(item)
    arranged = [*front, *reversed(back)]
    return [
        SearchResult(chunk=item.chunk, score=item.score, rank=rank)
        for rank, item in enumerate(arranged, start=1)
    ]


def apply_post_retrieval_pipeline(
    *,
    query: str,
    candidates: list[SearchResult],
    top_k: int,
    reranker: str = "none",
    rerank_model: str = "BAAI/bge-reranker-base",
    compressor: str = "none",
    max_context_tokens: int = 1500,
    deduplicate: bool = False,
    ordering: str = "descending",
    ollama: OllamaClient | None = None,
    cross_encoder_loader: Callable[[str], Any] | None = None,
    cross_encoder_predict_fn: Callable[[list[tuple[str, str]]], list[float]] | None = None,
) -> PostRetrievalOutput:
    """Run configurable post-retrieval stages and track before/after chunk ranks."""
    if not candidates:
        return PostRetrievalOutput(
            results=[],
            rank_metadata={},
            rerank_ms=0.0,
            compression_ms=0.0,
        )

    before_ranks = {
        item.chunk.id: (idx, float(item.score))
        for idx, item in enumerate(candidates, start=1)
    }

    working = list(candidates)
    if deduplicate:
        working = deduplicate_results(working)

    rerank_ms = 0.0
    if reranker != "none":
        started = time.perf_counter()
        if reranker == "lexical":
            working = LexicalReranker().rerank(query, working, top_k)
        elif reranker == "cross_encoder":
            working = CrossEncoderReranker(
                model_name=rerank_model,
                model_loader=cross_encoder_loader,
                predict_fn=cross_encoder_predict_fn,
            ).rerank(query, working, top_k)
        elif reranker == "llm":
            working = LLMReranker(ollama=ollama).rerank(query, working, top_k)
        else:
            raise ValueError(
                f"Unsupported reranker '{reranker}'. Choose from: none, lexical, cross_encoder, llm."
            )
        rerank_ms = (time.perf_counter() - started) * 1000
    else:
        working = [
            SearchResult(chunk=item.chunk, score=item.score, rank=rank)
            for rank, item in enumerate(working[:top_k], start=1)
        ]

    compression_ms = 0.0
    if compressor != "none":
        started = time.perf_counter()
        working = compress_results(
            query,
            working,
            compressor=compressor,
            max_context_tokens=max_context_tokens,
            ollama=ollama,
        )
        compression_ms = (time.perf_counter() - started) * 1000

    working = order_results(working, ordering=ordering)

    rank_metadata: dict[str, RankedItemMetadata] = {}
    for after_rank, item in enumerate(working, start=1):
        b_rank, b_score = before_ranks.get(item.chunk.id, (after_rank, float(item.score)))
        rank_metadata[item.chunk.id] = RankedItemMetadata(
            before_rank=b_rank,
            after_rank=after_rank,
            before_score=b_score,
            after_score=float(item.score),
        )

    return PostRetrievalOutput(
        results=working,
        rank_metadata=rank_metadata,
        rerank_ms=rerank_ms,
        compression_ms=compression_ms,
    )
