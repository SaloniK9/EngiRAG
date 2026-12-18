import json
import re
from typing import Any

from app.embeddings.ollama import OllamaClient, OllamaUnavailableError
from app.query_transforms.base import BaseQueryTransformer, TransformedQuery

_NUMBER_UNIT_PATTERN = re.compile(
    r"(?<!\w)([+-]?\d+(?:\.\d+)?)\s*(MPa|mPa|kPa|GPa|Pa|kV|mV|V|kA|mA|uA|A|kW|mW|W|kHz|MHz|GHz|Hz|kN|N|mm|cm|um|m|kg|g|mg|°C|C|K|F|%|hrs|hr|h|ms|s)\b"
)
_LINE_PREFIX_PATTERN = re.compile(r"^\s*(?:[-*•]|\d+[.)\]])\s*")


def _require_ollama(ollama: OllamaClient | None, strategy: str) -> OllamaClient:
    if ollama is None:
        raise OllamaUnavailableError(
            f"Ollama client is required for query transformation '{strategy}'."
        )
    return ollama


def _strip_wrapping_quotes(text: str) -> str:
    cleaned = text.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _extract_exact_value_units(query: str) -> list[tuple[str, str, str]]:
    """Return [(full_match, number, unit)] preserving exact unit casing."""
    return [
        (match.group(0), match.group(1), match.group(2))
        for match in _NUMBER_UNIT_PATTERN.finditer(query)
    ]


def _preserve_exact_units(original_query: str, candidate: str) -> str:
    """Restore exact case-sensitive numeric+unit tokens if an LLM altered or dropped them."""
    fixed = candidate
    for full_token, number, unit in _extract_exact_value_units(original_query):
        exact_pattern = re.compile(
            rf"(?<!\w){re.escape(number)}\s*{re.escape(unit)}(?!\w)"
        )
        if exact_pattern.search(fixed):
            continue
        ci_pattern = re.compile(
            rf"(?<!\w){re.escape(number)}\s*{re.escape(unit)}(?!\w)",
            flags=re.IGNORECASE,
        )
        if ci_pattern.search(fixed):
            fixed = ci_pattern.sub(lambda _: full_token, fixed)
        else:
            fixed = f"{fixed.rstrip()} ({full_token})"
    return fixed


def _parse_query_lines(raw: str, *, limit: int) -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()
    for raw_line in raw.splitlines():
        cleaned = _LINE_PREFIX_PATTERN.sub("", raw_line).strip()
        cleaned = _strip_wrapping_quotes(cleaned)
        if not cleaned:
            continue
        lowered = cleaned.casefold()
        if lowered.startswith(("here are", "sub-questions:", "queries:", "paraphrases:")):
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            lines.append(cleaned)
        if len(lines) >= limit:
            break
    return lines


class NoneQueryTransformer(BaseQueryTransformer):
    """Backward-compatible pass-through transformer."""

    strategy = "none"
    requires_ollama = False

    def transform(self, query: str, **params: Any) -> TransformedQuery:
        _ = params
        return TransformedQuery(
            original_query=query,
            strategy=self.strategy,
            queries=[query],
            routed_mode=None,
            metadata={},
        )


class RewriteQueryTransformer(BaseQueryTransformer):
    """Clarify and normalize a query for technical manual search while preserving exact units."""

    strategy = "rewrite"
    requires_ollama = True

    def __init__(self, ollama: OllamaClient | None = None) -> None:
        self.ollama = ollama

    def transform(self, query: str, **params: Any) -> TransformedQuery:
        _ = params
        client = _require_ollama(self.ollama, self.strategy)
        prompt = (
            "Rewrite the following engineering search query to be clear, specific, and "
            "effective for searching technical datasheets and manuals. "
            "STRICT REQUIREMENT: Preserve every model ID, part number, symbol, numeric value, "
            "and case-sensitive unit (for example, keep '10 MPa' vs '10 mPa' exact) unchanged. "
            "Output only the single rewritten query with no commentary.\n\n"
            f"Original query: {query}\n\nRewritten query:"
        )
        raw = client.generate(prompt)
        rewritten = re.sub(
            r"^\s*(?:rewritten\s+query|query)\s*:\s*",
            "",
            raw.strip().splitlines()[0],
            flags=re.IGNORECASE,
        )
        rewritten = _strip_wrapping_quotes(rewritten) or query
        rewritten = _preserve_exact_units(query, rewritten)
        return TransformedQuery(
            original_query=query,
            strategy=self.strategy,
            queries=[rewritten],
            routed_mode=None,
            metadata={"rewritten_query": rewritten},
        )


class MultiQueryTransformer(BaseQueryTransformer):
    """Generate distinct paraphrases for RAG-Fusion multi-query retrieval."""

    strategy = "multi_query"
    requires_ollama = True

    def __init__(self, ollama: OllamaClient | None = None) -> None:
        self.ollama = ollama

    def transform(self, query: str, **params: Any) -> TransformedQuery:
        num_queries = int(params.get("num_queries", 3))
        if num_queries < 2 or num_queries > 5:
            raise ValueError("num_queries must be an integer between 2 and 5.")
        client = _require_ollama(self.ollama, self.strategy)
        prompt = (
            f"Generate exactly {num_queries} distinct search-query paraphrases for the "
            "following engineering question to improve technical document retrieval. "
            "STRICT REQUIREMENT: Preserve all exact model numbers, part IDs, numeric values, "
            "and case-sensitive units (e.g., 10 MPa vs 10 mPa). "
            f"Output exactly {num_queries} lines, one query per line, with no extra explanation.\n\n"
            f"Question: {query}\n\nQueries:"
        )
        raw = client.generate(prompt)
        parsed = _parse_query_lines(raw, limit=num_queries)
        preserved = [_preserve_exact_units(query, item) for item in parsed]
        deduped: list[str] = []
        seen: set[str] = set()
        for item in preserved:
            if item not in seen:
                seen.add(item)
                deduped.append(item)
        if not deduped:
            deduped = [query]
        elif len(deduped) < num_queries and query not in seen:
            deduped.insert(0, query)
        return TransformedQuery(
            original_query=query,
            strategy=self.strategy,
            queries=deduped[:num_queries],
            routed_mode=None,
            metadata={"num_queries": len(deduped[:num_queries])},
        )


class HydeQueryTransformer(BaseQueryTransformer):
    """Hypothetical Document Embeddings (HyDE): generate a technical passage for vector search."""

    strategy = "hyde"
    requires_ollama = True

    def __init__(self, ollama: OllamaClient | None = None) -> None:
        self.ollama = ollama

    def transform(self, query: str, **params: Any) -> TransformedQuery:
        _ = params
        client = _require_ollama(self.ollama, self.strategy)
        prompt = (
            "Write a concise, factual-style technical manual excerpt (2-4 sentences) that "
            "directly answers the following engineering question as if quoted from a datasheet "
            "or specification. Preserve exact model IDs, part numbers, numeric limits, and "
            "case-sensitive units mentioned in the question. Output only the passage.\n\n"
            f"Question: {query}\n\nTechnical passage:"
        )
        passage = _strip_wrapping_quotes(client.generate(prompt))
        if not passage:
            passage = query
        else:
            passage = _preserve_exact_units(query, passage)
        return TransformedQuery(
            original_query=query,
            strategy=self.strategy,
            queries=[passage],
            routed_mode=None,
            metadata={"hypothetical_document": passage},
        )


class StepBackQueryTransformer(BaseQueryTransformer):
    """Generate 1 broader conceptual question alongside the specific original question."""

    strategy = "step_back"
    requires_ollama = True

    def __init__(self, ollama: OllamaClient | None = None) -> None:
        self.ollama = ollama

    def transform(self, query: str, **params: Any) -> TransformedQuery:
        _ = params
        client = _require_ollama(self.ollama, self.strategy)
        prompt = (
            "Given the specific engineering question below, produce ONE broader conceptual or "
            "background step-back question that helps retrieve the relevant system section, "
            "operating principles, or specification context. Preserve any model IDs or units "
            "when relevant. Output only the single step-back question.\n\n"
            f"Specific question: {query}\n\nStep-back question:"
        )
        raw = client.generate(prompt)
        step_back = re.sub(
            r"^\s*(?:step[- ]back\s+question|question)\s*:\s*",
            "",
            raw.strip().splitlines()[0],
            flags=re.IGNORECASE,
        )
        step_back = _strip_wrapping_quotes(step_back) or query
        queries = [query] if step_back == query else [query, step_back]
        return TransformedQuery(
            original_query=query,
            strategy=self.strategy,
            queries=queries,
            routed_mode=None,
            metadata={"step_back_question": step_back},
        )


class DecompositionQueryTransformer(BaseQueryTransformer):
    """Decompose a multi-hop engineering question into 2-4 independent sub-questions."""

    strategy = "decomposition"
    requires_ollama = True

    def __init__(self, ollama: OllamaClient | None = None) -> None:
        self.ollama = ollama

    def transform(self, query: str, **params: Any) -> TransformedQuery:
        max_sub_queries = int(params.get("max_sub_queries", 3))
        if max_sub_queries < 2 or max_sub_queries > 4:
            raise ValueError("max_sub_queries must be an integer between 2 and 4.")
        client = _require_ollama(self.ollama, self.strategy)
        prompt = (
            f"Decompose the following multi-hop engineering question into between 2 and "
            f"{max_sub_queries} concise, independent sub-questions that can each be answered "
            "by retrieving technical documentation. STRICT REQUIREMENT: Preserve all exact "
            "model numbers, part IDs, numeric values, and case-sensitive units (e.g., 10 MPa "
            "vs 10 mPa). Output one sub-question per line with no extra commentary.\n\n"
            f"Question: {query}\n\nSub-questions:"
        )
        raw = client.generate(prompt)
        parsed = _parse_query_lines(raw, limit=max_sub_queries)
        preserved = [_preserve_exact_units(query, item) for item in parsed]
        deduped: list[str] = []
        seen: set[str] = set()
        for item in preserved:
            if item not in seen:
                seen.add(item)
                deduped.append(item)
        if not deduped:
            deduped = [query]
        elif len(deduped) == 1 and deduped[0] != query:
            deduped.append(query)
        return TransformedQuery(
            original_query=query,
            strategy=self.strategy,
            queries=deduped[:max_sub_queries],
            routed_mode=None,
            metadata={"sub_questions": deduped[:max_sub_queries]},
        )


class RoutingQueryTransformer(BaseQueryTransformer):
    """Classify the query and route it to bm25, dense, or hybrid retrieval."""

    strategy = "routing"
    requires_ollama = True

    def __init__(self, ollama: OllamaClient | None = None) -> None:
        self.ollama = ollama

    def transform(self, query: str, **params: Any) -> TransformedQuery:
        _ = params
        client = _require_ollama(self.ollama, self.strategy)
        heuristic_hint = _heuristic_route_hint(query)
        prompt = (
            "Classify the following engineering query into the best retrieval mode:\n"
            "- bm25: exact part number, pin/register lookup, specific numeric/unit spec\n"
            "- dense: conceptual explanation, operating principle, paraphrase-heavy question\n"
            "- hybrid: multi-hop, comparison, or mixed spec + conceptual question\n\n"
            f"Heuristic signal: {heuristic_hint}\n"
            f"Query: {query}\n\n"
            'Respond with JSON: {"mode": "bm25|dense|hybrid", "reason": "short reason"}'
        )
        raw = client.generate(prompt)
        routed_mode, reason = _parse_routing_response(raw, fallback_mode=heuristic_hint)
        return TransformedQuery(
            original_query=query,
            strategy=self.strategy,
            queries=[query],
            routed_mode=routed_mode,
            metadata={"routing_reason": reason, "heuristic_hint": heuristic_hint},
        )


def _heuristic_route_hint(query: str) -> str:
    lower = query.casefold()
    if any(word in lower for word in ("compare", "versus", "vs", "difference", "and also", "both")):
        return "hybrid"
    if _NUMBER_UNIT_PATTERN.search(query) or re.search(r"\b[A-Z]{2,}[0-9A-Z-]*\b", query):
        return "bm25"
    if any(word in lower for word in ("how does", "why", "explain", "principle", "overview", "concept")):
        return "dense"
    return "hybrid"


def _parse_routing_response(raw: str, *, fallback_mode: str) -> tuple[str, str]:
    text = raw.strip()
    json_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if json_match:
        try:
            payload = json.loads(json_match.group(0))
            if isinstance(payload, dict):
                mode = str(payload.get("mode", "")).strip().lower()
                reason = str(payload.get("reason", "")).strip()
                if mode in {"bm25", "dense", "hybrid"}:
                    return mode, reason or f"LLM routed to {mode}"
        except json.JSONDecodeError:
            pass

    lower = text.lower()
    for candidate in ("hybrid", "bm25", "dense"):
        if re.search(rf"\b{candidate}\b", lower):
            return candidate, text.splitlines()[0].strip()[:180]
    return fallback_mode, f"Defaulted to heuristic route '{fallback_mode}'"
