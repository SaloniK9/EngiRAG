from collections.abc import Callable
import re

from app.domain import Chunk, SearchResult
from app.embeddings.ollama import OllamaClient, OllamaUnavailableError
from app.query_transforms.strategies import _preserve_exact_units
from app.retrieval.hybrid import HybridRetriever


class IterativeRetriever:
    """Interleaved Retrieval + Chain-of-Thought (IRCoT) multi-step retriever."""

    def __init__(self, ollama: OllamaClient | None = None) -> None:
        self.ollama = ollama

    def retrieve(
        self,
        query: str,
        *,
        step_retrieve: Callable[[str, int], list[SearchResult]],
        top_k: int,
        max_steps: int = 2,
    ) -> tuple[list[SearchResult], list[str]]:
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")
        if max_steps < 1 or max_steps > 5:
            raise ValueError("max_steps must be between 1 and 5.")
        if self.ollama is None:
            raise OllamaUnavailableError(
                "Ollama client is required for 'iterative' (IRCoT) retrieval."
            )

        per_step_results: list[list[SearchResult]] = []
        trace: list[str] = []
        current_query = query
        seen_queries = {query.casefold()}
        candidate_k = max(top_k * 2, top_k)

        for step in range(1, max_steps + 1):
            trace.append(f"ircot_step_{step}:{current_query}")
            step_hits = step_retrieve(current_query, candidate_k)
            if step_hits:
                per_step_results.append(step_hits)

            if step == max_steps:
                break

            evidence_preview = _format_evidence_preview(
                per_step_results, per_step_limit=min(3, max(1, top_k))
            )
            prompt = (
                "You are performing iterative engineering document retrieval (IRCoT).\n"
                "Review the question and retrieved evidence below. If the evidence is "
                "already sufficient to answer accurately, respond with exactly: SUFFICIENT\n"
                "Otherwise, output a single concise follow-up search query to find missing "
                "specifications in the format: FOLLOW_UP: <query>\n"
                "Preserve exact model IDs, numeric values, and case-sensitive units.\n\n"
                f"Original question: {query}\n\n"
                f"Evidence so far:\n{evidence_preview}\n\nDecision:"
            )
            raw = self.ollama.generate(prompt).strip()
            if _is_sufficient(raw):
                trace.append(f"ircot_stop:sufficient_after_step_{step}")
                break

            follow_up = _extract_follow_up(raw)
            if not follow_up:
                trace.append(f"ircot_stop:no_followup_after_step_{step}")
                break
            follow_up = _preserve_exact_units(query, follow_up)
            if follow_up.casefold() in seen_queries:
                trace.append(f"ircot_stop:duplicate_followup_after_step_{step}")
                break
            seen_queries.add(follow_up.casefold())
            current_query = follow_up

        if not per_step_results:
            return [], trace
        fused = HybridRetriever().fuse(per_step_results, top_k)
        return fused, trace


def _format_evidence_preview(
    per_step_results: list[list[SearchResult]],
    *,
    per_step_limit: int = 3,
) -> str:
    seen: set[str] = set()
    lines: list[str] = []
    for step_list in per_step_results:
        for item in step_list[:per_step_limit]:
            if item.chunk.id in seen:
                continue
            seen.add(item.chunk.id)
            snippet = item.chunk.content[:300].replace("\n", " ")
            lines.append(f"- [{item.chunk.document_name}] {snippet}")
    return "\n".join(lines) or "(no evidence retrieved yet)"


def _is_sufficient(raw: str) -> bool:
    first_line = raw.splitlines()[0].strip().upper() if raw else ""
    return first_line.startswith("SUFFICIENT") or first_line == "DONE"


def _extract_follow_up(raw: str) -> str:
    match = re.search(r"FOLLOW_UP\s*:\s*(.+)", raw, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip().strip('"').strip("'")
    first = raw.splitlines()[0].strip() if raw else ""
    return first.strip('"').strip("'")
