from dataclasses import dataclass
import json
import re
from typing import Any

from app.embeddings.ollama import OllamaClient, OllamaUnavailableError
from app.query_transforms.strategies import _preserve_exact_units
from app.vector_stores.base import VectorFilters, normalize_filters


@dataclass(frozen=True)
class SelfQueryResult:
    original_query: str
    cleaned_query: str
    filters: VectorFilters | None
    metadata: dict[str, Any]


class SelfQueryExtractor:
    """Use Ollama to extract structured metadata filters and a semantic query."""

    def __init__(self, ollama: OllamaClient | None = None) -> None:
        self.ollama = ollama

    def extract(
        self,
        query: str,
        *,
        available_files: list[str] | None = None,
        existing_filters: VectorFilters | None = None,
    ) -> SelfQueryResult:
        if self.ollama is None:
            raise OllamaUnavailableError(
                "Ollama client is required for 'self_query' retrieval."
            )

        files_hint = ", ".join(available_files or []) or "none"
        prompt = (
            "Extract structured retrieval filters and a clean semantic query from the "
            "engineering question below. Available document file names: "
            f"[{files_hint}].\n"
            "STRICT REQUIREMENT: Preserve exact model IDs, numeric values, and "
            "case-sensitive units (e.g. '10 MPa' vs '10 mPa') in cleaned_query.\n"
            "Respond ONLY with valid JSON matching:\n"
            '{"cleaned_query": "...", "file_name": string|null, '
            '"section": string|null, "page_range": [int, int]|null}\n\n'
            f"Question: {query}\n\nJSON:"
        )
        raw = self.ollama.generate(prompt)
        parsed = _parse_self_query_json(raw)

        cleaned = str(parsed.get("cleaned_query") or "").strip() or query
        cleaned = _preserve_exact_units(query, cleaned)

        file_name_raw = parsed.get("file_name")
        extracted_files: list[str] | None = None
        if isinstance(file_name_raw, str) and file_name_raw.strip():
            extracted_files = [file_name_raw.strip()]

        section_raw = parsed.get("section")
        extracted_section = (
            section_raw.strip()
            if isinstance(section_raw, str) and section_raw.strip()
            else None
        )

        page_range_raw = parsed.get("page_range")
        extracted_pages: list[int] | None = None
        if (
            isinstance(page_range_raw, list)
            and len(page_range_raw) == 2
            and all(isinstance(v, (int, float)) for v in page_range_raw)
        ):
            start_p, end_p = int(page_range_raw[0]), int(page_range_raw[1])
            if 1 <= start_p <= end_p:
                extracted_pages = [start_p, end_p]

        merged_filters = _merge_filters(
            existing_filters,
            file_names=extracted_files,
            section=extracted_section,
            page_range=extracted_pages,
        )
        return SelfQueryResult(
            original_query=query,
            cleaned_query=cleaned,
            filters=merged_filters,
            metadata={
                "cleaned_query": cleaned,
                "extracted_file_name": extracted_files[0] if extracted_files else None,
                "extracted_section": extracted_section,
                "extracted_page_range": extracted_pages,
            },
        )


def _parse_self_query_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return {}
    try:
        loaded = json.loads(match.group(0))
        return loaded if isinstance(loaded, dict) else {}
    except json.JSONDecodeError:
        return {}


def _merge_filters(
    existing: VectorFilters | None,
    *,
    file_names: list[str] | None,
    section: str | None,
    page_range: list[int] | None,
) -> VectorFilters | None:
    doc_ids = list(existing.doc_ids) if existing and existing.doc_ids else None
    merged_files = (
        list(existing.file_names)
        if existing and existing.file_names
        else file_names
    )
    merged_section = existing.section if existing and existing.section else section
    merged_pages = (
        list(existing.page_range)
        if existing and existing.page_range is not None
        else page_range
    )
    return normalize_filters(
        doc_ids=doc_ids,
        file_names=merged_files,
        section=merged_section,
        page_range=merged_pages,
    )
