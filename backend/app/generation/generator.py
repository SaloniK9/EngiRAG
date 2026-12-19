import json
import re
from typing import Any

import tiktoken

from app.domain import SearchResult
from app.generation.gemini import GeminiClient, GeminiUnavailableError
from app.embeddings.ollama import OllamaClient, OllamaUnavailableError
from app.generation.base import (
    BaseGenerator,
    GeneratedAnswer,
    GenerationFormatError,
    StructuredGenerationPayload,
)

_ENCODING = tiktoken.get_encoding("cl100k_base")
_QUOTE_LINE_PATTERN = re.compile(
    r'^\s*(?:[-*•]\s*)?\[(S\d+)\]\s*["“]?(.+?)["”]?\s*$'
)
_INLINE_QUOTE_PATTERN = re.compile(r'\[(S\d+)\][^"\n]*"([^"\n]{8,})"')


def _token_len(text: str) -> int:
    return len(_ENCODING.encode(text))


def _decode_prefix(text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    tokens = _ENCODING.encode(text)
    if len(tokens) <= max_tokens:
        return text
    return _ENCODING.decode(tokens[:max_tokens]).rstrip() + "..."


def format_evidence_blocks(
    sources: list[SearchResult],
    *,
    max_evidence_tokens: int | None = None,
) -> tuple[str, bool]:
    """Format [S#] evidence blocks, safely truncating to fit context_window_tokens."""
    if not sources:
        return "No evidence was retrieved.", False

    blocks = [
        (
            f"[S{index}] {result.chunk.document_name} "
            f"({result.chunk.source_location or 'location unavailable'}"
            f"{', ' + result.chunk.section_heading if result.chunk.section_heading else ''})\n"
            f"{result.chunk.content}"
        )
        for index, result in enumerate(sources, start=1)
    ]
    joined = "\n\n".join(blocks)
    if max_evidence_tokens is None or _token_len(joined) <= max_evidence_tokens:
        return joined, False

    truncated_blocks: list[str] = []
    used = 0
    for block in blocks:
        block_tokens = _token_len(block)
        if used + block_tokens <= max_evidence_tokens:
            truncated_blocks.append(block)
            used += block_tokens + 2
        else:
            remaining = max_evidence_tokens - used
            if remaining >= 40:
                truncated_blocks.append(_decode_prefix(block, remaining))
            break
    if not truncated_blocks:
        truncated_blocks.append(_decode_prefix(blocks[0], max(40, max_evidence_tokens)))
    return "\n\n".join(truncated_blocks), True


def build_prompt_for_template(
    template_id: str,
    query: str,
    sources: list[SearchResult],
    *,
    context_window_tokens: int = 4096,
) -> tuple[str, bool]:
    """Render prompt text for the selected template and enforce token budget."""
    reserved_overhead = 320 + _token_len(query)
    evidence_budget = max(128, context_window_tokens - reserved_overhead)
    evidence, was_truncated = format_evidence_blocks(
        sources, max_evidence_tokens=evidence_budget
    )

    if template_id == "strict_grounded":
        prompt = (
            "You are an assistant answering engineering questions. Use only the evidence "
            "provided below. Preserve numerical values, units, signs, symbols, and decimal "
            "precision exactly as written (for example, distinguish 10 MPa vs 10 mPa). "
            "Do not infer missing specifications. Cite supporting evidence using its [S#] label. "
            "If the evidence does not answer the question, state that the available documents "
            "are insufficient.\n\n"
            f"Evidence:\n{evidence}\n\nQuestion: {query}\n\nAnswer:"
        )
        return prompt, was_truncated

    if template_id == "citations_with_quotes":
        prompt = (
            "You are an engineering documentation assistant. Answer the question using ONLY "
            "the evidence below, preserving exact numbers, signs, and case-sensitive units "
            "(e.g., 10 MPa vs 10 mPa). Include inline [S#] citations in your answer. "
            "After the answer, include a 'Quotes:' section listing 1 to 4 verbatim excerpts "
            "copied word-for-word from the retrieved chunks, each formatted as:\n"
            '- [S#] "verbatim excerpt"\n'
            "If the evidence is insufficient, state so clearly.\n\n"
            f"Evidence:\n{evidence}\n\nQuestion: {query}\n\nAnswer:"
        )
        return prompt, was_truncated

    if template_id == "structured_json":
        prompt = (
            "You are an engineering documentation assistant. Answer strictly from the evidence "
            "below, preserving exact numeric values, signs, and case-sensitive units "
            "(e.g., 10 MPa vs 10 mPa). If the manuals lack information, record it in gaps.\n"
            "Respond ONLY with valid JSON matching this exact schema:\n"
            "{\n"
            '  "answer": "concise grounded answer with [S#] citations",\n'
            '  "key_values": [{"label": "parameter name", "value": "exact number/text", "unit": "exact unit or null", "citation": "S1"}],\n'
            '  "citations": ["S1"],\n'
            '  "gaps": ["any missing specification or empty list"]\n'
            "}\n\n"
            f"Evidence:\n{evidence}\n\nQuestion: {query}\n\nJSON:"
        )
        return prompt, was_truncated

    raise ValueError(
        f"Unsupported prompt_template '{template_id}'. "
        "Choose from: strict_grounded, citations_with_quotes, structured_json."
    )


def _call_ollama_generate(
    client: OllamaClient,
    prompt: str,
    *,
    model: str | None,
    temperature: float,
    num_ctx: int,
    json_mode: bool = False,
) -> str:
    kwargs: dict[str, Any] = {
        "temperature": temperature,
        "num_ctx": num_ctx,
    }
    if model is not None:
        kwargs["model"] = model
    if json_mode:
        kwargs["format"] = "json"
    try:
        return client.generate(prompt, **kwargs)
    except TypeError:
        # Preserve compatibility with minimal Phase 1 test doubles defining generate(prompt).
        return client.generate(prompt)


def _parse_quotes(raw_answer: str, sources: list[SearchResult]) -> list[dict[str, str]]:
    quotes: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    source_texts = {
        f"S{idx}": result.chunk.content for idx, result in enumerate(sources, start=1)
    }

    for line in raw_answer.splitlines():
        match = _QUOTE_LINE_PATTERN.match(line)
        if match:
            sid, quote_text = match.group(1), match.group(2).strip()
            if quote_text and (sid, quote_text) not in seen:
                seen.add((sid, quote_text))
                quotes.append(
                    {
                        "source_id": sid,
                        "quote": quote_text,
                        "verified_verbatim": str(
                            quote_text in source_texts.get(sid, "")
                        ).lower(),
                    }
                )

    if not quotes:
        for match in _INLINE_QUOTE_PATTERN.finditer(raw_answer):
            sid, quote_text = match.group(1), match.group(2).strip()
            if quote_text and (sid, quote_text) not in seen:
                seen.add((sid, quote_text))
                quotes.append(
                    {
                        "source_id": sid,
                        "quote": quote_text,
                        "verified_verbatim": str(
                            quote_text in source_texts.get(sid, "")
                        ).lower(),
                    }
                )
    return quotes


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    return match.group(0) if match else text


def parse_structured_json_output(raw: str) -> StructuredGenerationPayload:
    candidate = _strip_json_fences(raw)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as error:
        raise GenerationFormatError(
            f"structured_json output was not valid JSON: {error}"
        ) from error
    try:
        return StructuredGenerationPayload.model_validate(data)
    except Exception as error:
        raise GenerationFormatError(
            f"structured_json output failed schema validation: {error}"
        ) from error


class OllamaGenerator(BaseGenerator):
    """Ollama-backed generator supporting strict_grounded, citations_with_quotes, and structured_json."""

    def __init__(
        self,
        ollama: OllamaClient | None,
        *,
        template_id: str = "strict_grounded",
    ) -> None:
        if ollama is None:
            raise OllamaUnavailableError("Ollama client is required for generation.")
        self.ollama = ollama
        self.template_id = template_id

    def generate(
        self,
        query: str,
        sources: list[SearchResult],
        *,
        generation_model: str | None = None,
        temperature: float = 0.1,
        context_window_tokens: int = 4096,
    ) -> GeneratedAnswer:
        effective_model = (
            generation_model.strip()
            if isinstance(generation_model, str) and generation_model.strip()
            else getattr(self.ollama, "generation_model", "qwen2.5:7b")
        )
        prompt, was_truncated = build_prompt_for_template(
            self.template_id,
            query,
            sources,
            context_window_tokens=context_window_tokens,
        )

        if self.template_id != "structured_json":
            raw = _call_ollama_generate(
                self.ollama,
                prompt,
                model=effective_model,
                temperature=temperature,
                num_ctx=context_window_tokens,
                json_mode=False,
            )
            quotes = (
                _parse_quotes(raw, sources)
                if self.template_id == "citations_with_quotes"
                else []
            )
            return GeneratedAnswer(
                answer=raw,
                prompt_template=self.template_id,
                generation_model=effective_model,
                temperature=temperature,
                context_window_tokens=context_window_tokens,
                structured_data=None,
                quotes=quotes,
                truncated_context=was_truncated,
            )

        raw = _call_ollama_generate(
            self.ollama,
            prompt,
            model=effective_model,
            temperature=temperature,
            num_ctx=context_window_tokens,
            json_mode=True,
        )
        try:
            payload = parse_structured_json_output(raw)
        except GenerationFormatError:
            repair_prompt = (
                f"{prompt}\n\n"
                "Your previous response was malformed. Output ONLY valid JSON matching "
                '{"answer": str, "key_values": [{"label": str, "value": str, '
                '"unit": str|null, "citation": str|null}], "citations": [str], "gaps": [str]}.'
            )
            repaired_raw = _call_ollama_generate(
                self.ollama,
                repair_prompt,
                model=effective_model,
                temperature=0.0,
                num_ctx=context_window_tokens,
                json_mode=True,
            )
            payload = parse_structured_json_output(repaired_raw)

        return GeneratedAnswer(
            answer=payload.answer,
            prompt_template=self.template_id,
            generation_model=effective_model,
            temperature=temperature,
            context_window_tokens=context_window_tokens,
            structured_data=payload.model_dump(),
            quotes=[],
            truncated_context=was_truncated,
        )


class GeminiGenerator(BaseGenerator):
    """Gemini-backed generator using the shared grounded prompt templates."""

    def __init__(
        self,
        gemini: GeminiClient | None,
        *,
        template_id: str = "strict_grounded",
    ) -> None:
        if gemini is None:
            raise GeminiUnavailableError("Gemini client is required for generation.")
        self.gemini = gemini
        self.template_id = template_id

    def generate(
        self,
        query: str,
        sources: list[SearchResult],
        *,
        generation_model: str | None = None,
        temperature: float = 0.1,
        context_window_tokens: int = 4096,
    ) -> GeneratedAnswer:
        effective_model = (
            generation_model.strip()
            if isinstance(generation_model, str) and generation_model.strip()
            else self.gemini.model
        )
        prompt, was_truncated = build_prompt_for_template(
            self.template_id,
            query,
            sources,
            context_window_tokens=context_window_tokens,
        )

        raw = self.gemini.generate(
            prompt,
            model=effective_model,
            temperature=temperature,
            json_mode=self.template_id == "structured_json",
        )
        if self.template_id != "structured_json":
            quotes = (
                _parse_quotes(raw, sources)
                if self.template_id == "citations_with_quotes"
                else []
            )
            return GeneratedAnswer(
                answer=raw,
                prompt_template=self.template_id,
                generation_model=effective_model,
                temperature=temperature,
                context_window_tokens=context_window_tokens,
                structured_data=None,
                quotes=quotes,
                truncated_context=was_truncated,
            )

        try:
            payload = parse_structured_json_output(raw)
        except GenerationFormatError:
            repair_prompt = (
                f"{prompt}\n\n"
                "Your previous response was malformed. Output ONLY valid JSON matching "
                '{"answer": str, "key_values": [{"label": str, "value": str, '
                '"unit": str|null, "citation": str|null}], "citations": [str], "gaps": [str]}.'
            )
            repaired_raw = self.gemini.generate(
                repair_prompt,
                model=effective_model,
                temperature=0.0,
                json_mode=True,
            )
            payload = parse_structured_json_output(repaired_raw)

        return GeneratedAnswer(
            answer=payload.answer,
            prompt_template=self.template_id,
            generation_model=effective_model,
            temperature=temperature,
            context_window_tokens=context_window_tokens,
            structured_data=payload.model_dump(),
            quotes=[],
            truncated_context=was_truncated,
        )
