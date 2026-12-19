from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.embeddings.ollama import OllamaClient
from app.generation.base import BaseGenerator, PromptTemplateId
from app.generation.gemini import GeminiClient
from app.generation.generator import GeminiGenerator, OllamaGenerator
from app.generation.verifier import (
    BaseFaithfulnessVerifier,
    DEFAULT_HHEM_MODEL_ID,
    HHEMFaithfulnessVerifier,
    LLMJudgeFaithfulnessVerifier,
    NoneFaithfulnessVerifier,
    VerifierId,
)

DEFAULT_PROMPT_TEMPLATE: PromptTemplateId = "strict_grounded"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_CONTEXT_WINDOW_TOKENS = 4096
DEFAULT_FAITHFULNESS_VERIFIER: VerifierId = "none"
DEFAULT_FAITHFULNESS_THRESHOLD = 0.5

PROMPT_TEMPLATE_SPECS: dict[str, dict[str, Any]] = {
    "strict_grounded": {
        "id": "strict_grounded",
        "label": "Strict Grounded",
        "description": "Answers strictly from retrieved context, preserving exact numbers/units and stating gaps explicitly.",
        "is_default": True,
    },
    "citations_with_quotes": {
        "id": "citations_with_quotes",
        "label": "Citations + Verbatim Quotes",
        "description": "Includes inline [S#] citations plus a list of verbatim excerpts from retrieved chunks.",
        "is_default": False,
    },
    "structured_json": {
        "id": "structured_json",
        "label": "Structured JSON",
        "description": "Returns schema-validated JSON containing answer, key_values (value/unit), citations, and gaps.",
        "is_default": False,
    },
}

VERIFIER_SPECS: dict[str, dict[str, Any]] = {
    "none": {
        "id": "none",
        "label": "None (skip check)",
        "description": "Skips post-generation verification for lowest latency.",
        "requires_ollama": False,
        "supports_threshold": False,
        "is_default": True,
    },
    "hhem": {
        "id": "hhem",
        "label": "HHEM-2.1-Open (Local)",
        "description": "Local Vectara hallucination evaluation model scoring context-answer consistency (0.0–1.0).",
        "requires_ollama": False,
        "supports_threshold": True,
        "model_id": DEFAULT_HHEM_MODEL_ID,
        "is_default": False,
    },
    "llm_judge": {
        "id": "llm_judge",
        "label": "LLM Judge (Ollama)",
        "description": "Uses Ollama to evaluate claim-by-claim support against retrieved evidence and flag unsupported claims.",
        "requires_ollama": True,
        "supports_threshold": True,
        "is_default": False,
    },
}


@dataclass(frozen=True)
class ResolvedGenerationConfig:
    prompt_template: PromptTemplateId
    generation_model: str
    temperature: float
    context_window_tokens: int
    faithfulness_verifier: VerifierId
    faithfulness_threshold: float | None


def list_generation_options(
    *,
    configured_generation_model: str = "qwen2.5:7b",
    available_ollama_models: list[str] | None = None,
) -> dict[str, Any]:
    candidate_models = [configured_generation_model]
    for model_name in available_ollama_models or []:
        if (
            isinstance(model_name, str)
            and model_name.strip()
            and model_name not in candidate_models
            and "embed" not in model_name.casefold()
        ):
            candidate_models.append(model_name)

    return {
        "prompt_templates": [dict(spec) for spec in PROMPT_TEMPLATE_SPECS.values()],
        "generation_models": candidate_models,
        "default_generation_model": configured_generation_model,
        "parameters": {
            "temperature": {
                "min": 0.0,
                "max": 1.0,
                "step": 0.05,
                "default": DEFAULT_TEMPERATURE,
            },
            "context_window_tokens": {
                "min": 512,
                "max": 32768,
                "step": 256,
                "default": DEFAULT_CONTEXT_WINDOW_TOKENS,
            },
            "faithfulness_threshold": {
                "min": 0.0,
                "max": 1.0,
                "step": 0.05,
                "default": DEFAULT_FAITHFULNESS_THRESHOLD,
            },
        },
        "faithfulness_verifiers": [dict(spec) for spec in VERIFIER_SPECS.values()],
    }


def resolve_generation_config(
    *,
    default_generation_model: str,
    prompt_template: str | None = None,
    generation_model: str | None = None,
    temperature: float | None = None,
    context_window_tokens: int | None = None,
    faithfulness_verifier: str | None = None,
    faithfulness_threshold: float | None = None,
) -> ResolvedGenerationConfig:
    resolved_template = (prompt_template or DEFAULT_PROMPT_TEMPLATE).strip()
    if resolved_template not in PROMPT_TEMPLATE_SPECS:
        available = ", ".join(PROMPT_TEMPLATE_SPECS)
        raise ValueError(
            f"Unsupported prompt_template '{prompt_template}'. Choose from: {available}."
        )

    if generation_model is not None:
        resolved_model = generation_model.strip()
        if not resolved_model:
            raise ValueError("generation_model cannot be blank.")
    else:
        resolved_model = default_generation_model

    resolved_temp = DEFAULT_TEMPERATURE if temperature is None else float(temperature)
    if isinstance(temperature, bool) or not 0.0 <= resolved_temp <= 1.0:
        raise ValueError("temperature must be between 0.0 and 1.0.")

    resolved_ctx = (
        DEFAULT_CONTEXT_WINDOW_TOKENS
        if context_window_tokens is None
        else context_window_tokens
    )
    if isinstance(resolved_ctx, bool) or not isinstance(resolved_ctx, int):
        raise ValueError("context_window_tokens must be an integer.")
    if resolved_ctx < 512 or resolved_ctx > 32768:
        raise ValueError("context_window_tokens must be between 512 and 32768.")

    resolved_verifier = (
        faithfulness_verifier or DEFAULT_FAITHFULNESS_VERIFIER
    ).strip()
    if resolved_verifier not in VERIFIER_SPECS:
        available_v = ", ".join(VERIFIER_SPECS)
        raise ValueError(
            f"Unsupported faithfulness_verifier '{faithfulness_verifier}'. "
            f"Choose from: {available_v}."
        )

    resolved_threshold: float | None = None
    if resolved_verifier == "none":
        if faithfulness_threshold is not None:
            raise ValueError(
                "faithfulness_threshold cannot be specified when faithfulness_verifier is 'none'."
            )
    else:
        resolved_threshold = (
            DEFAULT_FAITHFULNESS_THRESHOLD
            if faithfulness_threshold is None
            else float(faithfulness_threshold)
        )
        if isinstance(faithfulness_threshold, bool) or not 0.0 <= resolved_threshold <= 1.0:
            raise ValueError("faithfulness_threshold must be between 0.0 and 1.0.")

    return ResolvedGenerationConfig(
        prompt_template=resolved_template,  # type: ignore[arg-type]
        generation_model=resolved_model,
        temperature=resolved_temp,
        context_window_tokens=resolved_ctx,
        faithfulness_verifier=resolved_verifier,  # type: ignore[arg-type]
        faithfulness_threshold=resolved_threshold,
    )


def get_generator(
    prompt_template: str | None = None,
    *,
    provider: str = "ollama",
    ollama: OllamaClient | None = None,
    gemini: GeminiClient | None = None,
) -> BaseGenerator:
    resolved_template = (prompt_template or DEFAULT_PROMPT_TEMPLATE).strip()
    if resolved_template not in PROMPT_TEMPLATE_SPECS:
        available = ", ".join(PROMPT_TEMPLATE_SPECS)
        raise ValueError(
            f"Unsupported prompt_template '{prompt_template}'. Choose from: {available}."
        )
    if provider == "ollama":
        return OllamaGenerator(ollama, template_id=resolved_template)
    if provider == "gemini":
        return GeminiGenerator(gemini, template_id=resolved_template)
    raise ValueError("Unsupported generation provider. Choose from: ollama, gemini.")


def get_faithfulness_verifier(
    verifier_id: str | None = None,
    *,
    ollama: OllamaClient | None = None,
    generation_model: str | None = None,
    hhem_model_loader: Callable[[str], Any] | None = None,
    hhem_score_fn: Callable[[list[tuple[str, str]]], list[float]] | None = None,
) -> BaseFaithfulnessVerifier:
    resolved = (verifier_id or DEFAULT_FAITHFULNESS_VERIFIER).strip()
    if resolved == "none":
        return NoneFaithfulnessVerifier()
    if resolved == "hhem":
        return HHEMFaithfulnessVerifier(
            model_loader=hhem_model_loader,
            score_fn=hhem_score_fn,
        )
    if resolved == "llm_judge":
        return LLMJudgeFaithfulnessVerifier(
            ollama,
            generation_model=generation_model,
        )
    available = ", ".join(VERIFIER_SPECS)
    raise ValueError(
        f"Unsupported faithfulness_verifier '{verifier_id}'. Choose from: {available}."
    )
