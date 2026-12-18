from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.domain import SearchResult

PromptTemplateId = Literal[
    "strict_grounded",
    "citations_with_quotes",
    "structured_json",
]


class GenerationFormatError(RuntimeError):
    """Raised when structured generation output fails schema validation."""


class StructuredKeyValue(BaseModel):
    label: str = Field(min_length=1)
    value: str
    unit: str | None = None
    citation: str | None = None


class StructuredGenerationPayload(BaseModel):
    answer: str = Field(min_length=1)
    key_values: list[StructuredKeyValue] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class GeneratedAnswer:
    """Structured output returned by a BaseGenerator implementation."""

    answer: str
    prompt_template: str
    generation_model: str
    temperature: float
    context_window_tokens: int
    structured_data: dict[str, Any] | None = None
    quotes: list[dict[str, str]] = field(default_factory=list)
    truncated_context: bool = False


class BaseGenerator(ABC):
    """Abstract swappable answer generator interface."""

    template_id: str

    @abstractmethod
    def generate(
        self,
        query: str,
        sources: list[SearchResult],
        *,
        generation_model: str | None = None,
        temperature: float = 0.1,
        context_window_tokens: int = 4096,
    ) -> GeneratedAnswer:
        """Generate a grounded engineering answer from retrieved SearchResults."""
