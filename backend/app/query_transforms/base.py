from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

QueryTransformStrategy = Literal[
    "none",
    "rewrite",
    "multi_query",
    "hyde",
    "step_back",
    "decomposition",
    "routing",
]


@dataclass(frozen=True)
class TransformedQuery:
    """Structured output of a pre-retrieval query transformation."""

    original_query: str
    strategy: str
    queries: list[str]
    routed_mode: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_query": self.original_query,
            "strategy": self.strategy,
            "queries": list(self.queries),
            "routed_mode": self.routed_mode,
            "metadata": dict(self.metadata),
        }


class BaseQueryTransformer(ABC):
    """Abstract pre-retrieval query transformer interface."""

    strategy: str
    requires_ollama: bool = False

    @abstractmethod
    def transform(self, query: str, **params: Any) -> TransformedQuery:
        """Transform a user query before retrieval."""
