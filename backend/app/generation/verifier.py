from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
import json
import re
import time
from typing import Any, Literal

from app.embeddings.ollama import OllamaClient, OllamaUnavailableError
from app.generation.generator import _call_ollama_generate

VerifierId = Literal["none", "hhem", "llm_judge"]
DEFAULT_HHEM_MODEL_ID = "vectara/hallucination_evaluation_model"
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+|\n+")
_HHEM_CACHE: dict[str, Any] = {}


class VerifierUnavailableError(RuntimeError):
    """Raised when a faithfulness verifier cannot load or execute."""


@dataclass(frozen=True)
class VerificationResult:
    faithfulness_score: float | None
    is_grounded: bool | None
    verifier_used: str
    faithfulness_threshold: float | None = None
    flagged_claims: list[str] = field(default_factory=list)
    sentence_scores: list[dict[str, Any]] = field(default_factory=list)
    warning: str | None = None
    verification_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "faithfulness_score": self.faithfulness_score,
            "is_grounded": self.is_grounded,
            "verifier_used": self.verifier_used,
            "faithfulness_threshold": self.faithfulness_threshold,
            "flagged_claims": list(self.flagged_claims),
            "sentence_scores": list(self.sentence_scores),
            "warning": self.warning,
            "verification_latency_ms": round(self.verification_latency_ms, 2),
        }


class BaseFaithfulnessVerifier(ABC):
    """Abstract post-generation hallucination and faithfulness verifier."""

    verifier_id: str

    @abstractmethod
    def verify(
        self,
        context: str,
        answer: str,
        *,
        threshold: float = 0.5,
    ) -> VerificationResult:
        """Score consistency between retrieved context and generated answer."""


def _split_sentences(text: str) -> list[str]:
    return [
        part.strip()
        for part in _SENTENCE_SPLIT_PATTERN.split(text.strip())
        if part.strip()
    ]


class NoneFaithfulnessVerifier(BaseFaithfulnessVerifier):
    """No-op verifier returning immediately for minimal latency."""

    verifier_id = "none"

    def verify(
        self,
        context: str,
        answer: str,
        *,
        threshold: float = 0.5,
    ) -> VerificationResult:
        _ = context, answer, threshold
        return VerificationResult(
            faithfulness_score=None,
            is_grounded=None,
            verifier_used=self.verifier_id,
            faithfulness_threshold=None,
            flagged_claims=[],
            sentence_scores=[],
            warning=None,
            verification_latency_ms=0.0,
        )


class HHEMFaithfulnessVerifier(BaseFaithfulnessVerifier):
    """Local Vectara HHEM-2.1-Open consistency verifier via transformers."""

    verifier_id = "hhem"

    def __init__(
        self,
        model_id: str = DEFAULT_HHEM_MODEL_ID,
        *,
        model_loader: Callable[[str], Any] | None = None,
        score_fn: Callable[[list[tuple[str, str]]], list[float]] | None = None,
    ) -> None:
        self.model_id = model_id
        self._model_loader = model_loader
        self._score_fn = score_fn

    def _get_model(self) -> Any:
        if self._model_loader is not None:
            try:
                return self._model_loader(self.model_id)
            except VerifierUnavailableError:
                raise
            except Exception as error:
                raise VerifierUnavailableError(
                    f"Could not load HHEM verifier '{self.model_id}': {error}"
                ) from error

        if self.model_id in _HHEM_CACHE:
            return _HHEM_CACHE[self.model_id]

        try:
            from transformers import AutoModelForSequenceClassification
        except ImportError as error:
            raise VerifierUnavailableError(
                f"HHEM verifier '{self.model_id}' requires 'transformers' and 'torch'. "
                "Install both packages to enable local HHEM verification."
            ) from error

        try:
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_id,
                trust_remote_code=True,
            )
            if hasattr(model, "eval"):
                model.eval()
        except Exception as error:
            raise VerifierUnavailableError(
                f"Failed to load HHEM verifier '{self.model_id}': {error}"
            ) from error

        _HHEM_CACHE[self.model_id] = model
        return model

    def _predict_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        if self._score_fn is not None:
            try:
                raw = self._score_fn(pairs)
            except VerifierUnavailableError:
                raise
            except Exception as error:
                raise VerifierUnavailableError(
                    f"HHEM verification scoring failed: {error}"
                ) from error
        else:
            model = self._get_model()
            try:
                raw = model.predict(pairs)
            except Exception as error:
                raise VerifierUnavailableError(
                    f"HHEM model prediction failed: {error}"
                ) from error

        scores = raw.tolist() if hasattr(raw, "tolist") else list(raw)
        if len(scores) != len(pairs):
            raise VerifierUnavailableError(
                f"HHEM verifier returned {len(scores)} scores for {len(pairs)} pairs."
            )
        return [max(0.0, min(1.0, float(val))) for val in scores]

    def verify(
        self,
        context: str,
        answer: str,
        *,
        threshold: float = 0.5,
    ) -> VerificationResult:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("faithfulness_threshold must be between 0.0 and 1.0.")
        started = time.perf_counter()

        sentences = _split_sentences(answer)
        pairs: list[tuple[str, str]] = [(context, answer)]
        for sentence in sentences:
            if sentence != answer.strip():
                pairs.append((context, sentence))

        scores = self._predict_pairs(pairs)
        overall_score = round(scores[0], 4)

        sentence_scores: list[dict[str, Any]] = []
        flagged_claims: list[str] = []
        if len(sentences) == 1 and len(scores) == 1:
            sentence_scores.append(
                {
                    "sentence": sentences[0],
                    "score": overall_score,
                    "supported": overall_score >= threshold,
                }
            )
            if overall_score < threshold:
                flagged_claims.append(sentences[0])
        else:
            for sentence, sent_score in zip(sentences, scores[1:]):
                rounded = round(sent_score, 4)
                supported = rounded >= threshold
                sentence_scores.append(
                    {
                        "sentence": sentence,
                        "score": rounded,
                        "supported": supported,
                    }
                )
                if not supported:
                    flagged_claims.append(sentence)

        is_grounded = overall_score >= threshold
        if not is_grounded and not flagged_claims and answer.strip():
            flagged_claims.append(answer.strip())

        warning = (
            None
            if is_grounded
            else (
                f"Potential hallucination detected (HHEM score {overall_score:.2f} "
                f"< threshold {threshold:.2f}). Verify claims against retrieved sources."
            )
        )
        latency_ms = (time.perf_counter() - started) * 1000
        return VerificationResult(
            faithfulness_score=overall_score,
            is_grounded=is_grounded,
            verifier_used=self.verifier_id,
            faithfulness_threshold=threshold,
            flagged_claims=flagged_claims,
            sentence_scores=sentence_scores,
            warning=warning,
            verification_latency_ms=latency_ms,
        )


class LLMJudgeFaithfulnessVerifier(BaseFaithfulnessVerifier):
    """Ollama LLM-as-a-Judge verifier checking each claim against retrieved context."""

    verifier_id = "llm_judge"

    def __init__(
        self,
        ollama: OllamaClient | None,
        *,
        generation_model: str | None = None,
    ) -> None:
        if ollama is None:
            raise OllamaUnavailableError(
                "Ollama client is required for 'llm_judge' faithfulness verification."
            )
        self.ollama = ollama
        self.generation_model = generation_model

    def verify(
        self,
        context: str,
        answer: str,
        *,
        threshold: float = 0.5,
    ) -> VerificationResult:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("faithfulness_threshold must be between 0.0 and 1.0.")
        started = time.perf_counter()
        prompt = (
            "You are a strict engineering faithfulness judge. Compare the Generated Answer "
            "against the Retrieved Context. Check every numeric value, unit (case-sensitive, "
            "e.g. 10 MPa vs 10 mPa), model ID, and technical claim.\n"
            "Respond ONLY with valid JSON matching:\n"
            '{"score": 0.0_to_1.0, "supported_claims": ["..."], "unsupported_claims": ["..."]}\n\n'
            f"Retrieved Context:\n{context}\n\n"
            f"Generated Answer:\n{answer}\n\nJSON:"
        )
        raw = _call_ollama_generate(
            self.ollama,
            prompt,
            model=self.generation_model,
            temperature=0.0,
            num_ctx=4096,
            json_mode=True,
        )
        score, flagged_claims, sentence_scores = _parse_llm_judge_output(
            raw, threshold=threshold
        )
        is_grounded = score >= threshold
        if not is_grounded and not flagged_claims and answer.strip():
            flagged_claims.append(answer.strip())

        warning = (
            None
            if is_grounded
            else (
                f"Low faithfulness score ({score:.2f} < threshold {threshold:.2f}). "
                "Review flagged claims against retrieved sources."
            )
        )
        latency_ms = (time.perf_counter() - started) * 1000
        return VerificationResult(
            faithfulness_score=round(score, 4),
            is_grounded=is_grounded,
            verifier_used=self.verifier_id,
            faithfulness_threshold=threshold,
            flagged_claims=flagged_claims,
            sentence_scores=sentence_scores,
            warning=warning,
            verification_latency_ms=latency_ms,
        )


def _parse_llm_judge_output(
    raw: str,
    *,
    threshold: float,
) -> tuple[float, list[str], list[dict[str, Any]]]:
    match = re.search(r"\{.*\}", raw.strip(), flags=re.DOTALL)
    if not match:
        raise VerifierUnavailableError(
            "LLM faithfulness judge did not return valid JSON."
        )
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError as error:
        raise VerifierUnavailableError(
            f"LLM faithfulness judge returned invalid JSON: {error}"
        ) from error
    if not isinstance(payload, dict) or "score" not in payload:
        raise VerifierUnavailableError(
            "LLM faithfulness judge JSON is missing 'score'."
        )
    try:
        score = max(0.0, min(1.0, float(payload["score"])))
    except (TypeError, ValueError) as error:
        raise VerifierUnavailableError(
            f"LLM faithfulness judge returned invalid score: {error}"
        ) from error

    unsupported = [
        str(item).strip()
        for item in (payload.get("unsupported_claims") or [])
        if str(item).strip()
    ]
    supported = [
        str(item).strip()
        for item in (payload.get("supported_claims") or [])
        if str(item).strip()
    ]
    sentence_scores: list[dict[str, Any]] = [
        {"sentence": claim, "score": 1.0, "supported": True}
        for claim in supported
    ] + [
        {"sentence": claim, "score": min(0.25, max(0.0, threshold - 0.1)), "supported": False}
        for claim in unsupported
    ]
    return score, unsupported, sentence_scores
