from pathlib import Path

import pytest

from app.config import get_ollama_timeout_seconds
from app.embeddings.ollama import OllamaClient, OllamaUnavailableError
from app.main import create_app


def test_app_uses_configured_ollama_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG_OLLAMA_TIMEOUT_SECONDS", "245")

    application = create_app(data_dir=tmp_path)

    assert application.state.ollama.timeout == 245


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "invalid"])
def test_ollama_timeout_configuration_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    monkeypatch.setenv("RAG_OLLAMA_TIMEOUT_SECONDS", value)

    with pytest.raises(ValueError, match="positive finite number"):
        get_ollama_timeout_seconds()


def test_ollama_client_reports_timeout_using_configured_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, float] = {}

    def timeout_request(request, timeout: float):
        observed["timeout"] = timeout
        raise TimeoutError("timed out")

    monkeypatch.setattr("app.embeddings.ollama.urlopen", timeout_request)
    client = OllamaClient(
        "http://localhost:11434",
        "nomic-embed-text",
        "qwen2.5:7b",
        timeout=245,
    )

    with pytest.raises(OllamaUnavailableError, match="timed out"):
        client.generate("test prompt")

    assert observed["timeout"] == 245
