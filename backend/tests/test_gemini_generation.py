import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.generation import (
    GeminiClient,
    GeminiUnavailableError,
    get_generator,
)
from app.main import create_app


class FakeInteractions:
    def __init__(self, output_text: str) -> None:
        self.output_text = output_text
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(output_text=self.output_text)


class FakeGeminiOllama:
    embedding_model = "nomic-embed-text"
    generation_model = "qwen2.5:7b"

    def health(self) -> dict[str, object]:
        return {"available": True, "models": ["nomic-embed-text"], "error": None}

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


def test_gemini_client_uses_interactions_api_without_exposing_key() -> None:
    interactions = FakeInteractions("Grounded response [S1].")
    client = GeminiClient(
        "gemini-helium",
        api_key="local-test-key",
        sdk_client=SimpleNamespace(interactions=interactions),
    )

    answer = client.generate(
        "Test prompt",
        temperature=0.25,
        json_mode=True,
    )

    assert answer == "Grounded response [S1]."
    assert interactions.calls == [
        {
            "model": "gemini-helium",
            "input": "Test prompt",
            "generation_config": {
                "temperature": 0.25,
                "max_output_tokens": 512,
                "thinking_level": "low",
            },
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
            },
        }
    ]
    assert "local-test-key" not in repr(interactions.calls)


def test_gemini_provider_validates_structured_output() -> None:
    interactions = FakeInteractions(
        json.dumps(
            {
                "answer": "The pressure is 10 MPa [S1].",
                "key_values": [],
                "citations": ["S1"],
                "gaps": [],
            }
        )
    )
    client = GeminiClient(
        "gemini-helium",
        api_key="local-test-key",
        sdk_client=SimpleNamespace(interactions=interactions),
    )
    generator = get_generator(
        "structured_json",
        provider="gemini",
        gemini=client,
    )

    result = generator.generate("What is the pressure?", [])

    assert result.answer == "The pressure is 10 MPa [S1]."
    assert result.structured_data is not None
    assert interactions.calls[0]["response_format"] == {
        "type": "text",
        "mime_type": "application/json",
    }


def test_gemini_provider_returns_answer_through_chat_api(tmp_path: Path) -> None:
    interactions = FakeInteractions("The rated pressure is 10 MPa [S1].")
    gemini = GeminiClient(
        "gemini-helium",
        api_key="local-test-key",
        sdk_client=SimpleNamespace(interactions=interactions),
    )
    client = TestClient(
        create_app(
            data_dir=tmp_path,
            ollama=FakeGeminiOllama(),
            generation_provider="gemini",
            gemini=gemini,
        )
    )
    upload = client.post(
        "/api/documents",
        files={
            "file": (
                "pressure.txt",
                b"Rated pressure is 10 MPa.",
                "text/plain",
            )
        },
        data={"chunking_strategy": "fixed"},
    )
    assert upload.status_code == 201

    response = client.post(
        "/api/chat",
        json={"query": "What is the rated pressure?", "retrieval_strategy": "bm25"},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "The rated pressure is 10 MPa [S1]."
    assert response.json()["models"]["generation"] == "gemini-helium"


def test_gemini_requires_a_locally_configured_key() -> None:
    client = GeminiClient("gemini-helium", api_key="")

    with pytest.raises(GeminiUnavailableError, match="GEMINI_API_KEY"):
        client.generate("Test prompt")
