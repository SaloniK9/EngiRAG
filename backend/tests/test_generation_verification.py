import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.domain import Chunk, SearchResult
from app.embeddings.ollama import OllamaUnavailableError
from app.generation import (
    GenerationFormatError,
    OllamaGenerator,
    VerifierUnavailableError,
    build_prompt_for_template,
    get_faithfulness_verifier,
    get_generator,
)
from app.main import create_app


def _make_search_result(
    *,
    chunk_id: str = "c1",
    doc_name: str = "valve_manual.txt",
    content: str = "Valve V-400 maximum operating pressure is 10 MPa at 120 C.",
) -> SearchResult:
    chunk = Chunk(
        id=chunk_id,
        document_id="doc1",
        document_name=doc_name,
        content=content,
        page_number=2,
        section_heading="Operating Limits",
    )
    return SearchResult(chunk=chunk, score=0.95, rank=1)


class ConfigurableFakeOllama:
    embedding_model = "nomic-embed-text"
    generation_model = "qwen2.5:7b"

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.structured_attempts = 0
        self.malformed_first_structured = False
        self.always_malformed_structured = False
        self.fail_on_generate = False
        self.fail_on_judge = False
        self.judge_payload: dict[str, object] = {
            "score": 0.92,
            "supported_claims": ["Maximum operating pressure is 10 MPa."],
            "unsupported_claims": [],
        }

    def health(self):
        return {
            "available": True,
            "models": ["nomic-embed-text", "qwen2.5:7b", "llama3.1:8b"],
            "error": None,
        }

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float | None = None,
        format: str | None = None,
        num_ctx: int | None = None,
    ) -> str:
        self.calls.append(
            {
                "prompt": prompt,
                "model": model,
                "temperature": temperature,
                "format": format,
                "num_ctx": num_ctx,
            }
        )
        if "Output only the short context." in prompt:
            return "Valve operating specification."

        if "strict engineering faithfulness judge" in prompt:
            if self.fail_on_judge:
                raise OllamaUnavailableError("Ollama judge connection dropped.")
            return json.dumps(self.judge_payload)

        if self.fail_on_generate:
            raise OllamaUnavailableError("Ollama generation service offline.")

        if format == "json" or "Output ONLY valid JSON matching" in prompt:
            self.structured_attempts += 1
            if self.always_malformed_structured:
                return "not valid json output"
            if self.malformed_first_structured and self.structured_attempts == 1:
                return "{broken_json:"
            return json.dumps(
                {
                    "answer": "Maximum pressure for Valve V-400 is 10 MPa [S1].",
                    "key_values": [
                        {
                            "label": "Maximum operating pressure",
                            "value": "10",
                            "unit": "MPa",
                            "citation": "S1",
                        }
                    ],
                    "citations": ["S1"],
                    "gaps": [],
                }
            )

        if "'Quotes:' section" in prompt:
            return (
                "Valve V-400 operates up to 10 MPa [S1].\n"
                "Quotes:\n"
                '- [S1] "Valve V-400 maximum operating pressure is 10 MPa at 120 C."'
            )

        return "The rated maximum pressure for Valve V-400 is 10 MPa [S1]."


def _upload_sample_doc(client: TestClient) -> str:
    resp = client.post(
        "/api/documents",
        files={
            "file": (
                "valve_manual.txt",
                b"Valve V-400 maximum operating pressure is 10 MPa at 120 C.",
                "text/plain",
            )
        },
        data={"chunking_strategy": "fixed", "chunk_size": "200", "chunk_overlap": "20"},
    )
    assert resp.status_code == 201
    return resp.json()["document"]["id"]


def test_prompt_templates_and_context_truncation() -> None:
    sources = [_make_search_result()]
    strict_prompt, truncated = build_prompt_for_template(
        "strict_grounded", "What is pressure?", sources
    )
    assert not truncated
    assert "10 MPa" in strict_prompt
    assert "distinguish 10 MPa vs 10 mPa" in strict_prompt

    quotes_prompt, _ = build_prompt_for_template(
        "citations_with_quotes", "What is pressure?", sources
    )
    assert "Quotes:" in quotes_prompt
    assert "case-sensitive" in quotes_prompt

    json_prompt, _ = build_prompt_for_template(
        "structured_json", "What is pressure?", sources
    )
    assert '"key_values"' in json_prompt
    assert "case-sensitive" in json_prompt

    long_source = _make_search_result(content="A" * 5000)
    _, was_truncated = build_prompt_for_template(
        "strict_grounded",
        "Check limit",
        [long_source],
        context_window_tokens=512,
    )
    assert was_truncated is True


def test_structured_json_repair_retry_and_failure() -> None:
    fake = ConfigurableFakeOllama()
    fake.malformed_first_structured = True
    gen = OllamaGenerator(fake, template_id="structured_json")
    result = gen.generate(
        "What is pressure?",
        [_make_search_result()],
        generation_model="llama3.1:8b",
        temperature=0.25,
        context_window_tokens=2048,
    )
    assert fake.structured_attempts == 2
    assert result.structured_data is not None
    assert result.structured_data["key_values"][0]["unit"] == "MPa"
    assert fake.calls[0]["model"] == "llama3.1:8b"
    assert fake.calls[0]["temperature"] == 0.25
    assert fake.calls[0]["num_ctx"] == 2048

    fake_bad = ConfigurableFakeOllama()
    fake_bad.always_malformed_structured = True
    gen_bad = get_generator("structured_json", ollama=fake_bad)
    with pytest.raises(GenerationFormatError):
        gen_bad.generate("What is pressure?", [_make_search_result()])


def test_citations_with_quotes_and_generation_options_endpoint(tmp_path: Path) -> None:
    fake = ConfigurableFakeOllama()
    client = TestClient(create_app(data_dir=tmp_path, ollama=fake))
    _upload_sample_doc(client)

    for path in ("/generation/options", "/api/generation/options"):
        opt_resp = client.get(path)
        assert opt_resp.status_code == 200
        payload = opt_resp.json()
        template_ids = [item["id"] for item in payload["prompt_templates"]]
        assert template_ids == [
            "strict_grounded",
            "citations_with_quotes",
            "structured_json",
        ]
        verifier_ids = [item["id"] for item in payload["faithfulness_verifiers"]]
        assert verifier_ids == ["none", "hhem", "llm_judge"]
        assert "llama3.1:8b" in payload["generation_models"]

    chat_resp = client.post(
        "/api/chat",
        json={
            "query": "What is the operating pressure of Valve V-400?",
            "retrieval_strategy": "bm25",
            "prompt_template": "citations_with_quotes",
            "generation_model": "llama3.1:8b",
            "temperature": 0.2,
            "context_window_tokens": 2048,
        },
    )
    assert chat_resp.status_code == 200
    body = chat_resp.json()
    assert body["models"]["generation"] == "llama3.1:8b"
    assert body["generation"]["prompt_template"] == "citations_with_quotes"
    assert body["generation"]["quotes"][0]["source_id"] == "S1"
    assert body["generation"]["quotes"][0]["verified_verbatim"] == "true"
    assert body["verification"]["verifier_used"] == "none"
    assert body["verification"]["faithfulness_score"] is None


def test_generation_and_verifier_validation_422(tmp_path: Path) -> None:
    client = TestClient(create_app(data_dir=tmp_path, ollama=ConfigurableFakeOllama()))
    _upload_sample_doc(client)

    bad_temp = client.post(
        "/api/chat",
        json={"query": "pressure", "retrieval_strategy": "bm25", "temperature": 1.5},
    )
    assert bad_temp.status_code == 422

    bad_ctx = client.post(
        "/api/chat",
        json={
            "query": "pressure",
            "retrieval_strategy": "bm25",
            "context_window_tokens": 128,
        },
    )
    assert bad_ctx.status_code == 422

    bad_thresh_with_none = client.post(
        "/api/chat",
        json={
            "query": "pressure",
            "retrieval_strategy": "bm25",
            "faithfulness_verifier": "none",
            "faithfulness_threshold": 0.7,
        },
    )
    assert bad_thresh_with_none.status_code == 422

    bad_thresh_range = client.post(
        "/api/chat",
        json={
            "query": "pressure",
            "retrieval_strategy": "bm25",
            "faithfulness_verifier": "hhem",
            "faithfulness_threshold": 1.2,
        },
    )
    assert bad_thresh_range.status_code == 422


def test_hhem_verifier_scoring_and_low_score_warning(tmp_path: Path) -> None:
    def fake_hhem_score(pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for _context, candidate in pairs:
            if "unsupported" in candidate.casefold() or "250 mpa" in candidate.casefold():
                scores.append(0.18)
            elif "10 MPa" in candidate:
                scores.append(0.91)
            else:
                scores.append(0.32)
        return scores

    class MultiSentenceOllama(ConfigurableFakeOllama):
        def generate(self, prompt: str, **kwargs) -> str:
            return (
                "Valve V-400 pressure is 10 MPa [S1]. "
                "This claim is unsupported at 250 mPa."
            )

    client = TestClient(
        create_app(
            data_dir=tmp_path,
            ollama=MultiSentenceOllama(),
            hhem_score_fn=fake_hhem_score,
        )
    )
    _upload_sample_doc(client)

    resp = client.post(
        "/api/chat",
        json={
            "query": "What is Valve V-400 pressure?",
            "retrieval_strategy": "bm25",
            "faithfulness_verifier": "hhem",
            "faithfulness_threshold": 0.5,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    verification = body["verification"]
    assert verification["verifier_used"] == "hhem"
    assert verification["is_grounded"] is False
    assert verification["faithfulness_score"] < 0.5
    assert "Potential hallucination detected" in verification["warning"]
    assert len(verification["flagged_claims"]) >= 1
    assert len(verification["sentence_scores"]) == 2
    assert len(body["sources"]) == 1


def test_llm_judge_verifier_and_unavailable_errors(tmp_path: Path) -> None:
    fake = ConfigurableFakeOllama()
    fake.judge_payload = {
        "score": 0.3,
        "supported_claims": ["Valve V-400 operates at 10 MPa."],
        "unsupported_claims": ["Burst pressure is 500 MPa."],
    }
    client = TestClient(create_app(data_dir=tmp_path, ollama=fake))
    _upload_sample_doc(client)

    low_judge = client.post(
        "/api/chat",
        json={
            "query": "Valve V-400 pressure?",
            "retrieval_strategy": "bm25",
            "prompt_template": "structured_json",
            "faithfulness_verifier": "llm_judge",
            "faithfulness_threshold": 0.6,
        },
    )
    assert low_judge.status_code == 200
    body = low_judge.json()
    assert body["generation"]["structured_data"]["key_values"][0]["unit"] == "MPa"
    assert body["verification"]["verifier_used"] == "llm_judge"
    assert body["verification"]["faithfulness_score"] == 0.3
    assert body["verification"]["is_grounded"] is False
    assert body["verification"]["flagged_claims"] == ["Burst pressure is 500 MPa."]
    assert len(body["sources"]) == 1

    # Explicit 503 when Ollama generation fails
    fake.fail_on_generate = True
    offline_gen = client.post(
        "/api/chat",
        json={"query": "Valve V-400 pressure?", "retrieval_strategy": "bm25"},
    )
    assert offline_gen.status_code == 503

    # Explicit 503 when LLM judge fails
    fake.fail_on_generate = False
    fake.fail_on_judge = True
    offline_judge = client.post(
        "/api/chat",
        json={
            "query": "Valve V-400 pressure?",
            "retrieval_strategy": "bm25",
            "faithfulness_verifier": "llm_judge",
            "faithfulness_threshold": 0.5,
        },
    )
    assert offline_judge.status_code == 503

    # Explicit 503 when HHEM cannot load
    def failing_loader(_model_id: str):
        raise RuntimeError("Missing HHEM weights offline")

    hhem_fail_client = TestClient(
        create_app(
            data_dir=tmp_path,
            ollama=ConfigurableFakeOllama(),
            hhem_model_loader=failing_loader,
        )
    )
    _upload_sample_doc(hhem_fail_client)
    failed_hhem = hhem_fail_client.post(
        "/api/chat",
        json={
            "query": "Valve V-400 pressure?",
            "retrieval_strategy": "bm25",
            "faithfulness_verifier": "hhem",
            "faithfulness_threshold": 0.5,
        },
    )
    assert failed_hhem.status_code == 503

    with pytest.raises(VerifierUnavailableError):
        verifier = get_faithfulness_verifier("hhem", hhem_model_loader=failing_loader)
        verifier.verify("context", "answer")
