from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.embeddings.ollama import OllamaUnavailableError
from app.main import create_app
from app.query_transforms import (
    get_query_transformer,
    list_query_transform_strategies,
)


class _TransformFakeOllama:
    embedding_model = "nomic-embed-text"
    generation_model = "qwen2.5:7b"

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.embed_inputs: list[list[str]] = []

    def health(self):
        return {"available": True, "models": ["nomic-embed-text", "qwen2.5:7b"], "error": None}

    def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        _ = model
        self.embed_inputs.append(list(texts))
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.casefold()
            if "10 mpa" in lower or "pressure" in lower or "valve" in lower or "hydraulic" in lower:
                vectors.append([1.0, 0.0, 0.0])
            elif "voltage" in lower or "24 v" in lower or "electrical" in lower:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if "Rewritten query:" in prompt:
            if "10 mPa" in prompt:
                # Deliberately alter case to verify case-sensitive unit preservation guard
                return "Maximum leakage tolerance specification 10 MPA for seal assembly"
            return "Hydraulic valve maximum burst pressure 10 MPa specification"
        if "distinct search-query paraphrases" in prompt:
            return (
                "1. Maximum pressure rating 10 MPa for valve\n"
                "2. Valve burst pressure limit 10 MPa\n"
                "3. Hydraulic pressure threshold 10 MPa\n"
                "4. Operating pressure spec 10 MPa"
            )
        if "Technical passage:" in prompt:
            return (
                "Section 3.1 states the hydraulic manifold rated burst pressure is 10 MPa "
                "and seal leakage tolerance is 10 mPa."
            )
        if "Step-back question:" in prompt:
            return "What are the overall hydraulic operating limits and safety ratings of the valve?"
        if "Sub-questions:" in prompt:
            return (
                "1. What is the maximum valve pressure 10 MPa?\n"
                "2. What is the supply voltage 24 V DC?\n"
                "3. What is the operating temperature range?"
            )
        if 'Respond with JSON: {"mode":' in prompt:
            if "L293D" in prompt or "10 MPa" in prompt:
                return '{"mode": "bm25", "reason": "Exact part/spec lookup"}'
            if "compare" in prompt.casefold():
                return '{"mode": "hybrid", "reason": "Multi-document comparison"}'
            return '{"mode": "dense", "reason": "Conceptual question"}'
        return "Grounded answer from retrieved engineering evidence. [S1]"


class _OfflineOllama(_TransformFakeOllama):
    def generate(self, prompt: str) -> str:
        raise OllamaUnavailableError("Ollama generation service is offline")


def test_unit_none_and_all_query_transform_strategies() -> None:
    ollama = _TransformFakeOllama()

    none_tx = get_query_transformer("none", ollama=ollama)  # type: ignore[arg-type]
    none_res = none_tx.transform("What is 10 MPa?")
    assert none_res.strategy == "none"
    assert none_res.queries == ["What is 10 MPa?"]
    assert none_res.routed_mode is None
    assert ollama.prompts == []

    # Case-sensitive unit preservation: 10 mPa must stay 10 mPa (not 10 MPa / 10 MPA)
    rewrite_tx = get_query_transformer("rewrite", ollama=ollama)  # type: ignore[arg-type]
    rewritten_mpa = rewrite_tx.transform("What is the 10 mPa leakage tolerance?")
    assert rewritten_mpa.strategy == "rewrite"
    assert "10 mPa" in rewritten_mpa.queries[0]
    assert "10 MPA" not in rewritten_mpa.queries[0]

    rewritten_MPa = rewrite_tx.transform("What is the 10 MPa pressure rating?")
    assert "10 MPa" in rewritten_MPa.queries[0]

    mq_tx = get_query_transformer("multi_query", ollama=ollama)  # type: ignore[arg-type]
    mq_res = mq_tx.transform("What is the 10 MPa pressure?", num_queries=4)
    assert len(mq_res.queries) == 4
    assert all("10 MPa" in item for item in mq_res.queries)

    hyde_tx = get_query_transformer("hyde", ollama=ollama)  # type: ignore[arg-type]
    hyde_res = hyde_tx.transform("What is the 10 MPa pressure?")
    assert hyde_res.strategy == "hyde"
    assert "hypothetical_document" in hyde_res.metadata
    assert hyde_res.queries == [hyde_res.metadata["hypothetical_document"]]

    sb_tx = get_query_transformer("step_back", ollama=ollama)  # type: ignore[arg-type]
    sb_res = sb_tx.transform("What is the valve 10 MPa limit?")
    assert len(sb_res.queries) == 2
    assert sb_res.queries[0] == "What is the valve 10 MPa limit?"
    assert "step_back_question" in sb_res.metadata

    dec_tx = get_query_transformer("decomposition", ollama=ollama)  # type: ignore[arg-type]
    dec_res = dec_tx.transform(
        "Compare the 10 MPa pressure limit and 24 V supply voltage",
        max_sub_queries=2,
    )
    assert len(dec_res.queries) == 2

    route_tx = get_query_transformer("routing", ollama=ollama)  # type: ignore[arg-type]
    assert route_tx.transform("What is L293D VCC2?").routed_mode == "bm25"
    assert route_tx.transform("Explain valve operation").routed_mode == "dense"
    assert route_tx.transform("Compare pressure and voltage").routed_mode == "hybrid"


def test_query_transform_api_strategies_and_end_to_end_retrieval(tmp_path: Path) -> None:
    ollama = _TransformFakeOllama()
    client = TestClient(create_app(data_dir=tmp_path, ollama=ollama))  # type: ignore[arg-type]

    strategies_resp = client.get("/query-transforms/strategies")
    alias_resp = client.get("/api/query-transforms/strategies")
    assert strategies_resp.status_code == alias_resp.status_code == 200
    assert strategies_resp.json() == alias_resp.json()
    assert strategies_resp.json() == list_query_transform_strategies()

    by_id = {item["id"]: item for item in strategies_resp.json()}
    assert set(by_id) == {
        "none",
        "rewrite",
        "multi_query",
        "hyde",
        "step_back",
        "decomposition",
        "routing",
    }
    assert by_id["none"]["requires_ollama"] is False
    assert by_id["hyde"]["supports_bm25"] is False
    assert by_id["multi_query"]["defaults"] == {"num_queries": 3}
    assert by_id["decomposition"]["defaults"] == {"max_sub_queries": 3}

    client.post(
        "/api/documents",
        files={
            "file": (
                "manual.txt",
                (
                    b"Section 3.1: Hydraulic valve maximum pressure is 10 MPa. "
                    b"Seal leakage limit is 10 mPa.\n\n"
                    b"Section 4.2: Electrical supply voltage is 24 V DC.\n\n"
                    b"Section 5.0: Operating temperature range is -20 C to 80 C."
                ),
                "text/plain",
            )
        },
        data={"chunking_strategy": "recursive", "chunk_size": "120", "chunk_overlap": "0"},
    )

    # 1. none pass-through
    none_chat = client.post(
        "/api/chat",
        json={"query": "What is the 10 MPa pressure?", "retrieval_strategy": "bm25"},
    )
    assert none_chat.status_code == 200
    assert none_chat.json()["query_transform"]["strategy"] == "none"

    # 2. rewrite preserves 10 mPa vs 10 MPa
    rewrite_ret = client.post(
        "/api/retrieve",
        json={
            "query": "What is the 10 mPa leakage limit?",
            "retrieval_strategy": "bm25",
            "query_transform": "rewrite",
        },
    )
    assert rewrite_ret.status_code == 200
    trace = rewrite_ret.json()["query_transform"]
    assert trace["strategy"] == "rewrite"
    assert "10 mPa" in trace["queries"][0]
    assert "10 mPa" in rewrite_ret.json()["sources"][0]["content"]

    # 3. multi_query + rerank fuses across paraphrases via RRF before reranking
    mq_ret = client.post(
        "/api/retrieve",
        json={
            "query": "What is the 10 MPa pressure?",
            "retrieval_strategy": "rerank",
            "query_transform": "multi_query",
            "num_queries": 3,
        },
    )
    assert mq_ret.status_code == 200
    assert len(mq_ret.json()["query_transform"]["queries"]) == 3
    assert "10 MPa" in mq_ret.json()["sources"][0]["content"]

    # 4. hyde embeds the hypothetical passage (not just raw query) in hybrid/dense mode
    embed_calls_before = len(ollama.embed_inputs)
    hyde_ret = client.post(
        "/api/retrieve",
        json={
            "query": "Describe the manifold limit",
            "retrieval_strategy": "hybrid",
            "query_transform": "hyde",
        },
    )
    assert hyde_ret.status_code == 200
    hyde_trace = hyde_ret.json()["query_transform"]
    assert hyde_trace["strategy"] == "hyde"
    assert "hypothetical_document" in hyde_trace["metadata"]
    assert ollama.embed_inputs[embed_calls_before][0] == hyde_trace["metadata"]["hypothetical_document"]

    # 5. step_back retrieves with both specific & conceptual queries
    sb_ret = client.post(
        "/api/retrieve",
        json={
            "query": "What is the 10 MPa limit?",
            "retrieval_strategy": "dense",
            "query_transform": "step_back",
        },
    )
    assert sb_ret.status_code == 200
    assert len(sb_ret.json()["query_transform"]["queries"]) == 2

    # 6. decomposition splits multi-hop query and merges evidence
    dec_ret = client.post(
        "/api/retrieve",
        json={
            "query": "Compare 10 MPa pressure and 24 V supply voltage",
            "retrieval_strategy": "hybrid",
            "query_transform": "decomposition",
            "max_sub_queries": 3,
        },
    )
    assert dec_ret.status_code == 200
    assert len(dec_ret.json()["query_transform"]["queries"]) == 3
    combined = " ".join(s["content"] for s in dec_ret.json()["sources"])
    assert "10 MPa" in combined and "24 V" in combined

    # 7. routing dispatches dynamically
    route_bm25 = client.post(
        "/api/retrieve",
        json={
            "query": "What is L293D pressure 10 MPa?",
            "retrieval_strategy": "dense",
            "query_transform": "routing",
        },
    )
    assert route_bm25.status_code == 200
    assert route_bm25.json()["query_transform"]["routed_mode"] == "bm25"
    assert route_bm25.json()["retrieval_strategy"] == "bm25"

    route_dense = client.post(
        "/api/chat",
        json={
            "query": "Explain hydraulic valve concept",
            "retrieval_strategy": "bm25",
            "query_transform": "routing",
        },
    )
    assert route_dense.status_code == 200
    assert route_dense.json()["query_transform"]["routed_mode"] == "dense"
    assert route_dense.json()["retrieval_strategy"] == "dense"


def test_query_transform_validation_422_and_ollama_offline_503(tmp_path: Path) -> None:
    online_client = TestClient(
        create_app(data_dir=tmp_path / "online", ollama=_TransformFakeOllama())  # type: ignore[arg-type]
    )
    online_client.post(
        "/api/documents",
        files={"file": ("spec.txt", b"Rated pressure is 10 MPa.", "text/plain")},
    )

    invalid_payloads = [
        {"query": "pressure", "query_transform": "unknown_tx"},
        {"query": "pressure", "retrieval_strategy": "bm25", "query_transform": "hyde"},
        {"query": "pressure", "retrieval_strategy": "bm25", "query_transform": "none", "num_queries": 3},
        {"query": "pressure", "retrieval_strategy": "dense", "query_transform": "hyde", "num_queries": 3},
        {"query": "pressure", "retrieval_strategy": "dense", "query_transform": "multi_query", "num_queries": 1},
        {"query": "pressure", "retrieval_strategy": "dense", "query_transform": "multi_query", "num_queries": 6},
        {"query": "pressure", "retrieval_strategy": "dense", "query_transform": "decomposition", "max_sub_queries": 1},
        {"query": "pressure", "retrieval_strategy": "dense", "query_transform": "decomposition", "max_sub_queries": 5},
        {"query": "pressure", "retrieval_strategy": "dense", "query_transform": "multi_query", "max_sub_queries": 3},
    ]
    for payload in invalid_payloads:
        resp = online_client.post("/api/retrieve", json=payload)
        assert resp.status_code == 422, (payload, resp.json())

    offline_client = TestClient(
        create_app(data_dir=tmp_path / "offline", ollama=_OfflineOllama())  # type: ignore[arg-type]
    )
    offline_client.post(
        "/api/documents",
        files={"file": ("spec.txt", b"Rated pressure is 10 MPa.", "text/plain")},
    )

    for strategy in ("rewrite", "multi_query", "hyde", "step_back", "decomposition", "routing"):
        err = offline_client.post(
            "/api/retrieve",
            json={
                "query": "What is 10 MPa?",
                "retrieval_strategy": "dense",
                "query_transform": strategy,
            },
        )
        assert err.status_code == 503, (strategy, err.json())
        assert "offline" in err.json()["detail"].lower()

    # Pass-through 'none' works without Ollama generation on bm25
    ok_none = offline_client.post(
        "/api/retrieve",
        json={"query": "10 MPa", "retrieval_strategy": "bm25", "query_transform": "none"},
    )
    assert ok_none.status_code == 200
