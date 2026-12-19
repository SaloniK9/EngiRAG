import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.domain import Chunk, SearchResult
from app.embeddings.ollama import OllamaUnavailableError
from app.main import create_app
from app.retrieval import (
    CrossEncoderReranker,
    EnsembleRetriever,
    LexicalReranker,
    MMRRetriever,
    RerankerUnavailableError,
    apply_post_retrieval_pipeline,
    deduplicate_results,
    list_retrieval_options,
    order_results,
)


class _AdvancedFakeOllama:
    embedding_model = "nomic-embed-text"
    generation_model = "qwen2.5:7b"

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def health(self):
        return {"available": True, "models": ["nomic-embed-text", "qwen2.5:7b"], "error": None}

    def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        _ = model
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.casefold()
            if "valve" in lower or "10 mpa" in lower or "burst" in lower:
                vectors.append([1.0, 0.0, 0.0])
            elif "voltage" in lower or "24 v" in lower or "vcc2" in lower:
                vectors.append([0.0, 1.0, 0.0])
            elif "thermal" in lower or "80 c" in lower:
                vectors.append([0.0, 0.0, 1.0])
            else:
                vectors.append([0.7, 0.7, 0.0])
        return vectors

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if '"cleaned_query"' in prompt:
            return json.dumps(
                {
                    "cleaned_query": "rated burst pressure 10 MPa",
                    "file_name": "valve.txt",
                    "section": "Pressure",
                    "page_range": [1, 5] if "page" in prompt.split("Question:")[-1].casefold() else None,
                }
            )
        if "Generate 2 concise search representations" in prompt:
            if "10 MPa" in prompt:
                return (
                    "Summary: Valve hydraulic manifold burst rating is 10 MPa.\n"
                    "What is the valve hydraulic burst limit?"
                )
            return (
                "Summary: Electrical driver supply voltage specification.\n"
                "What is the electrical supply voltage?"
            )
        if "iterative engineering document retrieval (IRCoT)" in prompt:
            evidence_part = prompt.split("Evidence so far:")[-1]
            if "24 V" in evidence_part:
                return "SUFFICIENT"
            return "FOLLOW_UP: What is the VCC2 supply voltage 24 V?"
        if "Scores JSON:" in prompt:
            # Deliberately score candidate 1 lower than candidate 2 unless unit boost flips it
            return '{"1": 4.0, "2": 8.0, "3": 1.0}'
        if "Compress this engineering document chunk" in prompt:
            return "Compressed: Rated limit 10 MPa."
        return "Verified answer from retrieved engineering context. [S1]"


class _OfflineOllama(_AdvancedFakeOllama):
    def generate(self, prompt: str) -> str:
        raise OllamaUnavailableError("Ollama service is offline")


def _chunk(
    cid: str,
    content: str,
    *,
    doc_id: str = "doc-1",
    doc_name: str = "valve.txt",
    section: str | None = None,
    page: int | None = 1,
) -> Chunk:
    return Chunk(
        id=cid,
        document_id=doc_id,
        document_name=doc_name,
        content=content,
        page_number=page,
        section_heading=section,
        source_location=f"page {page}" if page else "body",
    )


def test_mmr_diversity_vs_relevance() -> None:
    c_rel1 = _chunk("r1", "Valve pressure 10 MPa")
    c_rel2 = _chunk("r2", "Valve pressure 10 MPa duplicate angle")
    c_div = _chunk("d1", "Thermal limit 80 C")
    vectors = {
        "r1": [1.0, 0.0, 0.0],
        "r2": [0.99, 0.14, 0.0],
        "d1": [0.5, 0.0, 0.866],
    }
    query_vec = [1.0, 0.0, 0.0]

    # lambda=1.0 -> pure relevance (r1 then r2)
    rel_hits = MMRRetriever().rank(
        query_vec, [c_rel1, c_rel2, c_div], vectors, top_k=2, fetch_k=10, lambda_mult=1.0
    )
    assert [hit.chunk.id for hit in rel_hits] == ["r1", "r2"]

    # lambda=0.1 -> diversity penalizes r2 (very close to r1) and prefers d1
    div_hits = MMRRetriever().rank(
        query_vec, [c_rel1, c_rel2, c_div], vectors, top_k=2, fetch_k=10, lambda_mult=0.1
    )
    assert [hit.chunk.id for hit in div_hits] == ["r1", "d1"]


def test_ensemble_weighted_fusion_and_validation() -> None:
    c1 = _chunk("c1", "10 MPa burst pressure")
    c2 = _chunk("c2", "24 V supply")
    bm25_list = [
        SearchResult(chunk=c1, score=10.0, rank=1),
        SearchResult(chunk=c2, score=1.0, rank=2),
    ]
    dense_list = [
        SearchResult(chunk=c2, score=0.95, rank=1),
        SearchResult(chunk=c1, score=0.2, rank=2),
    ]

    # Heavy BM25 weight -> c1 wins
    bm25_heavy = EnsembleRetriever().fuse([bm25_list, dense_list], [0.9, 0.1], top_k=2)
    assert bm25_heavy[0].chunk.id == "c1"

    # Heavy dense weight -> c2 wins
    dense_heavy = EnsembleRetriever().fuse([bm25_list, dense_list], [0.1, 0.9], top_k=2)
    assert dense_heavy[0].chunk.id == "c2"

    with pytest.raises(ValueError, match="sum to a value greater than 0"):
        EnsembleRetriever.validate_weights(["bm25", "dense"], [0.0, 0.0])


def test_post_retrieval_units_dedup_compression_and_lost_in_middle() -> None:
    c_wrong_unit = _chunk("wrong", "Maximum pressure rating is 10 mPa.")
    c_right_unit = _chunk("right", "Maximum pressure rating is 10 MPa.")
    c_dup = _chunk("right-dup", "Maximum pressure rating is 10 MPa.")
    c_extra = _chunk(
        "extra",
        "Irrelevant mounting bolt instructions for enclosure chassis. "
        "Maximum pressure rating is 10 MPa under continuous hydraulic load. "
        "Paint finish specification is matte gray.",
    )
    c_mid = _chunk("mid", "Thermal limit is 80 C.")

    # Cross-encoder & Lexical rerankers strictly prioritize exact '10 MPa' over '10 mPa'
    candidates = [
        SearchResult(chunk=c_wrong_unit, score=0.9, rank=1),
        SearchResult(chunk=c_right_unit, score=0.8, rank=2),
    ]
    lex_ranked = LexicalReranker().rerank("10 MPa", candidates, top_k=2)
    assert lex_ranked[0].chunk.id == "right"

    ce_ranked = CrossEncoderReranker(
        predict_fn=lambda pairs: [0.95 if "mPa" in p[1] else 0.70 for p in pairs]
    ).rerank("10 MPa", candidates, top_k=2)
    assert ce_ranked[0].chunk.id == "right"

    # Deduplication merges identical '10 MPa' chunks while keeping '10 mPa' distinct
    deduped = deduplicate_results(
        [
            SearchResult(chunk=c_right_unit, score=1.0, rank=1),
            SearchResult(chunk=c_dup, score=0.9, rank=2),
            SearchResult(chunk=c_wrong_unit, score=0.8, rank=3),
        ]
    )
    assert [item.chunk.id for item in deduped] == ["right", "wrong"]

    # lost_in_middle ordering: [r1, r2, r3, r4] -> [r1, r3, r4, r2]
    ordered = order_results(
        [
            SearchResult(chunk=c_right_unit, score=4.0, rank=1),
            SearchResult(chunk=c_wrong_unit, score=3.0, rank=2),
            SearchResult(chunk=c_extra, score=2.0, rank=3),
            SearchResult(chunk=c_mid, score=1.0, rank=4),
        ],
        ordering="lost_in_middle",
    )
    assert [item.chunk.id for item in ordered] == ["right", "extra", "mid", "wrong"]

    # Extractive compression keeps relevant sentence & obeys max_context_tokens
    pipeline_out = apply_post_retrieval_pipeline(
        query="10 MPa",
        candidates=[SearchResult(chunk=c_extra, score=1.0, rank=1)],
        top_k=1,
        compressor="extractive",
        max_context_tokens=100,
    )
    assert "10 MPa" in pipeline_out.results[0].chunk.content
    assert "Paint finish" not in pipeline_out.results[0].chunk.content


def test_api_new_retrieval_strategies_and_post_retrieval_pipeline(tmp_path: Path) -> None:
    ollama = _AdvancedFakeOllama()
    client = TestClient(
        create_app(
            data_dir=tmp_path,
            ollama=ollama,  # type: ignore[arg-type]
            cross_encoder_predict_fn=lambda pairs: [
                2.0 if "10 MPa" in doc else (1.8 if "10 mPa" in doc else 0.5)
                for _, doc in pairs
            ],
        )
    )

    opts = client.get("/retrieval/options")
    alias_opts = client.get("/api/retrieval/options")
    assert opts.status_code == alias_opts.status_code == 200
    assert opts.json() == alias_opts.json()
    assert opts.json() == list_retrieval_options()
    strategy_ids = {s["id"] for s in opts.json()["retrieval_strategies"]}
    assert {"mmr", "self_query", "multi_vector", "ensemble", "iterative"} <= strategy_ids

    # Upload 2 docs, one with optional multi_vector indexing enabled
    client.post(
        "/api/documents",
        files={
            "file": (
                "valve.txt",
                (
                    b"# 3.1 Pressure\n"
                    b"Hydraulic valve burst limit is 10 MPa. Seal leakage tolerance is 10 mPa.\n\n"
                    b"# 3.2 Thermal\n"
                    b"Operating temperature range is -20 C to 80 C.\n\n"
                    b"# 3.3 Mounting\n"
                    b"Valve manifold flange torque is 45 N m."
                ),
                "text/plain",
            )
        },
        data={
            "chunking_strategy": "structure_aware",
            "generate_multi_vector": "true",
        },
    )
    client.post(
        "/api/documents",
        files={
            "file": (
                "driver.txt",
                b"# 4.1 Electrical\nVCC2 supply voltage is 24 V DC.",
                "text/plain",
            )
        },
        data={"chunking_strategy": "structure_aware"},
    )

    # 1. MMR retrieval via API
    mmr_resp = client.post(
        "/api/retrieve",
        json={
            "query": "valve pressure",
            "retrieval_strategy": "mmr",
            "fetch_k": 10,
            "lambda_mult": 0.4,
            "top_k": 2,
        },
    )
    assert mmr_resp.status_code == 200
    assert len(mmr_resp.json()["sources"]) == 2

    # 2. Self-query filter extraction + semantic query
    sq_resp = client.post(
        "/api/retrieve",
        json={
            "query": "In valve.txt Pressure section, what is the 10 MPa burst limit?",
            "retrieval_strategy": "self_query",
            "top_k": 2,
        },
    )
    assert sq_resp.status_code == 200
    sq_body = sq_resp.json()
    assert sq_body["index"]["filters"]["file_names"] == ["valve.txt"]
    assert sq_body["index"]["filters"]["section"] == "Pressure"
    assert sq_body["sources"][0]["document_name"] == "valve.txt"

    # 3. Multi-vector retrieval searches summary/question index and returns full parent chunk
    mv_resp = client.post(
        "/api/retrieve",
        json={
            "query": "What is the valve hydraulic burst limit?",
            "retrieval_strategy": "multi_vector",
            "top_k": 2,
        },
    )
    assert mv_resp.status_code == 200
    mv_top = mv_resp.json()["sources"][0]
    assert "Seal leakage tolerance is 10 mPa" in mv_top["content"]
    assert mv_top["matched_content"] is not None

    # 4. Ensemble weighted retrieval
    ens_resp = client.post(
        "/api/retrieve",
        json={
            "query": "10 MPa burst pressure",
            "retrieval_strategy": "ensemble",
            "ensemble_retrievers": ["bm25", "dense"],
            "ensemble_weights": [0.3, 0.7],
            "top_k": 2,
        },
    )
    assert ens_resp.status_code == 200
    assert ens_resp.json()["sources"][0]["document_name"] == "valve.txt"

    # 5. Iterative (IRCoT) multi-step retrieval gathers evidence from both documents
    ircot_resp = client.post(
        "/api/chat",
        json={
            "query": "What is the 10 MPa valve burst pressure and what else is needed?",
            "retrieval_strategy": "iterative",
            "max_steps": 2,
            "top_k": 1,
        },
    )
    assert ircot_resp.status_code == 200
    ircot_body = ircot_resp.json()
    assert any("ircot_step_2" in step for step in ircot_body["agent_trace"])
    assert any("24 V" in step or "VCC2" in step for step in ircot_body["agent_trace"])

    # Also verify with top_k=3 when driver.txt is retrieved across steps
    ircot_multi = client.post(
        "/api/retrieve",
        json={
            "query": "What is the 10 MPa valve burst pressure and what else is needed?",
            "retrieval_strategy": "iterative",
            "max_steps": 2,
            "top_k": 3,
        },
    )
    assert ircot_multi.status_code == 200
    docs_found = {s["document_name"] for s in ircot_multi.json()["sources"]}
    assert docs_found == {"valve.txt", "driver.txt"}

    # 6. Cross-encoder + dedup + extractive compression + lost_in_middle + rank metadata
    post_resp = client.post(
        "/api/retrieve",
        json={
            "query": "10 MPa valve pressure",
            "retrieval_strategy": "hybrid",
            "top_k": 3,
            "reranker": "cross_encoder",
            "rerank_model": "BAAI/bge-reranker-base",
            "compressor": "extractive",
            "max_context_tokens": 300,
            "deduplicate": True,
            "ordering": "lost_in_middle",
        },
    )
    assert post_resp.status_code == 200
    post_body = post_resp.json()
    assert post_body["post_retrieval"]["reranker"] == "cross_encoder"
    assert post_body["post_retrieval"]["ordering"] == "lost_in_middle"
    assert "rerank" in post_body["timings_ms"]
    assert "compression" in post_body["timings_ms"]
    assert "before_rank" in post_body["sources"][0]
    assert "after_rank" in post_body["sources"][0]


def test_retrieval_validation_422_and_unavailable_503(tmp_path: Path) -> None:
    def broken_ce_loader(model_name: str):
        raise RerankerUnavailableError(f"Cross-encoder '{model_name}' weights missing")

    online_client = TestClient(
        create_app(
            data_dir=tmp_path / "online",
            ollama=_AdvancedFakeOllama(),  # type: ignore[arg-type]
            cross_encoder_loader=broken_ce_loader,
        )
    )
    online_client.post(
        "/api/documents",
        files={"file": ("spec.txt", b"Rated pressure is 10 MPa.", "text/plain")},
    )

    invalid_payloads = [
        {"query": "pressure", "retrieval_strategy": "mmr", "lambda_mult": 1.5},
        {"query": "pressure", "retrieval_strategy": "mmr", "lambda_mult": -0.1},
        {"query": "pressure", "retrieval_strategy": "mmr", "fetch_k": 0},
        {
            "query": "pressure",
            "retrieval_strategy": "mmr",
            "embedding_model": "naver/splade-cocondenser-ensembledistil",
        },
        {"query": "pressure", "retrieval_strategy": "dense", "lambda_mult": 0.5},
        {
            "query": "pressure",
            "retrieval_strategy": "ensemble",
            "ensemble_retrievers": ["bm25", "dense"],
            "ensemble_weights": [0.0, 0.0],
        },
        {
            "query": "pressure",
            "retrieval_strategy": "ensemble",
            "ensemble_retrievers": ["bm25", "dense"],
            "ensemble_weights": [0.5],
        },
        {"query": "pressure", "retrieval_strategy": "iterative", "max_steps": 9},
        {"query": "pressure", "retrieval_strategy": "dense", "max_steps": 2},
        {"query": "pressure", "retrieval_strategy": "dense", "reranker": "lexical", "rerank_model": "BAAI/bge-reranker-base"},
        {"query": "pressure", "retrieval_strategy": "dense", "ordering": "random"},
        {"query": "pressure", "retrieval_strategy": "dense", "max_context_tokens": 10},
    ]
    for payload in invalid_payloads:
        resp = online_client.post("/api/retrieve", json=payload)
        assert resp.status_code == 422, (payload, resp.json())

    # Broken cross-encoder -> 503
    ce_err = online_client.post(
        "/api/retrieve",
        json={
            "query": "pressure",
            "retrieval_strategy": "rerank",
            "reranker": "cross_encoder",
        },
    )
    assert ce_err.status_code == 503
    assert "weights missing" in ce_err.json()["detail"]

    # Offline Ollama -> 503 for self_query, iterative, llm rerank, summarize compression
    offline_client = TestClient(
        create_app(data_dir=tmp_path / "offline", ollama=_OfflineOllama())  # type: ignore[arg-type]
    )
    offline_client.post(
        "/api/documents",
        files={"file": ("spec.txt", b"Rated pressure is 10 MPa.", "text/plain")},
    )

    for payload in [
        {"query": "pressure", "retrieval_strategy": "self_query"},
        {"query": "pressure", "retrieval_strategy": "iterative"},
        {"query": "pressure", "retrieval_strategy": "bm25", "reranker": "llm"},
        {"query": "pressure", "retrieval_strategy": "bm25", "compressor": "summarize"},
    ]:
        err = offline_client.post("/api/retrieve", json=payload)
        assert err.status_code == 503, (payload, err.json())
        assert "offline" in err.json()["detail"].lower()
