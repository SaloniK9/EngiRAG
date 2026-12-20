"""Integration checks with a tiny, deterministic stand-in for neural inference."""

from fastapi.testclient import TestClient
from app.main import create_app
from app.study_engine import LIBRARY, PIPELINES, Study, execute
from app.study_indexes import build_index
from app.domain import Chunk
from app.retrieval.bm25 import BM25Retriever
from app.study_engine import custom_questions


class Reader:
    embedding_model = "nomic-embed-text"
    generation_model = "test-reader"

    def embed(self, texts, **kwargs):
        return [[0.1 if "pressure" in text.lower() else 0.9, 1.0] for text in texts]

    def generate(self, prompt, **kwargs):
        if "faithfulness judge" in prompt:
            assert "10 MPa" in prompt
            return (
                '{"score":0.75,"supported_claims":["10 MPa"],"unsupported_claims":[]}'
            )
        if "technical passage" in prompt:
            return "pressure in MPa"
        return "The pressure is 10 MPa. [S1]"


def setup(tmp_path):
    client = TestClient(
        create_app(
            data_dir=tmp_path,
            ollama=Reader(),
            splade_encode_fn=lambda texts: [{"pressure": 1.0} for _ in texts],
        )
    )

    def upload(data):
        r = client.post(
            "/api/documents", files={"file": ("spec.txt", data, "text/plain")}
        )
        assert r.status_code == 201
        return r.json()["document"]["id"]

    first = upload(b"Voltage is 6 V. Check current.")
    second = upload(b"Maximum pressure is 10 MPa. Do not exceed the limit.")
    body = dict(
        name="check",
        k=3,
        document=first,
        additional_documents=[second],
        questions="What is the pressure?",
    )
    return client, body


def arm(index, **options):
    return {
        "strategy": "recursive",
        "size": 128,
        "overlap": 10,
        "index": index,
        **options,
    }


def test_shared_catalog_runs_on_duplicate_filenames(tmp_path):
    c, b = setup(tmp_path)
    for name in [*PIPELINES, *LIBRARY]:
        r = c.post("/api/workspace", json=dict(b, arms=[arm(name)]))
        assert r.status_code == 200, (name, r.text)
        data = r.json()
        assert len({s["name"] for s in data["sources"]}) == 2
        result = data["arms"][0]["rows"][0]
        assert "error" not in result, (name, result)
        assert result["trace"], name
        for hit in result["hits"]:
            assert data["arms"][0]["chunks"][hit["i"]]["text"]
    assert len(c.get("/api/documents").json()) == 2
    assert not c.get("/api/studies").json()


def test_inspect_ask_judge_and_reorder(tmp_path):
    c, b = setup(tmp_path)
    params = dict(
        b,
        arms=[
            arm(
                "Library · BM25",
                reranker="lexical",
                verifier="llm_judge",
                ordering="lost_in_middle",
            )
        ],
    )
    preview = c.post(
        "/api/workspace", json=dict(params, inspect_only=True, questions="")
    ).json()
    assert preview["arms"][0]["rows"] == []
    data = c.post(
        "/api/workspace",
        json=dict(params, questions="What is\nthe pressure?", generate=True),
    ).json()
    result = data["arms"][0]["rows"][0]
    assert len(data["questions"]) == 1
    assert result["hits"][0]["i"] == 1
    assert result["verification"]["faithfulness_score"] == 0.75
    assert "10 MPa" in result["prompt"]
    assert result["hits"][0]["before_rank"] == 1


def test_small_corpus_keeps_unique_term():
    chunks = [Chunk("a", "a", "a.txt", "Voltage"), Chunk("b", "b", "b.txt", "pressure")]
    score, _ = build_index("BM25", chunks, None, None)
    assert score("pressure")[1] > 0
    assert BM25Retriever().retrieve("pressure", chunks, 1)[0].chunk.id == "b"


def test_labels_are_never_query_terms_and_order_does_not_change_rank_metrics():
    text = "What is BMP280? || 3 || 1,2 || sentinel"
    a = arm("BM25")
    cfg = Study(
        name="labels", k=5, questions=text, arms=[a, dict(a, ordering="lost_in_middle")]
    )
    results = execute(cfg, None, None, lambda *_: None)
    rows = [item["rows"][0] for item in results["arms"]]
    assert results["questions"][0]["expected_answer"] == "sentinel"
    assert rows[0]["metrics"] and rows[0]["metrics"] == rows[1]["metrics"]
    assert rows[1]["hits"][1]["rank"] == 3
    assert "sentinel" not in str(rows)
    assert results["arms"][0]["samples"]["BM25"]["rows"]
    assert (
        custom_questions("unknown || 1 || -", [{"name": "a"}])[0]["answerability"]
        == "unanswerable"
    )


def test_an_unavailable_encoder_leaves_other_scores_intact():
    class Missing(Reader):
        def embed(self, *args, **kwargs):
            raise RuntimeError("encoder offline")

    cfg = Study(
        name="mixed",
        k=2,
        questions="What is BMP280? || 3 || 1",
        arms=[arm("Dense"), arm("TF-IDF")],
    )
    a, b = execute(cfg, None, Missing(), lambda *_: None)["arms"]
    assert a["error"] == "encoder offline" and a["rows"][0]["metrics"] is None
    assert b["rows"][0]["metrics"] is not None
