"""Test the real search methods and isolate only external Ollama inference."""

from time import sleep

from app.main import create_app
from app.study_engine import Study, execute
from app.study_pipelines import PIPELINES, diversify, fuse
from fastapi.testclient import TestClient


class MockOllama:
    generation_model = "reader-test-double"
    embedding_model = "encoder-test-double"

    def embed(self, texts):
        return [
            [float("pressure" in t.lower()), float("current" in t.lower()), 0.1]
            for t in texts
        ]

    def generate(self, prompt, **options):
        if "Evidence:" in prompt:
            assert "SYNTHETIC" not in prompt
            return "The pressure is 10 MPa. [S1]"
        if "three different" in prompt:
            return "pressure MPa\ncurrent A\npressure device"
        return "SYNTHETIC pressure"


def setup(names):
    return dict(
        name="Batch",
        k=5,
        arms=[
            dict(strategy="recursive", size=1000, overlap=150, index=m) for m in names
        ],
    )


def test_all_pipelines_generate_and_reviews_follow_the_correct_arm(tmp_path):
    c = TestClient(create_app(data_dir=tmp_path, ollama=MockOllama()))
    d = c.post(
        "/api/documents",
        files={
            "file": (
                "facts.txt",
                b"Maximum pressure is 10 MPa. Current is 5 A. Extra text.",
                "text/plain",
            )
        },
    ).json()["document"]
    body = dict(
        setup(PIPELINES),
        document=d["id"],
        questions="What is the pressure and current?",
        generate=True,
    )
    result = c.post("/api/studies", json=body)
    assert result.status_code == 202
    path = "/api/studies/" + result.json()["id"]
    for _ in range(300):
        state = c.get(path).json()
        if state["status"] != "running":
            break
        sleep(0.05)
    assert state["status"] == "complete", state["stage"]
    arms = state["snapshot"]["arms"]
    assert len(arms) == len(PIPELINES) == 21
    for name, arm in zip(PIPELINES, arms):
        row = arm["rows"][0]
        assert "error" not in row, (name, row)
        assert row["answer"] and row["trace"] and row["hits"], name
        assert row["metrics"] is None
        if name == "RAG-Fusion":
            assert "3 additional" in row["trace"][-1]
        if name == "HyDE":
            assert "SYNTHETIC" in row["trace"][-1]
    review = {"claims": [{"text": "Pressure is 10 MPa.", "verdict": "supported"}]}
    assert c.post(path + "/review/20/0", json=review).is_success
    assert list(c.get(path).json()["reviews"]) == ["20-0"]
    assert c.post(path + "/review/21/0", json=review).status_code == 404


def test_model_free_pilot():
    names = [k for k, v in PIPELINES.items() if v["need"] == "none"]
    study = execute(Study(**setup(names)), None, None, lambda *args: None)
    assert len(study["arms"]) == 13
    for a in study["arms"]:
        assert len(a["rows"]) == 17
        assert sum(bool(row["metrics"]) for row in a["rows"]) == 15
        assert all("error" not in row and "trace" in row for row in a["rows"])
    series = {
        name: [q["context_chars"] for q in a["rows"]]
        for name, a in zip(names, study["arms"])
    }
    assert (
        sum(series["Extractive compression"])
        < sum(series["BM25"])
        < sum(series["Context window"])
    )


def test_ranking_uses_reciprocal_ranks_and_mmr_penalizes_duplicates():
    hits = fuse([(0, 9000), (1, 1)], [(1, 0.001)])
    assert hits[0][0] == 1
    assert [
        i for i, _ in diversify([(0, 1), (1, 0.99), (2, 0.7)], [{"a"}, {"a"}, {"b"}], 2)
    ] == [0, 2]


def test_all_splitters_in_experiments(tmp_path):
    client = MockOllama()
    c = TestClient(create_app(data_dir=tmp_path,ollama=client))
    data = b"Maximum pressure is 10 MPa. Current is 5 A. Extra details and specifications. " * 3
    doc = c.post("/api/documents",files={"file":("facts.txt",data,"text/plain")}).json()["document"]
    splits = ["fixed","recursive","sliding_window","sentence","structure_aware","semantic","parent_child","sentence_window","contextual"]
    body = setup(["TF-IDF"] * len(splits))
    for a, strategy in zip(body["arms"], splits):
        a.update(strategy=strategy,reranker="lexical",size=150,overlap=20)
    body.update(document=doc["id"],questions="What is the pressure?",generate=True)
    result = execute(Study(**body), c.app.state.repository, client, lambda *args:None)
    for arm in result["arms"]:
        row=arm["rows"][0]
        assert "error" not in row, row
        assert row["hits"] and "rerank_ms" in row
