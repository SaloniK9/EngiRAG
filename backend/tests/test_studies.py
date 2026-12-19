from time import sleep
from threading import Event

from fastapi.testclient import TestClient
from app.main import create_app


class LocalModel:
    embedding_model = "test-embedding"
    generation_model = "test-generator"

    def embed(self, texts):
        return [[1.0, 0.1 if "current" in t else 1.0] for t in texts]

    def generate(self, prompt, **options):
        assert options["temperature"] == 0
        assert "pressure" in prompt
        return "Pressure is 10 MPa. [S1]"


def config():
    return {
        "name": "Study",
        "k": 5,
        "arms": [
            {"strategy": "fixed", "size": 1000, "overlap": 150, "index": "BM25"},
            {"strategy": "recursive", "size": 1000, "overlap": 150, "index": "TF-IDF"},
        ],
    }


def run(client, body):
    response = client.post("/api/studies", json=body)
    assert response.status_code == 202, response.text
    url = "/api/studies/" + response.json()["id"]
    return url, wait(client, url)


def wait(client, url):
    for _ in range(300):
        record = client.get(url).json()
        if record["status"] != "running":
            return record
        sleep(0.05)
    raise AssertionError("Study did not finish")


def custom(client):
    doc = client.post(
        "/api/documents",
        files={
            "file": (
                "test.txt",
                b"Maximum pressure is 10 MPa. The current is 5 A.",
                "text/plain",
            )
        },
    ).json()["document"]
    return dict(config(), document=doc["id"], questions="What is the pressure?")


def test_pilot_does_not_change_live_index(tmp_path):
    c = TestClient(create_app(data_dir=tmp_path, ollama=LocalModel()))
    path, study = run(c, config())
    assert study["status"] == "complete", study["stage"]
    s = study["snapshot"]
    assert len(s["questions"]) == 17 and len(s["sources"]) == 3
    for a in s["arms"]:
        assert len(a["rows"]) == 17
        assert sum(bool(q["metrics"]) for q in a["rows"]) == 15
        assert not any("error" in q for q in a["rows"])
        assert all(0 <= q["metrics"]["recall"] <= 1 for q in a["rows"] if q["metrics"])
    assert c.get("/api/documents").json() == []
    c2 = TestClient(create_app(data_dir=tmp_path, ollama=LocalModel()))
    assert c2.get(path).json() == study
    assert c2.delete(path).is_success
    assert c2.get(path).status_code == 404


def test_custom_generation_reviews_and_snapshot(tmp_path):
    c = TestClient(create_app(data_dir=tmp_path, ollama=LocalModel()))
    body = custom(c)
    body["arms"][1].update(index="Dense", strategy="sentence")
    url, study = run(c, dict(body, generate=True))
    for arm in study["snapshot"]["arms"]:
        row = arm["rows"][0]
        assert row["metrics"] is None and "10 MPa" in row["answer"]
        assert "10 MPa" in row["prompt"]
    answer = url + "/review/1/0"
    assert c.post(answer, json={"claims": []}).status_code == 400
    review = {
        "claims": [
            {"text": "Pressure is 10 MPa.", "verdict": "supported", "evidence": "S1"}
        ]
    }
    assert c.post(answer, json=review).is_success
    c.delete("/api/documents/" + body["document"])
    assert c.get(url).json()["reviews"]["1-0"]["claims"] == review["claims"]
    assert c.get(url).json()["snapshot"] == study["snapshot"]


def test_validation_and_cancel(tmp_path):
    entered, release = Event(), Event()

    class WaitingModel(LocalModel):
        def generate(self, *args, **kwargs):
            entered.set()
            release.wait(4)
            return "Answer"

    c = TestClient(create_app(data_dir=tmp_path, ollama=WaitingModel()))
    invalid = config()
    invalid["arms"][0]["overlap"] = 999
    assert c.post("/api/studies", json=invalid).status_code == 422
    body = dict(custom(c), generate=True)
    sid = c.post("/api/studies", json=body).json()["id"]
    assert entered.wait(3)
    assert c.post("/api/studies", json=body).status_code == 409
    url = "/api/studies/" + sid
    c.post(url + "/cancel")
    release.set()
    result = wait(c, url)
    assert result["status"] == "cancelled"
    assert len(result["snapshot"]["arms"][0]["rows"]) == 1
