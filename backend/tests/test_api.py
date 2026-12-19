import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from app.embeddings.ollama import OllamaUnavailableError
from app.main import create_app
from app.storage.repository import SQLiteRepository


class FakeOllama:
    embedding_model = "nomic-embed-text"
    generation_model = "qwen2.5:7b"

    def health(self):
        return {"available": False, "models": [], "error": "Ollama is offline"}

    def embed(self, texts):
        vectors = []
        for text in texts:
            if "voltage" in text.casefold() or "24 v" in text.casefold():
                vectors.append([0.0, 1.0])
            else:
                vectors.append([1.0, 0.0])
        return vectors

    def generate(self, prompt):
        if "Output only the short context." in prompt:
            return "Context: Engineering pressure and voltage specification."
        assert "10 MPa" in prompt
        return "The specified pressure is 10 MPa. [S1]"


def test_upload_bm25_chat_and_document_deletion(tmp_path: Path) -> None:
    client = TestClient(create_app(data_dir=tmp_path, ollama=FakeOllama()))
    upload = client.post(
        "/api/documents",
        files={"file": ("pressure.txt", b"Maximum pressure is 10 MPa.", "text/plain")},
        data={"chunking_strategy": "fixed", "chunk_size": "100", "chunk_overlap": "10"},
    )

    assert upload.status_code == 201
    document_id = upload.json()["document"]["id"]
    assert upload.json()["document"]["chunk_count"] == 1

    chunks = client.get(f"/api/documents/{document_id}/chunks")
    assert chunks.status_code == 200
    assert chunks.json()[0]["source_location"] == "document body"

    answer = client.post(
        "/api/chat",
        json={"query": "What is the maximum pressure?", "retrieval_strategy": "bm25"},
    )
    assert answer.status_code == 200
    assert answer.json()["answer"].startswith("The specified pressure")
    assert answer.json()["sources"][0]["content"] == "Maximum pressure is 10 MPa."

    deleted = client.delete(f"/api/documents/{document_id}")
    assert deleted.status_code == 204
    assert client.get("/api/documents").json() == []


def test_upload_persists_configured_chunk_unit(tmp_path: Path) -> None:
    client = TestClient(create_app(data_dir=tmp_path, ollama=FakeOllama()))
    upload = client.post(
        "/api/documents",
        files={"file": ("pressure.txt", b"Rated pressure is 10 MPa.", "text/plain")},
        data={
            "chunking_strategy": "fixed",
            "chunk_unit": "tokens",
            "chunk_size": "20",
            "chunk_overlap": "2",
        },
    )

    assert upload.status_code == 201
    document = upload.json()["document"]
    assert document["chunk_unit"] == "tokens"
    assert document["chunk_size"] == 20
    assert client.get("/api/documents").json()[0]["chunk_unit"] == "tokens"


def test_dense_chat_reports_missing_ollama(tmp_path: Path) -> None:
    class OfflineOllama(FakeOllama):
        def embed(self, texts):
            raise OllamaUnavailableError("Ollama is offline")

    client = TestClient(create_app(data_dir=tmp_path, ollama=OfflineOllama()))
    client.post(
        "/api/documents",
        files={"file": ("manual.txt", b"Rated load: 5 kN.", "text/plain")},
    )

    response = client.post(
        "/api/chat",
        json={"query": "Rated load?", "retrieval_strategy": "dense"},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "Ollama is offline"


def test_chat_returns_service_unavailable_when_generation_times_out(
    tmp_path: Path,
) -> None:
    class TimedOutOllama(FakeOllama):
        def generate(self, prompt):
            raise OllamaUnavailableError(
                "Could not connect to Ollama at http://localhost:11434: timed out"
            )

    client = TestClient(create_app(data_dir=tmp_path, ollama=TimedOutOllama()))
    client.post(
        "/api/documents",
        files={"file": ("manual.txt", b"VCC2 supply is 4.5 V to 36 V.", "text/plain")},
    )

    response = client.post(
        "/api/chat",
        json={"query": "What is the VCC2 supply range?", "retrieval_strategy": "bm25"},
    )

    assert response.status_code == 503
    assert "timed out" in response.json()["detail"]


def test_dense_chat_generates_and_caches_model_embeddings(tmp_path: Path) -> None:
    class DenseOllama(FakeOllama):
        def __init__(self):
            self.embed_calls = []

        def embed(self, texts):
            self.embed_calls.append(texts)
            return [[1.0, 0.0] for _ in texts]

        def generate(self, prompt):
            return "The rated load is 5 kN. [S1]"

    ollama = DenseOllama()
    client = TestClient(create_app(data_dir=tmp_path, ollama=ollama))
    client.post(
        "/api/documents",
        files={"file": ("load.txt", b"Rated load: 5 kN.", "text/plain")},
    )

    first = client.post(
        "/api/chat",
        json={"query": "Rated load?", "retrieval_strategy": "dense"},
    )
    second = client.post(
        "/api/chat",
        json={"query": "Rated load?", "retrieval_strategy": "dense"},
    )

    assert first.status_code == second.status_code == 200
    assert first.json()["sources"][0]["content"] == "Rated load: 5 kN."
    assert first.json()["models"]["embedding"] == "nomic-embed-text"
    assert len(ollama.embed_calls) == 3


def test_all_phase_2_strategies_are_exposed(tmp_path: Path) -> None:
    client = TestClient(create_app(data_dir=tmp_path, ollama=FakeOllama()))
    client.post(
        "/api/documents",
        files={"file": ("pressure.txt", b"VCC2 maximum pressure is 10 MPa.", "text/plain")},
    )

    for strategy in ("bm25", "dense", "hybrid", "rerank", "agentic", "graph"):
        response = client.post(
            "/api/chat",
            json={"query": "What is the VCC2 maximum pressure?", "retrieval_strategy": strategy},
        )
        assert response.status_code == 200, (strategy, response.json())
        assert "retrieval_strategy" in response.json()
        assert isinstance(response.json()["agent_trace"], list)


def test_parent_child_upload_persists_parent_and_expands_chat_context(
    tmp_path: Path,
) -> None:
    content = (
        b"Section 4.1 defines the nominal valve burst limit as 10 MPa. "
        b"All seals are tested against 10 mPa leakage tolerance. "
        b"Operating ambient range spans -20 C to 80 C."
    )
    client = TestClient(create_app(data_dir=tmp_path, ollama=FakeOllama()))
    upload = client.post(
        "/api/documents",
        files={"file": ("valve.txt", content, "text/plain")},
        data={
            "chunking_strategy": "parent_child",
            "chunk_unit": "chars",
            "chunk_size": "70",
            "chunk_overlap": "10",
            "parent_chunk_size": "250",
        },
    )

    assert upload.status_code == 201
    document = upload.json()["document"]
    assert document["chunking_strategy"] == "parent_child"
    assert document["chunking_params"] == {
        "parent_chunk_size": 250,
        "child_chunk_size": 70,
        "child_overlap": 10,
    }

    chunks = client.get(f"/api/documents/{document['id']}/chunks").json()
    assert len(chunks) >= 2
    assert all(chunk["parent_id"] for chunk in chunks)
    assert all("80 C" in chunk["parent_content"] for chunk in chunks)

    chat = client.post(
        "/api/chat",
        json={"query": "What is the burst limit?", "retrieval_strategy": "bm25"},
    )
    assert chat.status_code == 200
    source = chat.json()["sources"][0]
    assert "80 C" in source["content"]
    assert source["parent_id"] == chunks[0]["parent_id"]
    assert source["matched_content"] is not None


def test_sentence_window_rechunk_and_chat_context_expansion(tmp_path: Path) -> None:
    content = (
        b"Overview introduces the hydraulic manifold. "
        b"Maximum pressure is 10 MPa. "
        b"Minimum leakage rate is 10 mPa. "
        b"Maintenance interval is 500 hours."
    )
    client = TestClient(create_app(data_dir=tmp_path, ollama=FakeOllama()))
    upload = client.post(
        "/api/documents",
        files={"file": ("manifold.txt", content, "text/plain")},
        data={"chunking_strategy": "fixed", "chunk_size": "200", "chunk_overlap": "0"},
    )
    assert upload.status_code == 201
    document_id = upload.json()["document"]["id"]

    rechunk = client.post(
        f"/api/documents/{document_id}/rechunk",
        json={
            "chunking_strategy": "sentence_window",
            "chunk_unit": "chars",
            "chunk_size": 200,
            "chunk_overlap": 0,
            "window_size": 1,
        },
    )
    assert rechunk.status_code == 200
    doc = rechunk.json()["document"]
    assert doc["chunking_strategy"] == "sentence_window"
    assert doc["chunk_count"] == 4
    assert doc["chunking_params"] == {"window_size": 1}

    chat = client.post(
        "/api/chat",
        json={"query": "What is the maximum pressure?", "retrieval_strategy": "bm25"},
    )
    assert chat.status_code == 200
    source = chat.json()["sources"][0]
    assert "Overview introduces the hydraulic manifold." in source["content"]
    assert "Maximum pressure is 10 MPa." in source["content"]
    assert "Minimum leakage rate is 10 mPa." in source["content"]
    assert "Maintenance interval is 500 hours." not in source["content"]


def test_semantic_and_contextual_upload_and_offline_errors(tmp_path: Path) -> None:
    class OfflineOllama(FakeOllama):
        def embed(self, texts):
            raise OllamaUnavailableError("Ollama is offline")

        def generate(self, prompt):
            raise OllamaUnavailableError("Ollama is offline")

    online_client = TestClient(create_app(data_dir=tmp_path / "online", ollama=FakeOllama()))
    sem_upload = online_client.post(
        "/api/documents",
        files={
            "file": (
                "spec.txt",
                b"Burst pressure is 10 MPa. Supply voltage is 24 V DC.",
                "text/plain",
            )
        },
        data={
            "chunking_strategy": "semantic",
            "chunk_size": "200",
            "chunk_overlap": "0",
            "similarity_threshold": "0.8",
        },
    )
    assert sem_upload.status_code == 201
    sem_doc = sem_upload.json()["document"]
    assert sem_doc["chunk_count"] == 2
    assert sem_doc["chunking_params"] == {
        "similarity_threshold": 0.8,
        "max_chunk_size": 200,
    }

    ctx_upload = online_client.post(
        "/api/documents",
        files={"file": ("ctx.txt", b"Maximum pressure is 10 MPa.", "text/plain")},
        data={"chunking_strategy": "contextual", "chunk_size": "200", "chunk_overlap": "0"},
    )
    assert ctx_upload.status_code == 201
    ctx_chunks = online_client.get(
        f"/api/documents/{ctx_upload.json()['document']['id']}/chunks"
    ).json()
    assert ctx_chunks[0]["raw_content"] == "Maximum pressure is 10 MPa."
    assert ctx_chunks[0]["content"].startswith("Context:")

    offline_client = TestClient(
        create_app(data_dir=tmp_path / "offline", ollama=OfflineOllama())
    )
    sem_fail = offline_client.post(
        "/api/documents",
        files={"file": ("spec.txt", b"Burst pressure is 10 MPa.", "text/plain")},
        data={"chunking_strategy": "semantic", "chunk_size": "200", "chunk_overlap": "0"},
    )
    assert sem_fail.status_code == 503
    assert "offline" in sem_fail.json()["detail"].lower()

    ctx_fail = offline_client.post(
        "/api/documents",
        files={"file": ("spec.txt", b"Burst pressure is 10 MPa.", "text/plain")},
        data={"chunking_strategy": "contextual", "chunk_size": "200", "chunk_overlap": "0"},
    )
    assert ctx_fail.status_code == 503
    assert "offline" in ctx_fail.json()["detail"].lower()


def test_sqlite_migration_adds_phase2_chunking_columns(tmp_path: Path) -> None:
    db_path = tmp_path / "rag.sqlite3"
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE documents (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                segment_count INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                chunking_strategy TEXT NOT NULL,
                chunk_size INTEGER NOT NULL,
                chunk_overlap INTEGER NOT NULL
            );
            CREATE TABLE chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                document_name TEXT NOT NULL,
                content TEXT NOT NULL,
                page_number INTEGER,
                section_heading TEXT,
                source_location TEXT NOT NULL,
                chunking_strategy TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            );
            """
        )

    repo = SQLiteRepository(db_path, uploads_dir)
    assert repo.list_documents() == []
    with sqlite3.connect(db_path) as conn:
        doc_cols = {row[1] for row in conn.execute("PRAGMA table_info(documents)")}
        chunk_cols = {row[1] for row in conn.execute("PRAGMA table_info(chunks)")}
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert {"chunk_unit", "chunking_params_json"} <= doc_cols
    assert {"parent_id", "raw_content", "ordinal"} <= chunk_cols
    assert "parent_chunks" in tables


def test_chunking_strategies_endpoint_returns_unit_aware_presets(tmp_path: Path) -> None:
    client = TestClient(create_app(data_dir=tmp_path, ollama=FakeOllama()))
    response = client.get("/chunking/strategies")
    alias_response = client.get("/api/chunking/strategies")
    assert response.status_code == alias_response.status_code == 200
    assert response.json() == alias_response.json()

    strategies = {item["id"]: item for item in response.json()}
    assert set(strategies) == {
        "fixed",
        "recursive",
        "sentence",
        "structure_aware",
        "sliding_window",
        "semantic",
        "parent_child",
        "sentence_window",
        "contextual",
    }
    assert strategies["fixed"]["defaults"]["tokens"] == {"chunk_size": 256, "chunk_overlap": 50}
    assert strategies["fixed"]["defaults"]["chars"] == {"chunk_size": 1000, "chunk_overlap": 150}
    assert strategies["sliding_window"]["defaults"]["tokens"] == {"chunk_size": 512, "chunk_overlap": 256}
    assert strategies["sentence"]["defaults"]["tokens"]["chunk_overlap"] == 0
    assert strategies["structure_aware"]["defaults"]["chars"] == {
        "max_chunk_size": 2000,
        "preserve_tables": True,
    }
    assert strategies["semantic"]["defaults"]["tokens"] == {
        "similarity_threshold": 0.75,
        "max_chunk_size": 512,
    }
    assert strategies["parent_child"]["defaults"]["tokens"] == {
        "parent_chunk_size": 1024,
        "child_chunk_size": 256,
        "child_overlap": 25,
    }
    assert strategies["sentence_window"]["defaults"]["chars"] == {"window_size": 2}
    assert strategies["contextual"]["defaults"]["tokens"] == {
        "chunk_size": 512,
        "chunk_overlap": 50,
        "context_prompt_mode": "summary",
    }


def test_validation_rejects_invalid_strategy_specific_parameters(tmp_path: Path) -> None:
    client = TestClient(create_app(data_dir=tmp_path, ollama=FakeOllama()))

    # overlap >= chunk_size
    bad_overlap = client.post(
        "/api/documents",
        files={"file": ("p.txt", b"Pressure is 10 MPa.", "text/plain")},
        data={"chunking_strategy": "fixed", "chunk_size": "100", "chunk_overlap": "100"},
    )
    assert bad_overlap.status_code == 422

    # child_chunk_size >= parent_chunk_size
    bad_parent_child = client.post(
        "/api/documents",
        files={"file": ("p.txt", b"Pressure is 10 MPa.", "text/plain")},
        data={
            "chunking_strategy": "parent_child",
            "parent_chunk_size": "200",
            "child_chunk_size": "200",
            "child_overlap": "20",
        },
    )
    assert bad_parent_child.status_code == 422
    assert "parent_chunk_size" in bad_parent_child.json()["detail"]

    # similarity_threshold <= 0 or > 1
    for bad_threshold in ("0.0", "-0.1", "1.2"):
        bad_semantic = client.post(
            "/api/documents",
            files={"file": ("p.txt", b"Pressure is 10 MPa.", "text/plain")},
            data={
                "chunking_strategy": "semantic",
                "similarity_threshold": bad_threshold,
            },
        )
        assert bad_semantic.status_code == 422
        assert "similarity_threshold" in bad_semantic.json()["detail"]

    # window_size < 1 for sentence_window
    bad_window = client.post(
        "/api/documents",
        files={"file": ("p.txt", b"Pressure is 10 MPa.", "text/plain")},
        data={"chunking_strategy": "sentence_window", "window_size": "0"},
    )
    assert bad_window.status_code == 422
    assert "window_size" in bad_window.json()["detail"]

    # invalid context_prompt_mode on rechunk
    valid = client.post(
        "/api/documents",
        files={"file": ("p.txt", b"Pressure is 10 MPa.", "text/plain")},
        data={"chunking_strategy": "fixed"},
    )
    assert valid.status_code == 201
    doc_id = valid.json()["document"]["id"]
    bad_rechunk = client.post(
        f"/api/documents/{doc_id}/rechunk",
        json={"chunking_strategy": "contextual", "context_prompt_mode": "invalid"},
    )
    assert bad_rechunk.status_code == 422


def test_upload_and_rechunk_persist_unit_defaults_and_strategy_params(
    tmp_path: Path,
) -> None:
    content = (
        b"Section 1.1 covers valve specs. "
        b"Maximum pressure is 10 MPa. "
        b"Minimum leakage is 10 mPa. "
        b"Ambient temperature is 80 C."
    )
    client = TestClient(create_app(data_dir=tmp_path, ollama=FakeOllama()))

    # Omitting size/overlap uses token defaults for sliding_window (512 / 256).
    upload = client.post(
        "/api/documents",
        files={"file": ("specs.txt", content, "text/plain")},
        data={"chunking_strategy": "sliding_window", "chunk_unit": "tokens"},
    )
    assert upload.status_code == 201
    doc = upload.json()["document"]
    assert doc["chunk_unit"] == "tokens"
    assert doc["chunk_size"] == 512
    assert doc["chunk_overlap"] == 256
    doc_id = doc["id"]

    # Re-chunk as structure_aware with max_chunk_size and preserve_tables=False
    rechunk_sa = client.post(
        f"/api/documents/{doc_id}/rechunk",
        json={
            "chunking_strategy": "structure_aware",
            "chunk_unit": "chars",
            "max_chunk_size": 1200,
            "preserve_tables": False,
        },
    )
    assert rechunk_sa.status_code == 200
    sa_doc = rechunk_sa.json()["document"]
    assert sa_doc["chunking_strategy"] == "structure_aware"
    assert sa_doc["chunk_size"] == 1200
    assert sa_doc["chunk_overlap"] == 0
    assert sa_doc["chunking_params"] == {
        "max_chunk_size": 1200,
        "preserve_tables": False,
    }

    # Re-chunk as parent_child with explicit child_chunk_size / child_overlap
    rechunk_pc = client.post(
        f"/api/documents/{doc_id}/rechunk",
        json={
            "chunking_strategy": "parent_child",
            "chunk_unit": "chars",
            "parent_chunk_size": 300,
            "child_chunk_size": 65,
            "child_overlap": 10,
        },
    )
    assert rechunk_pc.status_code == 200
    pc_doc = rechunk_pc.json()["document"]
    assert pc_doc["chunk_size"] == 65
    assert pc_doc["chunk_overlap"] == 10
    assert pc_doc["chunking_params"] == {
        "parent_chunk_size": 300,
        "child_chunk_size": 65,
        "child_overlap": 10,
    }

    # Re-chunk as sentence_window ignores stale chunk_size/overlap and persists window_size
    rechunk_sw = client.post(
        f"/api/documents/{doc_id}/rechunk",
        json={
            "chunking_strategy": "sentence_window",
            "window_size": 2,
            "chunk_size": 10,
            "chunk_overlap": 9,
        },
    )
    assert rechunk_sw.status_code == 200
    sw_doc = rechunk_sw.json()["document"]
    assert sw_doc["chunking_params"] == {"window_size": 2}
    assert client.get("/api/documents").json()[0]["chunking_params"] == {"window_size": 2}


def test_inspector_coverage(tmp_path: Path) -> None:
    client = TestClient(create_app(data_dir=tmp_path, ollama=FakeOllama()))
    upload = client.post(
        "/api/documents",
        files={"file": ("sample.txt", b"Pressure is 10 MPa.", "text/plain")},
        data={"chunking_strategy": "fixed", "chunk_size": "100", "chunk_overlap": "10"},
    )
    path = "/api/documents/" + upload.json()["document"]["id"]
    chunk_id = client.get(path + "/chunks").json()[0]["id"]
    assert client.get(path + "/coverage").json() == []
    repo = SQLiteRepository(tmp_path / "rag.sqlite3", tmp_path / "uploads")
    repo.save_chunk_embeddings("example", {chunk_id: [0.2, 0.8]}, target_dimensions=2)
    assert client.get(path + "/coverage").json() == [
        {"model": "example", "target_dimensions": 2, "total": 1}
    ]
    assert client.get("/api/documents/missing/coverage").status_code == 404
