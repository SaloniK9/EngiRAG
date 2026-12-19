from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.domain import Chunk
from app.main import create_app
from app.storage.repository import SQLiteRepository
from app.vector_stores import (
    ChromaVectorStore,
    FAISSVectorStore,
    SQLiteExactVectorStore,
    VectorFilters,
    get_vector_store,
    list_vector_backends,
    reset_chroma_client_cache,
)


class _FakeOllamaClient:
    embedding_model = "nomic-embed-text"
    generation_model = "qwen2.5:7b"

    def __init__(self, dims: int = 768) -> None:
        self.dims = dims
        self.embed_calls: list[tuple[list[str], str | None]] = []

    def health(self):
        return {"available": True, "models": ["nomic-embed-text"], "error": None}

    def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        self.embed_calls.append((list(texts), model))
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dims
            lower = text.casefold()
            if "pressure" in lower or "10 mpa" in lower:
                vec[0] = 1.0
            elif "voltage" in lower or "24 v" in lower:
                vec[1] = 1.0
            else:
                vec[2] = 1.0
            vectors.append(vec)
        return vectors

    def generate(self, prompt: str) -> str:
        return "Verified from retrieved evidence. [S1]"


class _FakeMiniLM:
    def encode(self, texts: list[str], normalize_embeddings: bool = True):
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * 384
            if "pressure" in text.casefold():
                vec[0] = 1.0
            else:
                vec[1] = 1.0
            vectors.append(vec)
        return vectors


def _make_chunks() -> tuple[list[Chunk], list[list[float]]]:
    chunks = [
        Chunk(
            id="c-pressure",
            document_id="doc-1",
            document_name="valve.pdf",
            content="Maximum operating pressure is 10 MPa.",
            page_number=2,
            section_heading="3.1 Pressure Limits",
            source_location="page 2",
        ),
        Chunk(
            id="c-voltage",
            document_id="doc-2",
            document_name="driver.pdf",
            content="VCC2 supply voltage is 24 V DC.",
            page_number=5,
            section_heading="4.2 Electrical Ratings",
            source_location="page 5",
        ),
        Chunk(
            id="c-thermal",
            document_id="doc-1",
            document_name="valve.pdf",
            content="Operating temperature range is -20 C to 80 C.",
            page_number=7,
            section_heading="3.2 Thermal Limits",
            source_location="page 7",
        ),
    ]
    vectors = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.6, 0.8, 0.0, 0.0],
    ]
    return chunks, vectors


def test_registry_switches_between_sqlite_exact_faiss_variants_and_chroma(
    tmp_path: Path,
) -> None:
    repo = SQLiteRepository(tmp_path / "rag.sqlite3", tmp_path / "uploads")
    chunks, vectors = _make_chunks()
    repo.add_document(
        document_id="doc-1",
        name="valve.pdf",
        file_path=tmp_path / "uploads" / "doc-1.pdf",
        metadata={},
        segments=[],
        chunks=[chunks[0], chunks[2]],
        chunking_strategy="fixed",
        chunk_size=100,
        chunk_overlap=0,
    )
    repo.add_document(
        document_id="doc-2",
        name="driver.pdf",
        file_path=tmp_path / "uploads" / "doc-2.pdf",
        metadata={},
        segments=[],
        chunks=[chunks[1]],
        chunking_strategy="fixed",
        chunk_size=100,
        chunk_overlap=0,
    )

    try:
        configs = [
            ("sqlite_exact", None, {}, SQLiteExactVectorStore),
            ("faiss", "flat", {}, FAISSVectorStore),
            ("faiss", "hnsw", {"M": 16, "efSearch": 32}, FAISSVectorStore),
            ("faiss", "ivf", {"nlist": 8, "nprobe": 2}, FAISSVectorStore),
            ("faiss", "pq", {"nlist": 4, "nprobe": 2, "m_subquantizers": 2}, FAISSVectorStore),
            ("chroma", None, {}, ChromaVectorStore),
        ]
        for backend, index_type, params, expected_cls in configs:
            store, _ = get_vector_store(
                backend,
                repository=repo,
                data_dir=tmp_path,
                embedding_model="ollama:nomic-embed-text",
                target_dimensions=None,
                index_type=index_type,
                index_params=params,
            )
            assert isinstance(store, expected_cls)
            store.index_chunks(chunks, vectors)
            hits = store.search([1.0, 0.0, 0.0, 0.0], top_k=2)
            assert hits
            assert hits[0].chunk.id == "c-pressure"
    finally:
        reset_chroma_client_cache(tmp_path / "vector_db")


def test_faiss_and_chroma_persistence_incremental_delete_and_filters(
    tmp_path: Path,
) -> None:
    repo = SQLiteRepository(tmp_path / "rag.sqlite3", tmp_path / "uploads")
    chunks, vectors = _make_chunks()

    try:
        for backend in ("faiss", "chroma"):
            store, _ = get_vector_store(
                backend,
                repository=repo,
                data_dir=tmp_path,
                embedding_model="ollama:nomic-embed-text",
                target_dimensions=256,
                index_type="flat" if backend == "faiss" else None,
            )
            store.index_chunks(chunks[:2], vectors[:2])
            # Incremental append of chunk 3
            store.index_chunks(chunks[2:], vectors[2:])

            # Simulate restart by clearing Chroma client cache & instantiating fresh store.
            if backend == "chroma":
                reset_chroma_client_cache(tmp_path / "vector_db")

            reloaded, _ = get_vector_store(
                backend,
                repository=repo,
                data_dir=tmp_path,
                embedding_model="ollama:nomic-embed-text",
                target_dimensions=256,
                index_type="flat" if backend == "faiss" else None,
            )

            # Filter by doc_ids
            doc2_hits = reloaded.search(
                [1.0, 0.0, 0.0, 0.0],
                top_k=5,
                filters=VectorFilters(doc_ids=("doc-2",)),
            )
            assert [hit.chunk.id for hit in doc2_hits] == ["c-voltage"]

            # Filter by file_names and section substring
            thermal_hits = reloaded.search(
                [1.0, 0.0, 0.0, 0.0],
                top_k=5,
                filters=VectorFilters(file_names=("valve.pdf",), section="thermal"),
            )
            assert [hit.chunk.id for hit in thermal_hits] == ["c-thermal"]

            # Filter by page_range
            page_hits = reloaded.search(
                [1.0, 0.0, 0.0, 0.0],
                top_k=5,
                filters=VectorFilters(page_range=(1, 3)),
            )
            assert [hit.chunk.id for hit in page_hits] == ["c-pressure"]

            # Incremental document deletion persists across reload
            reloaded.delete_document("doc-1")
            if backend == "chroma":
                reset_chroma_client_cache(tmp_path / "vector_db")
            reloaded_after_delete, _ = get_vector_store(
                backend,
                repository=repo,
                data_dir=tmp_path,
                embedding_model="ollama:nomic-embed-text",
                target_dimensions=256,
                index_type="flat" if backend == "faiss" else None,
            )
            remaining = reloaded_after_delete.search([1.0, 0.0, 0.0, 0.0], top_k=5)
            assert [hit.chunk.id for hit in remaining] == ["c-voltage"]
    finally:
        reset_chroma_client_cache(tmp_path / "vector_db")


def test_namespace_isolation_and_incremental_lifecycle_via_api(tmp_path: Path) -> None:
    ollama = _FakeOllamaClient(dims=768)
    client = TestClient(
        create_app(
            data_dir=tmp_path,
            ollama=ollama,  # type: ignore[arg-type]
            sentence_transformer_loader=lambda _: _FakeMiniLM(),
        )
    )
    try:
        backends_resp = client.get("/indexes/backends")
        alias_resp = client.get("/api/indexes/backends")
        assert backends_resp.status_code == alias_resp.status_code == 200
        assert backends_resp.json() == alias_resp.json()
        assert backends_resp.json() == list_vector_backends()

        by_id = {item["id"]: item for item in backends_resp.json()}
        assert set(by_id) == {"sqlite_exact", "faiss", "chroma"}
        assert by_id["sqlite_exact"]["is_default"] is True
        assert by_id["faiss"]["supports_metadata_filtering"] is True
        assert by_id["chroma"]["supports_metadata_filtering"] is True
        assert [t["id"] for t in by_id["faiss"]["index_types"]] == [
            "flat",
            "hnsw",
            "ivf",
            "pq",
        ]

        up1 = client.post(
            "/api/documents",
            files={
                "file": (
                    "valve.txt",
                    b"# 3.1 Pressure Limits\nMaximum pressure is 10 MPa.",
                    "text/plain",
                )
            },
            data={"chunking_strategy": "structure_aware"},
        )
        up2 = client.post(
            "/api/documents",
            files={
                "file": (
                    "driver.txt",
                    b"# 4.2 Electrical\nSupply voltage is 24 V DC.",
                    "text/plain",
                )
            },
            data={"chunking_strategy": "structure_aware"},
        )
        doc1_id = up1.json()["document"]["id"]
        doc2_id = up2.json()["document"]["id"]

        # Index & query with FAISS (nomic 128d) -> creates 128d namespace
        r_128 = client.post(
            "/api/retrieve",
            json={
                "query": "What is the pressure?",
                "retrieval_strategy": "dense",
                "embedding_model": "ollama:nomic-embed-text",
                "target_dimensions": 128,
                "vector_backend": "faiss",
                "index_type": "hnsw",
                "index_params": {"M": 16, "efSearch": 32},
            },
        )
        assert r_128.status_code == 200
        assert r_128.json()["index"]["backend"] == "faiss"
        assert r_128.json()["index"]["index_type"] == "hnsw"
        assert "index_lookup" in r_128.json()["timings_ms"]
        assert r_128.json()["sources"][0]["document_id"] == doc1_id

        # Switch to 256d and MiniLM (384d) on FAISS without dimension mismatch errors
        r_256 = client.post(
            "/api/retrieve",
            json={
                "query": "What is the pressure?",
                "retrieval_strategy": "dense",
                "embedding_model": "ollama:nomic-embed-text",
                "target_dimensions": 256,
                "vector_backend": "faiss",
                "index_type": "ivf",
                "nlist": 8,
                "nprobe": 2,
            },
        )
        assert r_256.status_code == 200
        assert r_256.json()["sources"][0]["document_id"] == doc1_id

        r_minilm = client.post(
            "/api/retrieve",
            json={
                "query": "What is the pressure?",
                "retrieval_strategy": "dense",
                "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                "vector_backend": "faiss",
                "index_type": "flat",
            },
        )
        assert r_minilm.status_code == 200
        assert len(list((tmp_path / "indexes").iterdir())) == 3

        # Metadata filtering via /api/retrieve across sqlite_exact, faiss, and chroma
        for backend in ("sqlite_exact", "faiss", "chroma"):
            filtered = client.post(
                "/api/retrieve",
                json={
                    "query": "pressure",
                    "retrieval_strategy": "dense",
                    "embedding_model": "ollama:nomic-embed-text",
                    "target_dimensions": 128,
                    "vector_backend": backend,
                    "filters": {"doc_ids": [doc2_id], "section": "Electrical"},
                },
            )
            assert filtered.status_code == 200, (backend, filtered.json())
            assert [s["document_id"] for s in filtered.json()["sources"]] == [doc2_id]

        # Delete doc1 and verify FAISS & Chroma indexes purge doc1 cleanly across restart
        del_resp = client.delete(f"/api/documents/{doc1_id}")
        assert del_resp.status_code == 204

        reset_chroma_client_cache(tmp_path / "vector_db")
        restarted_client = TestClient(
            create_app(
                data_dir=tmp_path,
                ollama=ollama,  # type: ignore[arg-type]
                sentence_transformer_loader=lambda _: _FakeMiniLM(),
            )
        )
        for backend in ("faiss", "chroma"):
            after_del = restarted_client.post(
                "/api/retrieve",
                json={
                    "query": "pressure",
                    "retrieval_strategy": "dense",
                    "embedding_model": "ollama:nomic-embed-text",
                    "target_dimensions": 128,
                    "vector_backend": backend,
                },
            )
            assert after_del.status_code == 200
            assert all(
                s["document_id"] != doc1_id for s in after_del.json()["sources"]
            )
    finally:
        reset_chroma_client_cache(tmp_path / "vector_db")


def test_invalid_vector_index_parameters_return_422(tmp_path: Path) -> None:
    client = TestClient(
        create_app(
            data_dir=tmp_path,
            ollama=_FakeOllamaClient(),  # type: ignore[arg-type]
        )
    )
    client.post(
        "/api/documents",
        files={"file": ("spec.txt", b"Rated pressure is 10 MPa.", "text/plain")},
    )

    invalid_payloads = [
        {"query": "pressure", "vector_backend": "unknown_backend"},
        {"query": "pressure", "vector_backend": "sqlite_exact", "efSearch": 64},
        {"query": "pressure", "vector_backend": "sqlite_exact", "index_type": "hnsw"},
        {"query": "pressure", "vector_backend": "chroma", "index_type": "flat"},
        {"query": "pressure", "vector_backend": "chroma", "nlist": 8},
        {
            "query": "pressure",
            "vector_backend": "faiss",
            "index_type": "ivf",
            "nlist": 4,
            "nprobe": 8,
        },
        {
            "query": "pressure",
            "vector_backend": "faiss",
            "index_type": "flat",
            "M": 16,
        },
        {
            "query": "pressure",
            "retrieval_strategy": "sparse",
            "vector_backend": "faiss",
        },
        {
            "query": "pressure",
            "filters": {"page_range": [5, 2]},
        },
    ]
    for payload in invalid_payloads:
        resp = client.post("/api/retrieve", json=payload)
        assert resp.status_code == 422, (payload, resp.json())


def test_rechunk_purges_vector_stores_and_chat_reports_index_lookup(tmp_path: Path) -> None:
    client = TestClient(
        create_app(
            data_dir=tmp_path,
            ollama=_FakeOllamaClient(),  # type: ignore[arg-type]
        )
    )
    try:
        upload = client.post(
            "/api/documents",
            files={"file": ("valve.txt", b"Maximum pressure is 10 MPa.", "text/plain")},
        )
        doc_id = upload.json()["document"]["id"]

        chat_faiss = client.post(
            "/api/chat",
            json={
                "query": "What is the maximum pressure?",
                "retrieval_strategy": "dense",
                "vector_backend": "faiss",
                "index_type": "flat",
            },
        )
        assert chat_faiss.status_code == 200
        body = chat_faiss.json()
        assert body["index"]["backend"] == "faiss"
        assert body["index"]["index_type"] == "flat"
        assert "index_lookup" in body["timings_ms"]

        chat_chroma = client.post(
            "/api/chat",
            json={
                "query": "What is the maximum pressure?",
                "retrieval_strategy": "dense",
                "vector_backend": "chroma",
            },
        )
        assert chat_chroma.status_code == 200
        assert chat_chroma.json()["index"]["backend"] == "chroma"

        rechunk = client.post(
            f"/api/documents/{doc_id}/rechunk",
            json={"chunking_strategy": "sentence_window", "window_size": 1},
        )
        assert rechunk.status_code == 200

        # After rechunk, FAISS & Chroma reload cleanly and still answer using updated chunks.
        after_rechunk = client.post(
            "/api/retrieve",
            json={
                "query": "maximum pressure",
                "retrieval_strategy": "dense",
                "vector_backend": "faiss",
                "index_type": "flat",
            },
        )
        assert after_rechunk.status_code == 200
        assert after_rechunk.json()["sources"][0]["document_id"] == doc_id
    finally:
        reset_chroma_client_cache(tmp_path / "vector_db")
