import math
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.domain import Chunk
from app.embeddings import (
    BaseEmbedder,
    EMBEDDING_MODEL_SPECS,
    EmbeddingUnavailableError,
    OllamaUnavailableError,
    get_embedder,
    list_embedding_models,
    register_embedder,
    truncate_and_normalize,
)
from app.embeddings.registry import CUSTOM_EMBEDDER_FACTORIES
from app.main import create_app
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.sparse import SparseRetriever
from app.storage.repository import SQLiteRepository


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
            if "10 MPa" in text or "pressure" in text.casefold():
                vec[0] = 3.0
                vec[1] = 4.0
            else:
                vec[2] = 5.0
                vec[130] = 12.0
            vectors.append(vec)
        return vectors

    def generate(self, prompt: str) -> str:
        return "Pressure rating is 10 MPa. [S1]"


class _FakeSentenceTransformerModel:
    def __init__(self, dims: int = 384) -> None:
        self.dims = dims
        self.encode_calls: list[list[str]] = []

    def encode(self, texts: list[str], normalize_embeddings: bool = True):
        self.encode_calls.append(list(texts))
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dims
            if "10 MPa" in text or "pressure" in text.casefold():
                vec[0] = 1.0
            else:
                vec[1] = 1.0
            vectors.append(vec)
        return vectors


def _fake_splade(texts: list[str]) -> list[dict[str, float]]:
    results: list[dict[str, float]] = []
    for text in texts:
        weights: dict[str, float] = {}
        if "10 MPa" in text:
            weights["10"] = 1.2
            weights["mpa"] = 2.0
        if "pressure" in text.casefold():
            weights["pressure"] = 1.8
        if "temperature" in text.casefold():
            weights["temperature"] = 1.5
        results.append(weights or {"general": 0.1})
    return results


def test_registry_switches_between_ollama_sentence_transformers_and_splade() -> None:
    ollama = _FakeOllamaClient()
    st_model = _FakeSentenceTransformerModel(dims=384)

    nomic = get_embedder(
        "ollama:nomic-embed-text",
        target_dimensions=256,
        ollama_client=ollama,  # type: ignore[arg-type]
    )
    assert nomic.model_id == "ollama:nomic-embed-text"
    assert nomic.embedding_type == "matryoshka"
    assert nomic.dimensions == 256
    nomic_vec = nomic.embed_query("pressure 10 MPa")
    assert len(nomic_vec) == 256

    mxbai = get_embedder("ollama:mxbai-embed-large", ollama_client=ollama)  # type: ignore[arg-type]
    assert mxbai.embedding_type == "dense"
    assert mxbai.dimensions == 1024
    mxbai.embed_query("pressure")
    assert ollama.embed_calls[-1][1] == "mxbai-embed-large"

    minilm = get_embedder(
        "sentence-transformers/all-MiniLM-L6-v2",
        sentence_transformer_loader=lambda _: st_model,
    )
    assert minilm.model_id == "sentence-transformers/all-MiniLM-L6-v2"
    assert minilm.embedding_type == "dense"
    assert minilm.dimensions == 384
    assert len(minilm.embed_query("pressure")) == 384
    assert len(st_model.encode_calls) == 1

    splade = get_embedder(
        "naver/splade-cocondenser-ensembledistil",
        splade_encode_fn=_fake_splade,
    )
    assert splade.model_id == "naver/splade-cocondenser-ensembledistil"
    assert splade.embedding_type == "sparse"
    sparse_vec = splade.embed_query("10 MPa pressure")
    assert isinstance(sparse_vec, dict)
    assert sparse_vec["mpa"] == 2.0


def test_matryoshka_truncation_and_l2_renormalization_accuracy() -> None:
    raw = [3.0, 4.0, 12.0, 84.0]
    truncated = truncate_and_normalize(raw, 2)

    assert len(truncated) == 2
    assert math.isclose(truncated[0], 0.6, rel_tol=1e-9)
    assert math.isclose(truncated[1], 0.8, rel_tol=1e-9)
    norm = math.sqrt(sum(v * v for v in truncated))
    assert math.isclose(norm, 1.0, rel_tol=1e-9)

    with pytest.raises(ValueError, match="fewer than"):
        truncate_and_normalize([1.0, 2.0], 4)


def test_sparse_retriever_dot_product_and_hybrid_rrf_fusion() -> None:
    chunks = [
        Chunk(id="c1", document_id="d", document_name="a.txt", content="10 MPa pressure"),
        Chunk(id="c2", document_id="d", document_name="a.txt", content="80 C temperature"),
    ]
    sparse_results = SparseRetriever(_fake_splade).retrieve("10 MPa pressure", chunks, 2)
    assert sparse_results[0].chunk.id == "c1"
    assert sparse_results[0].score > sparse_results[1].score

    fused = HybridRetriever().fuse([sparse_results, sparse_results], 2)
    assert fused[0].chunk.id == "c1"


def test_sqlite_embedding_cache_isolates_models_and_target_dimensions(
    tmp_path: Path,
) -> None:
    # Verify legacy table without target_dimensions migrates cleanly.
    db_path = tmp_path / "rag.sqlite3"
    uploads = tmp_path / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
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
            CREATE TABLE chunk_embeddings (
                chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
                model TEXT NOT NULL,
                vector_json TEXT NOT NULL,
                dimensions INTEGER NOT NULL,
                PRIMARY KEY (chunk_id, model)
            );
            """
        )

    repo = SQLiteRepository(db_path, uploads)
    chunk = Chunk(
        id="chunk-1",
        document_id="doc-1",
        document_name="spec.txt",
        content="Rated pressure is 10 MPa.",
        source_location="document body",
    )
    repo.add_document(
        document_id="doc-1",
        name="spec.txt",
        file_path=uploads / "doc-1.txt",
        metadata={},
        segments=[],
        chunks=[chunk],
        chunking_strategy="fixed",
        chunk_size=100,
        chunk_overlap=0,
    )

    repo.save_chunk_embeddings(
        "ollama:nomic-embed-text",
        {"chunk-1": [1.0, 0.0]},
        target_dimensions=128,
        embedding_type="matryoshka",
    )
    repo.save_chunk_embeddings(
        "ollama:nomic-embed-text",
        {"chunk-1": [0.0, 1.0, 0.0, 0.0]},
        target_dimensions=256,
        embedding_type="matryoshka",
    )
    repo.save_chunk_embeddings(
        "sentence-transformers/all-MiniLM-L6-v2",
        {"chunk-1": [0.5, 0.5]},
        target_dimensions=None,
        embedding_type="dense",
    )
    repo.save_chunk_embeddings(
        "naver/splade-cocondenser-ensembledistil",
        {"chunk-1": {"mpa": 2.0}},
        target_dimensions=None,
        embedding_type="sparse",
    )

    assert repo.get_chunk_embeddings("ollama:nomic-embed-text", ["chunk-1"], 128) == {
        "chunk-1": [1.0, 0.0]
    }
    assert repo.get_chunk_embeddings("ollama:nomic-embed-text", ["chunk-1"], 256) == {
        "chunk-1": [0.0, 1.0, 0.0, 0.0]
    }
    assert repo.get_chunk_embeddings(
        "sentence-transformers/all-MiniLM-L6-v2", ["chunk-1"]
    ) == {"chunk-1": [0.5, 0.5]}
    assert repo.get_chunk_embeddings(
        "naver/splade-cocondenser-ensembledistil", ["chunk-1"]
    ) == {"chunk-1": {"mpa": 2.0}}


def test_embeddings_models_endpoint_and_target_dimensions_validation(
    tmp_path: Path,
) -> None:
    ollama = _FakeOllamaClient()
    st_model = _FakeSentenceTransformerModel(dims=384)
    client = TestClient(
        create_app(
            data_dir=tmp_path,
            ollama=ollama,  # type: ignore[arg-type]
            sentence_transformer_loader=lambda _: st_model,
            splade_encode_fn=_fake_splade,
        )
    )

    models_resp = client.get("/embeddings/models")
    alias_resp = client.get("/api/embeddings/models")
    assert models_resp.status_code == alias_resp.status_code == 200
    assert models_resp.json() == alias_resp.json()

    models = {item["id"]: item for item in models_resp.json()}
    assert models["ollama:nomic-embed-text"]["supports_matryoshka"] is True
    assert models["ollama:nomic-embed-text"]["allowed_dimensions"] == [128, 256, 512, 768]
    assert models["ollama:nomic-embed-text"]["embedding_type"] == "matryoshka"
    assert models["ollama:mxbai-embed-large"]["supports_matryoshka"] is False
    assert models["ollama:mxbai-embed-large"]["allowed_dimensions"] is None
    assert models["naver/splade-cocondenser-ensembledistil"]["embedding_type"] == "sparse"

    client.post(
        "/api/documents",
        files={"file": ("spec.txt", b"Rated pressure is 10 MPa.", "text/plain")},
    )

    # Non-Matryoshka model with target_dimensions -> 422
    non_matryoshka = client.post(
        "/api/chat",
        json={
            "query": "What is the pressure?",
            "retrieval_strategy": "dense",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "target_dimensions": 256,
        },
    )
    assert non_matryoshka.status_code == 422
    assert "does not support target_dimensions" in non_matryoshka.json()["detail"]

    # Matryoshka model with disallowed dimension -> 422
    bad_dim = client.post(
        "/api/chat",
        json={
            "query": "What is the pressure?",
            "retrieval_strategy": "dense",
            "embedding_model": "ollama:nomic-embed-text",
            "target_dimensions": 300,
        },
    )
    assert bad_dim.status_code == 422
    assert "allowed_dimensions" in bad_dim.json()["detail"] or "Allowed" in bad_dim.json()["detail"]

    # Valid Matryoshka query + retrieve endpoint
    matryoshka_chat = client.post(
        "/api/chat",
        json={
            "query": "What is the pressure?",
            "retrieval_strategy": "dense",
            "embedding_model": "ollama:nomic-embed-text",
            "target_dimensions": 256,
        },
    )
    assert matryoshka_chat.status_code == 200
    assert matryoshka_chat.json()["models"]["embedding"] == "ollama:nomic-embed-text"
    assert matryoshka_chat.json()["models"]["target_dimensions"] == 256

    # Valid SentenceTransformer and SPLADE retrieve calls
    st_retrieve = client.post(
        "/retrieve",
        json={
            "query": "What is the pressure?",
            "retrieval_strategy": "dense",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        },
    )
    assert st_retrieve.status_code == 200
    assert st_retrieve.json()["models"]["embedding"] == "sentence-transformers/all-MiniLM-L6-v2"

    splade_retrieve = client.post(
        "/api/retrieve",
        json={
            "query": "10 MPa pressure",
            "retrieval_strategy": "sparse",
            "embedding_model": "naver/splade-cocondenser-ensembledistil",
        },
    )
    assert splade_retrieve.status_code == 200
    assert splade_retrieve.json()["models"]["embedding_type"] == "sparse"


def test_explicit_errors_when_ollama_or_local_model_cannot_load(tmp_path: Path) -> None:
    class OfflineOllama(_FakeOllamaClient):
        def embed(self, texts, model=None):
            raise OllamaUnavailableError("Ollama is offline")

    def broken_local_loader(model_id: str):
        raise RuntimeError(f"missing weights for {model_id}")

    def broken_splade(texts: list[str]):
        raise EmbeddingUnavailableError("SPLADE weights unavailable")

    client = TestClient(
        create_app(
            data_dir=tmp_path,
            ollama=OfflineOllama(),  # type: ignore[arg-type]
            sentence_transformer_loader=broken_local_loader,
            splade_encode_fn=broken_splade,
        )
    )
    client.post(
        "/api/documents",
        files={"file": ("spec.txt", b"Rated pressure is 10 MPa.", "text/plain")},
    )

    ollama_err = client.post(
        "/api/retrieve",
        json={"query": "pressure", "retrieval_strategy": "dense", "embedding_model": "ollama:nomic-embed-text"},
    )
    assert ollama_err.status_code == 503
    assert "offline" in ollama_err.json()["detail"].lower()

    st_err = client.post(
        "/api/retrieve",
        json={
            "query": "pressure",
            "retrieval_strategy": "dense",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        },
    )
    assert st_err.status_code == 503
    assert "missing weights" in st_err.json()["detail"]

    splade_err = client.post(
        "/api/retrieve",
        json={
            "query": "pressure",
            "retrieval_strategy": "sparse",
            "embedding_model": "naver/splade-cocondenser-ensembledistil",
        },
    )
    assert splade_err.status_code == 503
    assert "SPLADE" in splade_err.json()["detail"]


def test_custom_embedder_hook_registration() -> None:
    class _DummyMultiVectorEmbedder(BaseEmbedder):
        model_id = "test/colbert-hook"
        embedding_type = "multi_vector"
        dimensions = 4

        def embed_texts(self, texts: list[str]):
            return [[[1.0, 0.0, 0.0, 0.0]] for _ in texts]

        def score(self, query_embedding, document_embedding) -> float:
            return sum(
                max(sum(q * d for q, d in zip(q_tok, d_tok)) for d_tok in document_embedding)
                for q_tok in query_embedding
            )

    register_embedder(
        "test/colbert-hook",
        {
            "label": "Test ColBERT",
            "provider": "custom",
            "embedding_type": "multi_vector",
            "default_dimensions": 4,
            "supports_matryoshka": False,
            "allowed_dimensions": None,
            "description": "Extensible hook test.",
        },
        lambda **_: _DummyMultiVectorEmbedder(),
    )
    try:
        embedder = get_embedder("test/colbert-hook")
        assert embedder.embedding_type == "multi_vector"
        assert embedder.embed_query("test") == [[1.0, 0.0, 0.0, 0.0]]
        assert any(item["id"] == "test/colbert-hook" for item in list_embedding_models())
    finally:
        EMBEDDING_MODEL_SPECS.pop("test/colbert-hook", None)
        CUSTOM_EMBEDDER_FACTORIES.pop("test/colbert-hook", None)


def test_dense_sparse_rrf_fusion_and_multi_vector_api_retrieve(tmp_path: Path) -> None:
    ollama = _FakeOllamaClient()
    st_model = _FakeSentenceTransformerModel(dims=384)
    client = TestClient(
        create_app(
            data_dir=tmp_path,
            ollama=ollama,  # type: ignore[arg-type]
            sentence_transformer_loader=lambda _: st_model,
            splade_encode_fn=_fake_splade,
        )
    )
    client.post(
        "/api/documents",
        files={"file": ("spec.txt", b"Rated pressure is 10 MPa.", "text/plain")},
    )
    client.post(
        "/api/documents",
        files={"file": ("temp.txt", b"Operating temperature is 80 C.", "text/plain")},
    )

    dense_sparse = client.post(
        "/api/retrieve",
        json={
            "query": "10 MPa pressure",
            "retrieval_strategy": "dense_sparse",
            "embedding_model": "ollama:nomic-embed-text",
            "target_dimensions": 128,
        },
    )
    assert dense_sparse.status_code == 200
    body = dense_sparse.json()
    assert body["models"]["embedding"] == "ollama:nomic-embed-text"
    assert body["models"]["target_dimensions"] == 128
    assert body["models"]["sparse_embedding"] == "naver/splade-cocondenser-ensembledistil"
    assert body["sources"][0]["document_name"] == "spec.txt"

    hybrid_with_sparse = client.post(
        "/api/chat",
        json={
            "query": "10 MPa pressure",
            "retrieval_strategy": "hybrid",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "sparse_model": "naver/splade-cocondenser-ensembledistil",
        },
    )
    assert hybrid_with_sparse.status_code == 200
    assert hybrid_with_sparse.json()["models"]["sparse_embedding"] == (
        "naver/splade-cocondenser-ensembledistil"
    )

    bad_sparse = client.post(
        "/api/retrieve",
        json={
            "query": "pressure",
            "retrieval_strategy": "hybrid",
            "sparse_model": "ollama:nomic-embed-text",
        },
    )
    assert bad_sparse.status_code == 422

    # Verify cache isolation across (model_id, target_dimensions) via API calls.
    calls_before = len(ollama.embed_calls)
    client.post(
        "/api/retrieve",
        json={
            "query": "10 MPa pressure",
            "retrieval_strategy": "dense",
            "embedding_model": "ollama:nomic-embed-text",
            "target_dimensions": 128,
        },
    )
    # Only query should be embedded because chunk embeddings for 128d are cached.
    assert len(ollama.embed_calls) == calls_before + 1

    # Different target_dimensions (256d) must miss cache and embed chunks too.
    client.post(
        "/api/retrieve",
        json={
            "query": "10 MPa pressure",
            "retrieval_strategy": "dense",
            "embedding_model": "ollama:nomic-embed-text",
            "target_dimensions": 256,
        },
    )
    assert len(ollama.embed_calls) == calls_before + 3

    # Registered multi_vector embedder works through /api/retrieve without caller changes.
    class _ColBERTTestEmbedder(BaseEmbedder):
        model_id = "test/colbert-api"
        embedding_type = "multi_vector"
        dimensions = 2

        def embed_texts(self, texts: list[str]):
            return [
                [[1.0, 0.0]] if "10 MPa" in text or "pressure" in text.casefold() else [[0.0, 1.0]]
                for text in texts
            ]

        def score(self, query_embedding, document_embedding) -> float:
            return sum(
                max(sum(q * d for q, d in zip(q_tok, d_tok)) for d_tok in document_embedding)
                for q_tok in query_embedding
            )

    register_embedder(
        "test/colbert-api",
        {
            "label": "ColBERT API Test",
            "provider": "custom",
            "embedding_type": "multi_vector",
            "default_dimensions": 2,
            "supports_matryoshka": False,
            "allowed_dimensions": None,
            "description": "Multi-vector hook test.",
        },
        lambda **_: _ColBERTTestEmbedder(),
    )
    try:
        mv_resp = client.post(
            "/api/retrieve",
            json={
                "query": "pressure",
                "retrieval_strategy": "dense",
                "embedding_model": "test/colbert-api",
            },
        )
        assert mv_resp.status_code == 200
        assert mv_resp.json()["models"]["embedding_type"] == "multi_vector"
        assert mv_resp.json()["sources"][0]["document_name"] == "spec.txt"
    finally:
        EMBEDDING_MODEL_SPECS.pop("test/colbert-api", None)
        CUSTOM_EMBEDDER_FACTORIES.pop("test/colbert-api", None)
