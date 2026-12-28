from collections.abc import Callable
import hashlib
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.chunking import (
    ChunkUnit,
    ChunkingStrategy,
    expand_retrieved_context,
    get_chunker,
    list_chunking_strategies,
    resolve_chunking_config,
)
from app.config import (
    DATABASE_PATH,
    EMBEDDING_MODEL,
    GENERATION_PROVIDER,
    GENERATION_MODEL,
    GEMINI_MODEL,
    MAX_UPLOAD_BYTES,
    OLLAMA_BASE_URL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
    get_ollama_timeout_seconds,
)
from app.domain import Chunk, DocumentSegment, SearchResult
from app.embeddings import (
    BaseEmbedder,
    EmbeddingUnavailableError,
    OllamaClient,
    OllamaUnavailableError,
    get_embedder,
    list_embedding_models,
    validate_embedding_selection,
)
from app.ingestion.parser import DocumentParsingError, parse_document
from app.generation.openai_client import OpenAIHybridClient
from app.generation import (
    GeminiClient,
    GeminiUnavailableError,
    GenerationFormatError,
    ResolvedGenerationConfig,
    VerifierUnavailableError,
    get_faithfulness_verifier,
    get_generator,
    list_generation_options,
    resolve_generation_config,
)
from app.query_transforms import (
    TransformedQuery,
    get_query_transformer,
    list_query_transform_strategies,
    resolve_query_transform_config,
)
from app.rag.agentic import route_query
from app.rag.naive import build_prompt
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.dense import DenseRetriever
from app.retrieval.ensemble import EnsembleRetriever
from app.retrieval.graph import GraphRetriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.iterative import IterativeRetriever
from app.retrieval.mmr import MMRRetriever
from app.retrieval.multi_vector import MultiVectorRetriever, generate_chunk_representations
from app.retrieval.options import (
    ResolvedPostRetrievalConfig,
    ResolvedRetrievalParams,
    list_retrieval_options,
    resolve_post_retrieval_config,
    resolve_retrieval_params,
)
from app.retrieval.post_retrieval import (
    RankedItemMetadata,
    RerankerUnavailableError,
    apply_post_retrieval_pipeline,
)
from app.retrieval.self_query import SelfQueryExtractor
from app.retrieval.sparse import SparseRetriever
from app.storage.repository import SQLiteRepository
from app.vector_stores import (
    BaseVectorStore,
    ResolvedVectorStoreConfig,
    VectorFilters,
    VectorStoreUnavailableError,
    get_vector_store,
    list_vector_backends,
    matches_filters,
    normalize_filters,
    purge_document_from_vector_stores,
    resolve_vector_store_config,
)

RetrievalStrategy = Literal[
    "bm25",
    "dense",
    "sparse",
    "hybrid",
    "dense_sparse",
    "rerank",
    "mmr",
    "self_query",
    "multi_vector",
    "ensemble",
    "iterative",
    "agentic",
    "graph",
]


class MetadataFiltersRequest(BaseModel):
    doc_ids: list[str] | None = None
    file_names: list[str] | None = None
    section: str | None = None
    page_range: list[int] | None = None


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    retrieval_strategy: RetrievalStrategy = "bm25"
    top_k: int = Field(default=5, ge=1, le=20)
    embedding_model: str | None = None
    target_dimensions: int | None = None
    sparse_model: str | None = None
    vector_backend: str | None = None
    index_type: str | None = None
    index_params: dict[str, Any] | None = None
    M: int | None = None
    efSearch: int | None = None
    nlist: int | None = None
    nprobe: int | None = None
    m_subquantizers: int | None = None
    filters: MetadataFiltersRequest | None = None
    doc_ids: list[str] | None = None
    file_names: list[str] | None = None
    section: str | None = None
    page_range: list[int] | None = None
    query_transform: str | None = None
    transform_params: dict[str, Any] | None = None
    num_queries: int | None = None
    max_sub_queries: int | None = None
    retrieval_params: dict[str, Any] | None = None
    fetch_k: int | None = None
    lambda_mult: float | None = None
    ensemble_retrievers: list[str] | None = None
    ensemble_weights: list[float] | None = None
    max_steps: int | None = None
    reranker: str | None = None
    rerank_model: str | None = None
    compressor: str | None = None
    max_context_tokens: int | None = None
    deduplicate: bool | None = None
    ordering: str | None = None
    prompt_template: str | None = None
    generation_model: str | None = None
    temperature: float | None = None
    context_window_tokens: int | None = None
    faithfulness_verifier: str | None = None
    faithfulness_threshold: float | None = None


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    retrieval_strategy: RetrievalStrategy = "dense"
    top_k: int = Field(default=5, ge=1, le=20)
    embedding_model: str | None = None
    target_dimensions: int | None = None
    sparse_model: str | None = None
    vector_backend: str | None = None
    index_type: str | None = None
    index_params: dict[str, Any] | None = None
    M: int | None = None
    efSearch: int | None = None
    nlist: int | None = None
    nprobe: int | None = None
    m_subquantizers: int | None = None
    filters: MetadataFiltersRequest | None = None
    doc_ids: list[str] | None = None
    file_names: list[str] | None = None
    section: str | None = None
    page_range: list[int] | None = None
    query_transform: str | None = None
    transform_params: dict[str, Any] | None = None
    num_queries: int | None = None
    max_sub_queries: int | None = None
    retrieval_params: dict[str, Any] | None = None
    fetch_k: int | None = None
    lambda_mult: float | None = None
    ensemble_retrievers: list[str] | None = None
    ensemble_weights: list[float] | None = None
    max_steps: int | None = None
    reranker: str | None = None
    rerank_model: str | None = None
    compressor: str | None = None
    max_context_tokens: int | None = None
    deduplicate: bool | None = None
    ordering: str | None = None
    prompt_template: str | None = None
    generation_model: str | None = None
    temperature: float | None = None
    context_window_tokens: int | None = None
    faithfulness_verifier: str | None = None
    faithfulness_threshold: float | None = None


class RechunkRequest(BaseModel):
    chunking_strategy: ChunkingStrategy = "fixed"
    chunk_unit: ChunkUnit = "chars"
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    overlap: int | None = None
    max_chunk_size: int | None = None
    preserve_tables: bool | None = None
    similarity_threshold: float | None = None
    parent_chunk_size: int | None = None
    child_chunk_size: int | None = None
    child_overlap: int | None = None
    window_size: int | None = None
    context_prompt_mode: str | None = None
    generate_multi_vector: bool = False


def create_app(
    data_dir: Path | None = None,
    repository: SQLiteRepository | None = None,
    ollama: OllamaClient | None = None,
    sentence_transformer_loader: Callable[[str], Any] | None = None,
    splade_encode_fn: Callable[[list[str]], list[dict[str, float]]] | None = None,
    cross_encoder_loader: Callable[[str], Any] | None = None,
    cross_encoder_predict_fn: Callable[[list[tuple[str, str]]], list[float]] | None = None,
    multi_vector_generator: Callable[[Chunk], list[str]] | None = None,
    hhem_model_loader: Callable[[str], Any] | None = None,
    hhem_score_fn: Callable[[list[tuple[str, str]]], list[float]] | None = None,
    generation_provider: str | None = None,
    gemini: GeminiClient | None = None,
) -> FastAPI:
    resolved_data_dir = data_dir or DATABASE_PATH.parent
    repo = repository or SQLiteRepository(
        resolved_data_dir / "rag.sqlite3",
        resolved_data_dir / "uploads",
    )
    model_client = ollama or OllamaClient(
        OLLAMA_BASE_URL,
        EMBEDDING_MODEL,
        GENERATION_MODEL,
        timeout=get_ollama_timeout_seconds(),
    )
    resolved_generation_provider = generation_provider or GENERATION_PROVIDER
    if resolved_generation_provider not in {"ollama", "gemini", "openai"}:
        raise ValueError("RAG_GENERATION_PROVIDER must be 'ollama', 'gemini', or 'openai'.")
    if resolved_generation_provider == "openai" and ollama is None:
        model_client = OpenAIHybridClient(
            model_client,
            api_key=OPENAI_API_KEY,
            model=OPENAI_MODEL,
            base_url=OPENAI_BASE_URL,
            timeout=get_ollama_timeout_seconds(),
        )
    gemini_client = (
        gemini
        or (GeminiClient(GEMINI_MODEL) if resolved_generation_provider == "gemini" else None)
    )
    configured_generation_model = (
        gemini_client.model
        if resolved_generation_provider == "gemini" and gemini_client is not None
        else model_client.generation_model
    )
    application = FastAPI(
        title="Engineering RAG",
        version="0.1.0",
        description="Local engineering retrieval experiments and evidence review.",
    )
    application.state.repository = repo
    application.state.ollama = model_client
    application.state.gemini = gemini_client
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

    @application.get("/api/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "ollama": model_client.health(),
            "configured_models": {
                "embedding": model_client.embedding_model,
                "generation": configured_generation_model,
            },
            "generation_provider": resolved_generation_provider,
        }

    @application.get("/api/chunking/strategies")
    @application.get("/chunking/strategies")
    def chunking_strategies() -> list[dict[str, object]]:
        return list_chunking_strategies()

    @application.get("/api/embeddings/models")
    @application.get("/embeddings/models")
    def embedding_models() -> list[dict[str, object]]:
        return list_embedding_models()

    @application.get("/api/indexes/backends")
    @application.get("/indexes/backends")
    def index_backends() -> list[dict[str, object]]:
        return list_vector_backends()

    @application.get("/api/query-transforms/strategies")
    @application.get("/query-transforms/strategies")
    def query_transform_strategies() -> list[dict[str, object]]:
        return list_query_transform_strategies()

    @application.get("/api/retrieval/options")
    @application.get("/retrieval/options")
    def retrieval_options() -> dict[str, object]:
        return list_retrieval_options()

    @application.get("/api/generation/options")
    @application.get("/generation/options")
    def generation_options() -> dict[str, object]:
        health_info = model_client.health()
        available_models = (
            health_info.get("models")
            if isinstance(health_info, dict) and health_info.get("available")
            else None
        )
        return list_generation_options(
            configured_generation_model=configured_generation_model,
            available_ollama_models=(
                list(available_models)
                if resolved_generation_provider == "ollama"
                and isinstance(available_models, list)
                else []
            ),
        )

    @application.post("/api/documents", status_code=201)
    async def upload_document(
        file: UploadFile = File(...),
        chunking_strategy: ChunkingStrategy = Form("fixed"),
        chunk_unit: ChunkUnit = Form("chars"),
        chunk_size: int | None = Form(default=None),
        chunk_overlap: int | None = Form(default=None),
        overlap: int | None = Form(default=None),
        max_chunk_size: int | None = Form(default=None),
        preserve_tables: bool | None = Form(default=None),
        similarity_threshold: float | None = Form(default=None),
        parent_chunk_size: int | None = Form(default=None),
        child_chunk_size: int | None = Form(default=None),
        child_overlap: int | None = Form(default=None),
        window_size: int | None = Form(default=None),
        context_prompt_mode: str | None = Form(default=None),
        generate_multi_vector: bool = Form(default=False),
    ) -> dict[str, object]:
        name = Path(file.filename or "").name
        file_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
            )
        document_id = str(uuid.uuid4())
        segments, metadata, chunks, resolved = _parse_and_chunk(
            document_id=document_id,
            name=name,
            file_bytes=file_bytes,
            ollama=model_client,
            chunking_strategy=chunking_strategy,
            chunk_unit=chunk_unit,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            overlap=overlap,
            max_chunk_size=max_chunk_size,
            preserve_tables=preserve_tables,
            similarity_threshold=similarity_threshold,
            parent_chunk_size=parent_chunk_size,
            child_chunk_size=child_chunk_size,
            child_overlap=child_overlap,
            window_size=window_size,
            context_prompt_mode=context_prompt_mode,
        )

        try:
            multi_vector_rows = (
                generate_chunk_representations(
                    chunks,
                    ollama=model_client,
                    generator_fn=multi_vector_generator,
                )
                if generate_multi_vector
                else []
            )
        except OllamaUnavailableError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

        content_hash = hashlib.sha256(file_bytes).hexdigest()
        file_path = repo.uploads_dir / f"{document_id}{Path(name).suffix.lower()}"
        file_path.write_bytes(file_bytes)
        try:
            document = repo.add_document(
                document_id=document_id,
                name=name,
                file_path=file_path,
                metadata={**metadata, "sha256": content_hash},
                segments=segments,
                chunks=chunks,
                chunking_strategy=resolved.strategy,
                chunk_size=resolved.chunk_size,
                chunk_overlap=resolved.chunk_overlap,
                chunk_unit=resolved.chunk_unit,
                chunking_params=resolved.persisted_params,
            )
            if multi_vector_rows:
                repo.save_chunk_representations(multi_vector_rows)
        except (OSError, sqlite3.Error):
            file_path.unlink(missing_ok=True)
            raise
        return {"document": document}

    @application.post("/api/documents/{document_id}/rechunk")
    def rechunk_document(
        document_id: str,
        request: RechunkRequest,
    ) -> dict[str, object]:
        existing = repo.get_document(document_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        file_path = repo.get_document_file_path(document_id)
        if file_path is None or not file_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Stored document source file was not found.",
            )
        file_bytes = file_path.read_bytes()
        segments, _, chunks, resolved = _parse_and_chunk(
            document_id=document_id,
            name=str(existing["name"]),
            file_bytes=file_bytes,
            ollama=model_client,
            chunking_strategy=request.chunking_strategy,
            chunk_unit=request.chunk_unit,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            overlap=request.overlap,
            max_chunk_size=request.max_chunk_size,
            preserve_tables=request.preserve_tables,
            similarity_threshold=request.similarity_threshold,
            parent_chunk_size=request.parent_chunk_size,
            child_chunk_size=request.child_chunk_size,
            child_overlap=request.child_overlap,
            window_size=request.window_size,
            context_prompt_mode=request.context_prompt_mode,
        )
        updated = repo.replace_document_chunks(
            document_id=document_id,
            segments=segments,
            chunks=chunks,
            chunking_strategy=resolved.strategy,
            chunk_size=resolved.chunk_size,
            chunk_overlap=resolved.chunk_overlap,
            chunk_unit=resolved.chunk_unit,
            chunking_params=resolved.persisted_params,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        purge_document_from_vector_stores(resolved_data_dir, document_id)
        if request.generate_multi_vector:
            try:
                reps = generate_chunk_representations(
                    chunks,
                    ollama=model_client,
                    generator_fn=multi_vector_generator,
                )
                repo.save_chunk_representations(reps)
            except OllamaUnavailableError as error:
                raise HTTPException(status_code=503, detail=str(error)) from error
        return {"document": updated}

    @application.get("/api/documents")
    def list_documents() -> list[dict[str, object]]:
        return repo.list_documents()

    @application.get("/api/documents/{document_id}/coverage")
    def embedding_coverage(document_id: str) -> list[dict]:
        if repo.get_document(document_id) is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        return repo.embedding_coverage(document_id)

    @application.get("/api/documents/{document_id}/chunks")
    def get_document_chunks(document_id: str) -> list[dict[str, object]]:
        if repo.get_document(document_id) is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        return [
            {
                "id": chunk.id,
                "content": chunk.content,
                "page_number": chunk.page_number,
                "section_heading": chunk.section_heading,
                "source_location": chunk.source_location,
                "chunking_strategy": chunk.chunking_strategy,
                "parent_id": chunk.parent_id,
                "parent_content": chunk.parent_content,
                "raw_content": chunk.raw_content,
                "ordinal": chunk.ordinal,
                "metadata": chunk.metadata,
            }
            for chunk in repo.document_chunks(document_id)
        ]

    @application.delete("/api/documents/{document_id}", status_code=204)
    def delete_document(document_id: str) -> Response:
        file_path = repo.delete_document(document_id)
        if file_path is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        Path(file_path).unlink(missing_ok=True)
        purge_document_from_vector_stores(resolved_data_dir, document_id)
        return Response(status_code=204)

    @application.post("/api/retrieve")
    @application.post("/retrieve")
    def retrieve_only(request: RetrieveRequest) -> dict[str, object]:
        return retrieve_from(request, repo, resolved_data_dir)

    def retrieve_from(request, repo, resolved_data_dir):
        query = request.query.strip()
        if not query:
            raise HTTPException(status_code=422, detail="Query cannot be blank.")
        chunks = repo.get_chunks()
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="Upload an engineering document before retrieving chunks.",
            )

        filters = _resolve_request_filters(request)
        resolved_transform = _validate_request_transform(request)
        resolved_retrieval = _validate_request_retrieval_params(request)
        resolved_post = _validate_request_post_retrieval(request)
        resolved_generation = _validate_request_generation(
            request, default_model=configured_generation_model
        )
        _validate_request_vector_params(request)

        transform_started = time.perf_counter()
        transformed_query = _run_query_transform(
            query=query,
            resolved_transform=resolved_transform,
            ollama_client=model_client,
        )
        transform_latency_ms = (time.perf_counter() - transform_started) * 1000
        effective_retrieval_strategy: RetrievalStrategy = (
            transformed_query.routed_mode  # type: ignore[assignment]
            if transformed_query.routed_mode in {"bm25", "dense", "hybrid"}
            else request.retrieval_strategy
        )

        embedder, reported_model = _resolve_request_embedder(
            retrieval_strategy=effective_retrieval_strategy,
            requested_model=request.embedding_model,
            target_dimensions=request.target_dimensions,
            ollama_client=model_client,
            sentence_transformer_loader=sentence_transformer_loader,
            splade_encode_fn=splade_encode_fn,
        )
        sparse_embedder = _resolve_sparse_embedder(
            retrieval_strategy=effective_retrieval_strategy,
            primary_embedder=embedder,
            requested_sparse_model=request.sparse_model,
            resolved_retrieval=resolved_retrieval,
            ollama_client=model_client,
            sentence_transformer_loader=sentence_transformer_loader,
            splade_encode_fn=splade_encode_fn,
        )
        vector_store, resolved_vector_config = _resolve_request_vector_store(
            request=request,
            embedder=embedder,
            retrieval_strategy=effective_retrieval_strategy,
            target_dimensions=request.target_dimensions,
            repo=repo,
            data_dir=resolved_data_dir,
        )
        timings: dict[str, float] = {
            "index_lookup": 0.0,
            "rerank": 0.0,
            "compression": 0.0,
        }
        retrieval_started = time.perf_counter()
        results, agent_trace, effective_filters, rank_metadata = _execute_retrieval(
            repo=repo,
            ollama_client=model_client,
            embedder=embedder,
            sparse_embedder=sparse_embedder,
            vector_store=vector_store,
            target_dimensions=request.target_dimensions,
            query=query,
            transformed_query=transformed_query,
            chunks=chunks,
            retrieval_strategy=effective_retrieval_strategy,
            resolved_retrieval=resolved_retrieval,
            resolved_post=resolved_post,
            top_k=request.top_k,
            filters=filters,
            timings=timings,
            cross_encoder_loader=cross_encoder_loader,
            cross_encoder_predict_fn=cross_encoder_predict_fn,
            multi_vector_generator=multi_vector_generator,
        )
        retrieval_latency_ms = (time.perf_counter() - retrieval_started) * 1000
        return {
            "retrieval_strategy": effective_retrieval_strategy,
            "requested_retrieval_strategy": request.retrieval_strategy,
            "models": {
                "embedding": reported_model,
                "embedding_type": embedder.embedding_type if embedder else None,
                "target_dimensions": request.target_dimensions,
                "sparse_embedding": sparse_embedder.model_id if sparse_embedder else None,
            },
            "index": {
                "backend": resolved_vector_config.backend,
                "index_type": resolved_vector_config.index_type,
                "params": resolved_vector_config.params,
                "supports_metadata_filtering": (
                    vector_store.supports_metadata_filtering if vector_store else True
                ),
                "filters": effective_filters.to_dict() if effective_filters else None,
            },
            "query_transform": transformed_query.to_dict(),
            "post_retrieval": {
                "reranker": resolved_post.reranker,
                "rerank_model": (
                    resolved_post.rerank_model
                    if resolved_post.reranker == "cross_encoder"
                    else None
                ),
                "compressor": resolved_post.compressor,
                "max_context_tokens": resolved_post.max_context_tokens,
                "deduplicate": resolved_post.deduplicate,
                "ordering": resolved_post.ordering,
            },
            "agent_trace": agent_trace,
            "sources": _serialize_sources(results, rank_metadata=rank_metadata),
            "timings_ms": {
                "query_transform": round(transform_latency_ms, 2),
                "retrieval": round(retrieval_latency_ms, 2),
                "index_lookup": round(timings["index_lookup"], 2),
                "rerank": round(timings["rerank"], 2),
                "compression": round(timings["compression"], 2),
            },
        }

    @application.post("/api/chat")
    def chat(request: ChatRequest) -> dict[str, object]:
        query = request.query.strip()
        if not query:
            raise HTTPException(status_code=422, detail="Query cannot be blank.")
        chunks = repo.get_chunks()
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="Upload an engineering document before starting a chat.",
            )

        filters = _resolve_request_filters(request)
        resolved_transform = _validate_request_transform(request)
        resolved_retrieval = _validate_request_retrieval_params(request)
        resolved_post = _validate_request_post_retrieval(request)
        resolved_generation = _validate_request_generation(
            request, default_model=configured_generation_model
        )
        _validate_request_vector_params(request)

        transform_started = time.perf_counter()
        transformed_query = _run_query_transform(
            query=query,
            resolved_transform=resolved_transform,
            ollama_client=model_client,
        )
        transform_latency_ms = (time.perf_counter() - transform_started) * 1000
        effective_retrieval_strategy: RetrievalStrategy = (
            transformed_query.routed_mode  # type: ignore[assignment]
            if transformed_query.routed_mode in {"bm25", "dense", "hybrid"}
            else request.retrieval_strategy
        )

        embedder, reported_model = _resolve_request_embedder(
            retrieval_strategy=effective_retrieval_strategy,
            requested_model=request.embedding_model,
            target_dimensions=request.target_dimensions,
            ollama_client=model_client,
            sentence_transformer_loader=sentence_transformer_loader,
            splade_encode_fn=splade_encode_fn,
        )
        sparse_embedder = _resolve_sparse_embedder(
            retrieval_strategy=effective_retrieval_strategy,
            primary_embedder=embedder,
            requested_sparse_model=request.sparse_model,
            resolved_retrieval=resolved_retrieval,
            ollama_client=model_client,
            sentence_transformer_loader=sentence_transformer_loader,
            splade_encode_fn=splade_encode_fn,
        )
        vector_store, resolved_vector_config = _resolve_request_vector_store(
            request=request,
            embedder=embedder,
            retrieval_strategy=effective_retrieval_strategy,
            target_dimensions=request.target_dimensions,
            repo=repo,
            data_dir=resolved_data_dir,
        )

        timings: dict[str, float] = {
            "index_lookup": 0.0,
            "rerank": 0.0,
            "compression": 0.0,
        }
        retrieval_started = time.perf_counter()
        results, agent_trace, effective_filters, rank_metadata = _execute_retrieval(
            repo=repo,
            ollama_client=model_client,
            embedder=embedder,
            sparse_embedder=sparse_embedder,
            vector_store=vector_store,
            target_dimensions=request.target_dimensions,
            query=query,
            transformed_query=transformed_query,
            chunks=chunks,
            retrieval_strategy=effective_retrieval_strategy,
            resolved_retrieval=resolved_retrieval,
            resolved_post=resolved_post,
            top_k=request.top_k,
            filters=filters,
            timings=timings,
            cross_encoder_loader=cross_encoder_loader,
            cross_encoder_predict_fn=cross_encoder_predict_fn,
            multi_vector_generator=multi_vector_generator,
        )
        retrieval_latency_ms = (time.perf_counter() - retrieval_started) * 1000

        generation_started = time.perf_counter()
        try:
            generator = get_generator(
                resolved_generation.prompt_template,
                provider=resolved_generation_provider,
                ollama=model_client,
                gemini=gemini_client,
            )
            generated = generator.generate(
                query,
                results,
                generation_model=resolved_generation.generation_model,
                temperature=resolved_generation.temperature,
                context_window_tokens=resolved_generation.context_window_tokens,
            )
        except (OllamaUnavailableError, GeminiUnavailableError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except GenerationFormatError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        generation_latency_ms = (time.perf_counter() - generation_started) * 1000

        retrieved_context = "\n\n".join(
            f"[S{idx}] {res.chunk.document_name}: {res.chunk.content}"
            for idx, res in enumerate(results, start=1)
        )
        try:
            verifier = get_faithfulness_verifier(
                resolved_generation.faithfulness_verifier,
                ollama=model_client,
                generation_model=resolved_generation.generation_model,
                hhem_model_loader=hhem_model_loader,
                hhem_score_fn=hhem_score_fn,
            )
            verification = verifier.verify(
                retrieved_context,
                generated.answer,
                threshold=(
                    resolved_generation.faithfulness_threshold
                    if resolved_generation.faithfulness_threshold is not None
                    else 0.5
                ),
            )
        except (OllamaUnavailableError, VerifierUnavailableError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

        return {
            "answer": generated.answer,
            "retrieval_strategy": effective_retrieval_strategy,
            "requested_retrieval_strategy": request.retrieval_strategy,
            "models": {
                "embedding": reported_model,
                "embedding_type": embedder.embedding_type if embedder else None,
                "target_dimensions": request.target_dimensions,
                "sparse_embedding": sparse_embedder.model_id if sparse_embedder else None,
                "generation": generated.generation_model,
            },
            "index": {
                "backend": resolved_vector_config.backend,
                "index_type": resolved_vector_config.index_type,
                "params": resolved_vector_config.params,
                "supports_metadata_filtering": (
                    vector_store.supports_metadata_filtering if vector_store else True
                ),
                "filters": effective_filters.to_dict() if effective_filters else None,
            },
            "query_transform": transformed_query.to_dict(),
            "post_retrieval": {
                "reranker": resolved_post.reranker,
                "rerank_model": (
                    resolved_post.rerank_model
                    if resolved_post.reranker == "cross_encoder"
                    else None
                ),
                "compressor": resolved_post.compressor,
                "max_context_tokens": resolved_post.max_context_tokens,
                "deduplicate": resolved_post.deduplicate,
                "ordering": resolved_post.ordering,
            },
            "generation": {
                "prompt_template": generated.prompt_template,
                "generation_model": generated.generation_model,
                "temperature": generated.temperature,
                "context_window_tokens": generated.context_window_tokens,
                "structured_data": generated.structured_data,
                "quotes": generated.quotes,
                "truncated_context": generated.truncated_context,
            },
            "verification": verification.to_dict(),
            "agent_trace": agent_trace,
            "sources": _serialize_sources(results, rank_metadata=rank_metadata),
            "timings_ms": {
                "query_transform": round(transform_latency_ms, 2),
                "retrieval": round(retrieval_latency_ms, 2),
                "index_lookup": round(timings["index_lookup"], 2),
                "rerank": round(timings["rerank"], 2),
                "compression": round(timings["compression"], 2),
                "generation": round(generation_latency_ms, 2),
                "verification": round(verification.verification_latency_ms, 2),
                "total": round(
                    transform_latency_ms
                    + retrieval_latency_ms
                    + generation_latency_ms
                    + verification.verification_latency_ms,
                    2,
                ),
            },
        }

    from app.studies import register_studies
    def library_retrieve(options, isolated_repo, directory):
        return retrieve_from(RetrieveRequest(**options), isolated_repo, directory)

    register_studies(application, repo, model_client, library_retrieve)
    return application


def _serialize_sources(
    results: list[SearchResult],
    *,
    rank_metadata: dict[str, RankedItemMetadata] | None = None,
) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    for index, result in enumerate(results, start=1):
        meta = (rank_metadata or {}).get(result.chunk.id)
        items.append(
            {
                "source_id": f"S{index}",
                "chunk_id": result.chunk.id,
                "document_id": result.chunk.document_id,
                "document_name": result.chunk.document_name,
                "page_number": result.chunk.page_number,
                "section_heading": result.chunk.section_heading,
                "source_location": result.chunk.source_location,
                "content": result.chunk.content,
                "parent_id": result.chunk.parent_id,
                "raw_content": result.chunk.raw_content,
                "matched_content": result.chunk.metadata.get("matched_content"),
                "score": result.score,
                "before_rank": meta.before_rank if meta else index,
                "after_rank": meta.after_rank if meta else index,
                "before_score": meta.before_score if meta else result.score,
            }
        )
    return items


def _resolve_request_embedder(
    *,
    retrieval_strategy: RetrievalStrategy,
    requested_model: str | None,
    target_dimensions: int | None,
    ollama_client: OllamaClient,
    sentence_transformer_loader: Callable[[str], Any] | None,
    splade_encode_fn: Callable[[list[str]], list[dict[str, float]]] | None,
) -> tuple[BaseEmbedder | None, str | None]:
    # Always validate explicit model or target_dimensions even on bm25 so invalid
    # parameters return clear 422 errors.
    if requested_model is not None or target_dimensions is not None:
        effective_model = (
            requested_model
            if requested_model is not None
            else (
                "naver/splade-cocondenser-ensembledistil"
                if retrieval_strategy == "sparse"
                else ollama_client.embedding_model
            )
        )
        try:
            validate_embedding_selection(effective_model, target_dimensions)
            embedder = get_embedder(
                effective_model,
                target_dimensions=target_dimensions,
                ollama_client=ollama_client,
                sentence_transformer_loader=sentence_transformer_loader,
                splade_encode_fn=splade_encode_fn,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except EmbeddingUnavailableError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

        if retrieval_strategy == "sparse" and embedder.embedding_type != "sparse":
            raise HTTPException(
                status_code=422,
                detail=f"Retrieval strategy 'sparse' requires a sparse embedding model, got '{embedder.model_id}'.",
            )
        if retrieval_strategy == "mmr" and embedder.embedding_type == "sparse":
            raise HTTPException(
                status_code=422,
                detail=f"Retrieval strategy 'mmr' requires a dense or matryoshka embedding model, got sparse '{embedder.model_id}'.",
            )
        if retrieval_strategy == "bm25":
            return None, None
        return embedder, embedder.model_id

    if retrieval_strategy == "bm25":
        return None, None

    if retrieval_strategy == "sparse":
        try:
            embedder = get_embedder(
                "naver/splade-cocondenser-ensembledistil",
                ollama_client=ollama_client,
                sentence_transformer_loader=sentence_transformer_loader,
                splade_encode_fn=splade_encode_fn,
            )
        except EmbeddingUnavailableError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        return embedder, embedder.model_id

    try:
        embedder = get_embedder(
            ollama_client.embedding_model,
            ollama_client=ollama_client,
            sentence_transformer_loader=sentence_transformer_loader,
            splade_encode_fn=splade_encode_fn,
        )
    except ValueError:
        try:
            embedder = get_embedder(
                None,
                ollama_client=ollama_client,
                sentence_transformer_loader=sentence_transformer_loader,
                splade_encode_fn=splade_encode_fn,
            )
        except EmbeddingUnavailableError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
    except EmbeddingUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return embedder, ollama_client.embedding_model


def _resolve_sparse_embedder(
    *,
    retrieval_strategy: RetrievalStrategy,
    primary_embedder: BaseEmbedder | None,
    requested_sparse_model: str | None,
    resolved_retrieval: ResolvedRetrievalParams | None = None,
    ollama_client: OllamaClient,
    sentence_transformer_loader: Callable[[str], Any] | None,
    splade_encode_fn: Callable[[list[str]], list[dict[str, float]]] | None,
) -> BaseEmbedder | None:
    needs_sparse = retrieval_strategy == "dense_sparse" or (
        retrieval_strategy == "ensemble"
        and resolved_retrieval is not None
        and "sparse" in resolved_retrieval.ensemble_retrievers
    )
    if needs_sparse:
        if (
            retrieval_strategy == "dense_sparse"
            and primary_embedder is not None
            and primary_embedder.embedding_type == "sparse"
        ):
            raise HTTPException(
                status_code=422,
                detail="Retrieval strategy 'dense_sparse' requires a dense or matryoshka primary embedding_model.",
            )
        effective_sparse = requested_sparse_model or "naver/splade-cocondenser-ensembledistil"
    elif requested_sparse_model is not None:
        effective_sparse = requested_sparse_model
    else:
        return None

    try:
        validate_embedding_selection(effective_sparse, None)
        sparse_embedder = get_embedder(
            effective_sparse,
            ollama_client=ollama_client,
            sentence_transformer_loader=sentence_transformer_loader,
            splade_encode_fn=splade_encode_fn,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except EmbeddingUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    if sparse_embedder.embedding_type != "sparse":
        raise HTTPException(
            status_code=422,
            detail=f"sparse_model must be a sparse embedding model, got '{sparse_embedder.model_id}'.",
        )
    return sparse_embedder


def _resolve_request_filters(
    request: RetrieveRequest | ChatRequest,
) -> VectorFilters | None:
    nested = request.filters
    doc_ids = nested.doc_ids if nested and nested.doc_ids is not None else request.doc_ids
    file_names = (
        nested.file_names
        if nested and nested.file_names is not None
        else request.file_names
    )
    section = nested.section if nested and nested.section is not None else request.section
    page_range = (
        nested.page_range
        if nested and nested.page_range is not None
        else request.page_range
    )
    try:
        return normalize_filters(
            doc_ids=doc_ids,
            file_names=file_names,
            section=section,
            page_range=page_range,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def _validate_request_transform(
    request: RetrieveRequest | ChatRequest,
) -> Any:
    merged_params: dict[str, Any] = dict(request.transform_params or {})
    for key in ("num_queries", "max_sub_queries"):
        flat_value = getattr(request, key, None)
        if flat_value is not None and key not in merged_params:
            merged_params[key] = flat_value
    try:
        return resolve_query_transform_config(
            request.query_transform,
            merged_params,
            retrieval_strategy=request.retrieval_strategy,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def _validate_request_retrieval_params(
    request: RetrieveRequest | ChatRequest,
) -> ResolvedRetrievalParams:
    merged: dict[str, Any] = dict(request.retrieval_params or {})
    for key in (
        "fetch_k",
        "lambda_mult",
        "ensemble_retrievers",
        "ensemble_weights",
        "max_steps",
    ):
        flat_value = getattr(request, key, None)
        if flat_value is not None and key not in merged:
            merged[key] = flat_value
    try:
        return resolve_retrieval_params(request.retrieval_strategy, merged)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def _validate_request_post_retrieval(
    request: RetrieveRequest | ChatRequest,
) -> ResolvedPostRetrievalConfig:
    try:
        return resolve_post_retrieval_config(
            retrieval_strategy=request.retrieval_strategy,
            reranker=request.reranker,
            rerank_model=request.rerank_model,
            compressor=request.compressor,
            max_context_tokens=request.max_context_tokens,
            deduplicate=request.deduplicate,
            ordering=request.ordering,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def _validate_request_generation(
    request: ChatRequest,
    *,
    default_model: str,
) -> ResolvedGenerationConfig:
    try:
        return resolve_generation_config(
            default_generation_model=default_model,
            prompt_template=request.prompt_template,
            generation_model=request.generation_model,
            temperature=request.temperature,
            context_window_tokens=request.context_window_tokens,
            faithfulness_verifier=request.faithfulness_verifier,
            faithfulness_threshold=request.faithfulness_threshold,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def _validate_request_vector_params(request: RetrieveRequest | ChatRequest) -> None:
    merged_params: dict[str, Any] = dict(request.index_params or {})
    for key in ("M", "efSearch", "nlist", "nprobe", "m_subquantizers"):
        flat_value = getattr(request, key, None)
        if flat_value is not None and key not in merged_params:
            merged_params[key] = flat_value
    try:
        resolve_vector_store_config(
            vector_backend=request.vector_backend,
            index_type=request.index_type,
            index_params=merged_params,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def _run_query_transform(
    *,
    query: str,
    resolved_transform: Any,
    ollama_client: OllamaClient,
) -> TransformedQuery:
    try:
        transformer = get_query_transformer(
            resolved_transform.strategy,
            ollama=ollama_client,
        )
        return transformer.transform(query, **resolved_transform.params)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except OllamaUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


def _resolve_request_vector_store(
    *,
    request: RetrieveRequest | ChatRequest,
    embedder: BaseEmbedder | None,
    retrieval_strategy: RetrievalStrategy,
    target_dimensions: int | None,
    repo: SQLiteRepository,
    data_dir: Path,
) -> tuple[BaseVectorStore | None, ResolvedVectorStoreConfig]:
    merged_params: dict[str, Any] = dict(request.index_params or {})
    for key in ("M", "efSearch", "nlist", "nprobe", "m_subquantizers"):
        flat_value = getattr(request, key, None)
        if flat_value is not None and key not in merged_params:
            merged_params[key] = flat_value

    try:
        resolved = resolve_vector_store_config(
            vector_backend=request.vector_backend,
            index_type=request.index_type,
            index_params=merged_params,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    if retrieval_strategy in {"bm25", "graph"}:
        return None, resolved

    if embedder is not None and embedder.embedding_type == "sparse":
        if request.vector_backend is not None and resolved.backend != "sqlite_exact":
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Vector backend '{resolved.backend}' only supports dense or matryoshka "
                    "embeddings; use 'sqlite_exact' for sparse embeddings."
                ),
            )
        return None, resolved

    if embedder is None:
        return None, resolved

    try:
        store, resolved = get_vector_store(
            resolved.backend,
            repository=repo,
            data_dir=data_dir,
            embedding_model=embedder.model_id,
            target_dimensions=target_dimensions,
            index_type=resolved.index_type,
            index_params=resolved.params,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except VectorStoreUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return store, resolved


def _execute_retrieval(
    *,
    repo: SQLiteRepository,
    ollama_client: OllamaClient,
    embedder: BaseEmbedder | None,
    sparse_embedder: BaseEmbedder | None,
    vector_store: BaseVectorStore | None,
    target_dimensions: int | None,
    query: str,
    chunks: list[Chunk],
    retrieval_strategy: RetrievalStrategy,
    resolved_retrieval: ResolvedRetrievalParams,
    resolved_post: ResolvedPostRetrievalConfig,
    top_k: int,
    transformed_query: TransformedQuery | None = None,
    filters: VectorFilters | None = None,
    timings: dict[str, float] | None = None,
    cross_encoder_loader: Callable[[str], Any] | None = None,
    cross_encoder_predict_fn: Callable[[list[tuple[str, str]]], list[float]] | None = None,
    multi_vector_generator: Callable[[Chunk], list[str]] | None = None,
) -> tuple[list[SearchResult], list[str], VectorFilters | None, dict[str, RankedItemMetadata]]:
    effective_queries = (
        transformed_query.queries
        if transformed_query is not None and transformed_query.queries
        else [query]
    )
    original_query = (
        transformed_query.original_query if transformed_query is not None else query
    )
    is_hyde = (
        transformed_query is not None and transformed_query.strategy == "hyde"
    )
    needs_expanded_pool = (
        resolved_post.reranker != "none"
        or resolved_post.deduplicate
        or retrieval_strategy == "rerank"
    )
    retrieval_k = max(top_k * 4, top_k) if needs_expanded_pool else top_k
    effective_filters = filters

    if len(effective_queries) == 1:
        single_query = effective_queries[0]
        lexical_query = original_query if is_hyde else single_query
        raw_results, agent_trace, effective_filters = _execute_single_query_retrieval(
            repo=repo,
            ollama_client=ollama_client,
            embedder=embedder,
            sparse_embedder=sparse_embedder,
            vector_store=vector_store,
            target_dimensions=target_dimensions,
            vector_query=single_query,
            lexical_query=lexical_query,
            chunks=chunks,
            retrieval_strategy=retrieval_strategy,
            resolved_retrieval=resolved_retrieval,
            top_k=retrieval_k,
            filters=filters,
            timings=timings,
            multi_vector_generator=multi_vector_generator,
        )
    else:
        candidate_k = max(retrieval_k * 2, retrieval_k)
        per_query_rankings: list[list[SearchResult]] = []
        trace_notes: list[str] = []
        for sub_query in effective_queries:
            sub_results, sub_trace, sub_filters = _execute_single_query_retrieval(
                repo=repo,
                ollama_client=ollama_client,
                embedder=embedder,
                sparse_embedder=sparse_embedder,
                vector_store=vector_store,
                target_dimensions=target_dimensions,
                vector_query=sub_query,
                lexical_query=sub_query,
                chunks=chunks,
                retrieval_strategy=retrieval_strategy,
                resolved_retrieval=resolved_retrieval,
                top_k=candidate_k,
                filters=filters,
                timings=timings,
                multi_vector_generator=multi_vector_generator,
            )
            if sub_filters is not None:
                effective_filters = sub_filters
            if sub_results:
                per_query_rankings.append(sub_results)
            for entry in sub_trace:
                if entry not in trace_notes:
                    trace_notes.append(entry)
        raw_results = (
            HybridRetriever().fuse(per_query_rankings, retrieval_k)
            if per_query_rankings
            else []
        )
        agent_trace = trace_notes

    documents_by_id = {doc["id"]: doc for doc in repo.list_documents()}
    # Context generated at indexing time is not source evidence.
    from dataclasses import replace
    raw_results = [replace(r,chunk=replace(r.chunk,content=r.chunk.raw_content))
                   if r.chunk.chunking_strategy=="contextual" and r.chunk.raw_content else r for r in raw_results]
    expanded_candidates = expand_retrieved_context(raw_results, chunks, documents_by_id)

    try:
        post_output = apply_post_retrieval_pipeline(
            query=original_query,
            candidates=expanded_candidates,
            top_k=top_k,
            reranker=resolved_post.reranker,
            rerank_model=resolved_post.rerank_model,
            compressor=resolved_post.compressor,
            max_context_tokens=resolved_post.max_context_tokens,
            deduplicate=resolved_post.deduplicate,
            ordering=resolved_post.ordering,
            ollama=ollama_client,
            cross_encoder_loader=cross_encoder_loader,
            cross_encoder_predict_fn=cross_encoder_predict_fn,
        )
    except (OllamaUnavailableError, RerankerUnavailableError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    if timings is not None:
        timings["rerank"] = timings.get("rerank", 0.0) + post_output.rerank_ms
        timings["compression"] = (
            timings.get("compression", 0.0) + post_output.compression_ms
        )

    return (
        post_output.results,
        agent_trace,
        effective_filters,
        post_output.rank_metadata,
    )


def _execute_single_query_retrieval(
    *,
    repo: SQLiteRepository,
    ollama_client: OllamaClient,
    embedder: BaseEmbedder | None,
    sparse_embedder: BaseEmbedder | None,
    vector_store: BaseVectorStore | None,
    target_dimensions: int | None,
    vector_query: str,
    lexical_query: str,
    chunks: list[Chunk],
    retrieval_strategy: RetrievalStrategy,
    resolved_retrieval: ResolvedRetrievalParams,
    top_k: int,
    filters: VectorFilters | None = None,
    timings: dict[str, float] | None = None,
    multi_vector_generator: Callable[[Chunk], list[str]] | None = None,
) -> tuple[list[SearchResult], list[str], VectorFilters | None]:
    agent_trace: list[str] = []
    effective_filters = filters
    filtered_chunks = (
        [chunk for chunk in chunks if matches_filters(chunk, filters)]
        if filters is not None
        else chunks
    )

    if retrieval_strategy == "bm25":
        results = (
            BM25Retriever().retrieve(lexical_query, filtered_chunks, top_k)
            if filtered_chunks
            else []
        )
    elif retrieval_strategy in {"dense", "sparse"}:
        assert embedder is not None
        results = _embed_retrieve(
            repo,
            embedder,
            target_dimensions,
            vector_query,
            chunks,
            top_k,
            vector_store=vector_store,
            filters=filters,
            timings=timings,
        )
    elif retrieval_strategy == "dense_sparse":
        assert embedder is not None and sparse_embedder is not None
        results = _dense_sparse_rrf_retrieve(
            repo,
            embedder,
            sparse_embedder,
            target_dimensions,
            vector_query,
            chunks,
            top_k,
            vector_store=vector_store,
            filters=filters,
            timings=timings,
        )
    elif retrieval_strategy in {"hybrid", "rerank"}:
        assert embedder is not None
        if sparse_embedder is not None:
            results = _dense_sparse_rrf_retrieve(
                repo,
                embedder,
                sparse_embedder,
                target_dimensions,
                vector_query,
                chunks,
                top_k,
                vector_store=vector_store,
                filters=filters,
                timings=timings,
            )
        else:
            results = _hybrid_retrieve(
                repo,
                embedder,
                target_dimensions,
                vector_query,
                chunks,
                top_k,
                lexical_query=lexical_query,
                vector_store=vector_store,
                filters=filters,
                timings=timings,
            )
    elif retrieval_strategy == "mmr":
        assert embedder is not None
        results = _mmr_retrieve(
            repo=repo,
            embedder=embedder,
            target_dimensions=target_dimensions,
            query=vector_query,
            chunks=filtered_chunks,
            top_k=top_k,
            fetch_k=resolved_retrieval.fetch_k,
            lambda_mult=resolved_retrieval.lambda_mult,
            timings=timings,
        )
    elif retrieval_strategy == "self_query":
        assert embedder is not None
        try:
            available_files = sorted({chunk.document_name for chunk in chunks})
            sq_result = SelfQueryExtractor(ollama=ollama_client).extract(
                lexical_query,
                available_files=available_files,
                existing_filters=filters,
            )
        except OllamaUnavailableError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        effective_filters = sq_result.filters
        agent_trace = [f"self_query:{sq_result.cleaned_query}"]
        if sq_result.metadata.get("extracted_file_name"):
            agent_trace.append(
                f"filter_file:{sq_result.metadata['extracted_file_name']}"
            )
        if sq_result.metadata.get("extracted_section"):
            agent_trace.append(
                f"filter_section:{sq_result.metadata['extracted_section']}"
            )
        if sq_result.metadata.get("extracted_page_range"):
            agent_trace.append(
                f"filter_pages:{sq_result.metadata['extracted_page_range']}"
            )
        results = _hybrid_retrieve(
            repo,
            embedder,
            target_dimensions,
            sq_result.cleaned_query,
            chunks,
            top_k,
            lexical_query=sq_result.cleaned_query,
            vector_store=vector_store,
            filters=effective_filters,
            timings=timings,
        )
    elif retrieval_strategy == "multi_vector":
        assert embedder is not None
        try:
            lookup_started = time.perf_counter()
            results = MultiVectorRetriever(
                repo,
                embedder,
                ollama=ollama_client,
                target_dimensions=target_dimensions,
                representation_generator=multi_vector_generator,
            ).retrieve(vector_query, filtered_chunks, top_k)
            if timings is not None:
                timings["index_lookup"] = timings.get("index_lookup", 0.0) + (
                    (time.perf_counter() - lookup_started) * 1000
                )
        except (OllamaUnavailableError, EmbeddingUnavailableError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        agent_trace = ["multi_vector:summary_question_index"]
    elif retrieval_strategy == "ensemble":
        results = _ensemble_retrieve(
            repo=repo,
            embedder=embedder,
            sparse_embedder=sparse_embedder,
            target_dimensions=target_dimensions,
            vector_query=vector_query,
            lexical_query=lexical_query,
            chunks=chunks,
            filtered_chunks=filtered_chunks,
            retrievers=list(resolved_retrieval.ensemble_retrievers),
            weights=list(resolved_retrieval.ensemble_weights),
            top_k=top_k,
            vector_store=vector_store,
            filters=filters,
            timings=timings,
        )
        agent_trace = [
            f"ensemble:{','.join(resolved_retrieval.ensemble_retrievers)}"
        ]
    elif retrieval_strategy == "iterative":
        assert embedder is not None
        try:
            results, agent_trace = IterativeRetriever(ollama=ollama_client).retrieve(
                lexical_query,
                step_retrieve=lambda step_q, step_k: _hybrid_retrieve(
                    repo,
                    embedder,
                    target_dimensions,
                    step_q,
                    chunks,
                    step_k,
                    lexical_query=step_q,
                    vector_store=vector_store,
                    filters=filters,
                    timings=timings,
                ),
                top_k=top_k,
                max_steps=resolved_retrieval.max_steps,
            )
        except OllamaUnavailableError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
    elif retrieval_strategy == "agentic":
        assert embedder is not None
        primary_tool, agent_trace = route_query(
            lexical_query, filtered_chunks or chunks
        )
        agent_trace = [f"selected:{primary_tool}", *agent_trace]
        if primary_tool == "hybrid":
            results = _hybrid_retrieve(
                repo,
                embedder,
                target_dimensions,
                vector_query,
                chunks,
                top_k,
                lexical_query=lexical_query,
                vector_store=vector_store,
                filters=filters,
                timings=timings,
            )
        elif primary_tool == "dense":
            results = _embed_retrieve(
                repo,
                embedder,
                target_dimensions,
                vector_query,
                chunks,
                top_k,
                vector_store=vector_store,
                filters=filters,
                timings=timings,
            )
        else:
            results = (
                BM25Retriever().retrieve(lexical_query, filtered_chunks, top_k)
                if filtered_chunks
                else []
            )
    else:
        results = (
            GraphRetriever().retrieve(lexical_query, filtered_chunks, top_k)
            if filtered_chunks
            else []
        )
        if not results and filtered_chunks:
            agent_trace = ["graph:no_entities", "fallback:bm25"]
            results = BM25Retriever().retrieve(lexical_query, filtered_chunks, top_k)

    return results, agent_trace, effective_filters


def _ensure_dense_chunk_vectors(
    repository: SQLiteRepository,
    embedder: BaseEmbedder,
    target_dimensions: int | None,
    chunks: list[Chunk],
) -> dict[str, Any]:
    cached = repository.get_chunk_embeddings(
        embedder.model_id,
        [chunk.id for chunk in chunks],
        target_dimensions=target_dimensions,
    )
    missing_chunks = [chunk for chunk in chunks if chunk.id not in cached]
    if missing_chunks:
        vectors = embedder.embed_texts([chunk.content for chunk in missing_chunks])
        if len(vectors) != len(missing_chunks):
            raise ValueError(
                f"Embedder '{embedder.model_id}' returned {len(vectors)} vectors for {len(missing_chunks)} chunks."
            )
        new_entries = {
            chunk.id: vector for chunk, vector in zip(missing_chunks, vectors)
        }
        cached.update(new_entries)
        repository.save_chunk_embeddings(
            embedder.model_id,
            new_entries,
            target_dimensions=target_dimensions,
            embedding_type=embedder.embedding_type,
        )
    return cached


def _mmr_retrieve(
    *,
    repo: SQLiteRepository,
    embedder: BaseEmbedder,
    target_dimensions: int | None,
    query: str,
    chunks: list[Chunk],
    top_k: int,
    fetch_k: int,
    lambda_mult: float,
    timings: dict[str, float] | None = None,
) -> list[SearchResult]:
    if not chunks:
        return []
    try:
        query_vector = [float(v) for v in embedder.embed_query(query)]
        cached = _ensure_dense_chunk_vectors(
            repo, embedder, target_dimensions, chunks
        )
        lookup_started = time.perf_counter()
        results = MMRRetriever().rank(
            query_vector,
            chunks,
            cached,
            top_k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
        )
        if timings is not None:
            timings["index_lookup"] = timings.get("index_lookup", 0.0) + (
                (time.perf_counter() - lookup_started) * 1000
            )
        return results
    except EmbeddingUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error


def _ensemble_retrieve(
    *,
    repo: SQLiteRepository,
    embedder: BaseEmbedder | None,
    sparse_embedder: BaseEmbedder | None,
    target_dimensions: int | None,
    vector_query: str,
    lexical_query: str,
    chunks: list[Chunk],
    filtered_chunks: list[Chunk],
    retrievers: list[str],
    weights: list[float],
    top_k: int,
    vector_store: BaseVectorStore | None = None,
    filters: VectorFilters | None = None,
    timings: dict[str, float] | None = None,
) -> list[SearchResult]:
    candidate_k = max(top_k * 3, top_k)
    ranking_lists: list[list[SearchResult]] = []
    for name in retrievers:
        if name == "bm25":
            ranking_lists.append(
                BM25Retriever().retrieve(lexical_query, filtered_chunks, candidate_k)
                if filtered_chunks
                else []
            )
        elif name == "dense":
            if embedder is None:
                raise HTTPException(
                    status_code=422,
                    detail="Ensemble retriever 'dense' requires a dense embedding model.",
                )
            ranking_lists.append(
                _embed_retrieve(
                    repo,
                    embedder,
                    target_dimensions,
                    vector_query,
                    chunks,
                    candidate_k,
                    vector_store=vector_store,
                    filters=filters,
                    timings=timings,
                )
            )
        elif name == "sparse":
            if sparse_embedder is None:
                raise HTTPException(
                    status_code=422,
                    detail="Ensemble retriever 'sparse' requires a sparse embedding model.",
                )
            ranking_lists.append(
                _embed_retrieve(
                    repo,
                    sparse_embedder,
                    None,
                    vector_query,
                    chunks,
                    candidate_k,
                    filters=filters,
                    timings=timings,
                )
            )
    return EnsembleRetriever().fuse(ranking_lists, weights, top_k)


def _parse_and_chunk(
    *,
    document_id: str,
    name: str,
    file_bytes: bytes,
    ollama: OllamaClient,
    chunking_strategy: ChunkingStrategy,
    chunk_unit: ChunkUnit,
    chunk_size: int | None,
    chunk_overlap: int | None,
    overlap: int | None,
    max_chunk_size: int | None,
    preserve_tables: bool | None,
    similarity_threshold: float | None,
    parent_chunk_size: int | None,
    child_chunk_size: int | None,
    child_overlap: int | None,
    window_size: int | None,
    context_prompt_mode: str | None,
) -> tuple[list[DocumentSegment], dict[str, str], list[Chunk], Any]:
    try:
        resolved = resolve_chunking_config(
            chunking_strategy,
            chunk_unit,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            overlap=overlap,
            max_chunk_size=max_chunk_size,
            preserve_tables=preserve_tables,
            similarity_threshold=similarity_threshold,
            parent_chunk_size=parent_chunk_size,
            child_chunk_size=child_chunk_size,
            child_overlap=child_overlap,
            window_size=window_size,
            context_prompt_mode=context_prompt_mode,
        )
        segments, metadata = parse_document(document_id, name, file_bytes)
        chunker = get_chunker(resolved.strategy, ollama=ollama)
        chunks = chunker.chunk(
            segments,
            resolved.chunk_size,
            resolved.chunk_overlap,
            chunk_unit=resolved.chunk_unit,
            **resolved.options,
        )
    except OllamaUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except DocumentParsingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if not chunks:
        raise HTTPException(status_code=422, detail="No document chunks were created.")
    return segments, metadata, chunks, resolved


def _embed_retrieve(
    repository: SQLiteRepository,
    embedder: BaseEmbedder,
    target_dimensions: int | None,
    query: str,
    chunks: list[Chunk],
    top_k: int,
    *,
    vector_store: BaseVectorStore | None = None,
    filters: VectorFilters | None = None,
    timings: dict[str, float] | None = None,
) -> list[SearchResult]:
    try:
        query_vector = embedder.embed_query(query)
        cached = repository.get_chunk_embeddings(
            embedder.model_id,
            [chunk.id for chunk in chunks],
            target_dimensions=target_dimensions,
        )
        missing_chunks = [chunk for chunk in chunks if chunk.id not in cached]
        if missing_chunks:
            vectors = embedder.embed_texts([chunk.content for chunk in missing_chunks])
            if len(vectors) != len(missing_chunks):
                raise ValueError(
                    f"Embedder '{embedder.model_id}' returned {len(vectors)} vectors for {len(missing_chunks)} chunks."
                )
            new_entries = {
                chunk.id: vector
                for chunk, vector in zip(missing_chunks, vectors)
            }
            cached.update(new_entries)
            repository.save_chunk_embeddings(
                embedder.model_id,
                new_entries,
                target_dimensions=target_dimensions,
                embedding_type=embedder.embedding_type,
            )

        if embedder.embedding_type in {"dense", "matryoshka"} and vector_store is not None:
            if vector_store.backend_id != "sqlite_exact":
                current_ids = {chunk.id for chunk in chunks}
                if hasattr(vector_store, "indexed_chunk_ids"):
                    existing_ids = vector_store.indexed_chunk_ids()
                    if existing_ids - current_ids:
                        vector_store.rebuild()
                        existing_ids = vector_store.indexed_chunk_ids()
                    unsynced = [chunk for chunk in chunks if chunk.id not in existing_ids]
                    if unsynced:
                        vector_store.index_chunks(
                            unsynced, [cached[chunk.id] for chunk in unsynced]
                        )
                else:
                    vector_store.index_chunks(chunks, [cached[chunk.id] for chunk in chunks])

            lookup_started = time.perf_counter()
            results = vector_store.search(query_vector, top_k, filters=filters)
            if timings is not None:
                timings["index_lookup"] = timings.get("index_lookup", 0.0) + (
                    (time.perf_counter() - lookup_started) * 1000
                )
            return results

        target_chunks = (
            [chunk for chunk in chunks if matches_filters(chunk, filters)]
            if filters is not None
            else chunks
        )
        if not target_chunks:
            return []

        lookup_started = time.perf_counter()
        embeddings = [query_vector, *(cached[chunk.id] for chunk in target_chunks)]
        if embedder.embedding_type == "sparse":
            results = SparseRetriever().rank(target_chunks, top_k, embeddings)
        elif embedder.embedding_type in {"dense", "matryoshka"}:
            results = DenseRetriever(embedder.embed_texts).rank(
                target_chunks, top_k, embeddings
            )
        else:
            scored = [
                (index, float(embedder.score(query_vector, cached[chunk.id])))
                for index, chunk in enumerate(target_chunks)
            ]
            ranked = sorted(scored, key=lambda item: (-item[1], item[0]))
            results = [
                SearchResult(chunk=target_chunks[index], score=score, rank=rank)
                for rank, (index, score) in enumerate(ranked[:top_k], start=1)
            ]
        if timings is not None:
            timings["index_lookup"] = timings.get("index_lookup", 0.0) + (
                (time.perf_counter() - lookup_started) * 1000
            )
        return results
    except EmbeddingUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except VectorStoreUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (KeyError, NotImplementedError, ValueError) as error:
        raise HTTPException(
            status_code=502,
            detail=f"Embedding retrieval failed: {error}",
        ) from error


def _dense_sparse_rrf_retrieve(
    repository: SQLiteRepository,
    dense_embedder: BaseEmbedder,
    sparse_embedder: BaseEmbedder,
    target_dimensions: int | None,
    query: str,
    chunks: list[Chunk],
    top_k: int,
    *,
    vector_store: BaseVectorStore | None = None,
    filters: VectorFilters | None = None,
    timings: dict[str, float] | None = None,
) -> list[SearchResult]:
    candidate_k = max(top_k * 3, top_k)
    dense_results = _embed_retrieve(
        repository,
        dense_embedder,
        target_dimensions,
        query,
        chunks,
        candidate_k,
        vector_store=vector_store,
        filters=filters,
        timings=timings,
    )
    sparse_results = _embed_retrieve(
        repository,
        sparse_embedder,
        None,
        query,
        chunks,
        candidate_k,
        filters=filters,
        timings=timings,
    )
    if not dense_results and not sparse_results:
        return []
    return HybridRetriever().fuse([dense_results, sparse_results], top_k)


def _hybrid_retrieve(
    repository: SQLiteRepository,
    embedder: BaseEmbedder,
    target_dimensions: int | None,
    query: str,
    chunks: list[Chunk],
    top_k: int,
    *,
    lexical_query: str | None = None,
    vector_store: BaseVectorStore | None = None,
    filters: VectorFilters | None = None,
    timings: dict[str, float] | None = None,
) -> list[SearchResult]:
    candidate_k = max(top_k * 3, top_k)
    filtered_chunks = (
        [chunk for chunk in chunks if matches_filters(chunk, filters)]
        if filters is not None
        else chunks
    )
    if not filtered_chunks:
        return []
    bm25_results = BM25Retriever().retrieve(
        lexical_query or query, filtered_chunks, candidate_k
    )
    embed_results = _embed_retrieve(
        repository,
        embedder,
        target_dimensions,
        query,
        chunks,
        candidate_k,
        vector_store=vector_store,
        filters=filters,
        timings=timings,
    )
    return HybridRetriever().fuse([bm25_results, embed_results], top_k)


app = create_app()
# Serve the packaged UI after the API routes. Vite is only needed for editing.
from fastapi.staticfiles import StaticFiles

frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if (frontend_dist / "index.html").is_file():
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="workspace")
