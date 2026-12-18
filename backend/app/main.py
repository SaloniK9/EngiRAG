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
    GENERATION_MODEL,
    MAX_UPLOAD_BYTES,
    OLLAMA_BASE_URL,
    get_ollama_timeout_seconds,
)
from app.domain import Chunk, DocumentSegment, SearchResult
from app.embeddings.ollama import OllamaClient, OllamaUnavailableError
from app.ingestion.parser import DocumentParsingError, parse_document
from app.rag.agentic import route_query
from app.rag.naive import build_prompt
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.dense import DenseRetriever
from app.retrieval.graph import GraphRetriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranking import LexicalReranker
from app.storage.repository import SQLiteRepository


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    retrieval_strategy: Literal[
        "bm25",
        "dense",
        "hybrid",
        "rerank",
        "agentic",
        "graph",
    ] = "bm25"
    top_k: int = Field(default=5, ge=1, le=20)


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


def create_app(
    data_dir: Path | None = None,
    repository: SQLiteRepository | None = None,
    ollama: OllamaClient | None = None,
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
    application = FastAPI(
        title="Engineering RAG",
        version="0.1.0",
        description="Phase 1 local engineering document RAG experimentation platform.",
    )
    application.state.repository = repo
    application.state.ollama = model_client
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
                "generation": model_client.generation_model,
            },
        }

    @application.get("/api/chunking/strategies")
    @application.get("/chunking/strategies")
    def chunking_strategies() -> list[dict[str, object]]:
        return list_chunking_strategies()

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
        return {"document": updated}

    @application.get("/api/documents")
    def list_documents() -> list[dict[str, object]]:
        return repo.list_documents()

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
            for chunk in repo.get_chunks()
            if chunk.document_id == document_id
        ]

    @application.delete("/api/documents/{document_id}", status_code=204)
    def delete_document(document_id: str) -> Response:
        file_path = repo.delete_document(document_id)
        if file_path is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        Path(file_path).unlink(missing_ok=True)
        return Response(status_code=204)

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

        retrieval_started = time.perf_counter()
        agent_trace: list[str] = []
        if request.retrieval_strategy == "bm25":
            results = BM25Retriever().retrieve(query, chunks, request.top_k)
        elif request.retrieval_strategy == "dense":
            results = _dense_retrieve(repo, model_client, query, chunks, request.top_k)
        elif request.retrieval_strategy == "hybrid":
            results = _hybrid_retrieve(repo, model_client, query, chunks, request.top_k)
        elif request.retrieval_strategy == "rerank":
            candidates = _hybrid_retrieve(
                repo,
                model_client,
                query,
                chunks,
                max(request.top_k * 4, request.top_k),
            )
            results = LexicalReranker().rerank(query, candidates, request.top_k)
        elif request.retrieval_strategy == "agentic":
            primary_tool, agent_trace = route_query(query, chunks)
            agent_trace = [f"selected:{primary_tool}", *agent_trace]
            if primary_tool == "hybrid":
                results = _hybrid_retrieve(repo, model_client, query, chunks, request.top_k)
            elif primary_tool == "dense":
                results = _dense_retrieve(repo, model_client, query, chunks, request.top_k)
            else:
                results = BM25Retriever().retrieve(query, chunks, request.top_k)
        else:
            results = GraphRetriever().retrieve(query, chunks, request.top_k)
            if not results:
                agent_trace = ["graph:no_entities", "fallback:bm25"]
                results = BM25Retriever().retrieve(query, chunks, request.top_k)

        documents_by_id = {doc["id"]: doc for doc in repo.list_documents()}
        results = expand_retrieved_context(results, chunks, documents_by_id)
        retrieval_latency_ms = (time.perf_counter() - retrieval_started) * 1000

        generation_started = time.perf_counter()
        try:
            answer = model_client.generate(build_prompt(query, results))
        except OllamaUnavailableError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        generation_latency_ms = (time.perf_counter() - generation_started) * 1000

        return {
            "answer": answer,
            "retrieval_strategy": request.retrieval_strategy,
            "models": {
                "embedding": model_client.embedding_model
                if request.retrieval_strategy in {"dense", "hybrid", "rerank", "agentic", "graph"}
                else None,
                "generation": model_client.generation_model,
            },
            "agent_trace": agent_trace,
            "sources": [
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
                }
                for index, result in enumerate(results, start=1)
            ],
            "timings_ms": {
                "retrieval": round(retrieval_latency_ms, 2),
                "generation": round(generation_latency_ms, 2),
                "total": round(retrieval_latency_ms + generation_latency_ms, 2),
            },
        }

    return application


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


def _dense_retrieve(
    repository: SQLiteRepository,
    ollama: OllamaClient,
    query: str,
    chunks: list[Chunk],
    top_k: int,
) -> list[SearchResult]:
    try:
        query_vector = ollama.embed([query])[0]
        cached = repository.get_chunk_embeddings(
            ollama.embedding_model,
            [chunk.id for chunk in chunks],
        )
        missing_chunks = [chunk for chunk in chunks if chunk.id not in cached]
        if missing_chunks:
            vectors = ollama.embed([chunk.content for chunk in missing_chunks])
            cached.update(
                {
                    chunk.id: vector
                    for chunk, vector in zip(missing_chunks, vectors)
                }
            )
            repository.save_chunk_embeddings(ollama.embedding_model, cached)
        embeddings = [query_vector, *(cached[chunk.id] for chunk in chunks)]
        return DenseRetriever(ollama.embed).rank(chunks, top_k, embeddings)
    except OllamaUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (KeyError, ValueError) as error:
        raise HTTPException(
            status_code=502,
            detail=f"Dense retrieval failed: {error}",
        ) from error


def _hybrid_retrieve(
    repository: SQLiteRepository,
    ollama: OllamaClient,
    query: str,
    chunks: list[Chunk],
    top_k: int,
) -> list[SearchResult]:
    candidate_k = max(top_k * 3, top_k)
    bm25_results = BM25Retriever().retrieve(query, chunks, candidate_k)
    dense_results = _dense_retrieve(repository, ollama, query, chunks, candidate_k)
    return HybridRetriever().fuse([bm25_results, dense_results], top_k)


app = create_app()
