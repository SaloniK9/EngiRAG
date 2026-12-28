"""Repeatable multi-pipeline comparisons. The live document index is never modified."""

import json
from pathlib import Path

from hashlib import sha256
from math import log2
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.study_options import retrieve, split_documents, StudyClient
from app.config import PROJECT_ROOT
from app.domain import DocumentSegment
from app.embeddings.ollama import OllamaClient
from app.shared_runner import LIBRARY, DocumentSearch, answer, prepare_context
from app.ingestion.parser import parse_document
from app.study_pipelines import PIPELINES, PipelineSearch

DATA = PROJECT_ROOT / "evaluation_dataset"
MANIFEST = json.loads((DATA / "questions_v0.1.json").read_text(encoding="utf8"))
FULL = MANIFEST["source_documents"]
PILOT = FULL[:3]
FULL_SENTINEL = "__full__"


class Arm(BaseModel):
    strategy: Literal[
        "fixed",
        "recursive",
        "sentence",
        "structure_aware",
        "semantic",
        "sliding_window",
        "parent_child",
        "sentence_window",
        "contextual",
    ]
    reranker: Literal["none", "lexical", "cross_encoder", "llm"] = "none"
    threshold: float = Field(default=0.75, gt=0, le=1)
    size: int = Field(ge=80, le=4000)
    overlap: int = Field(ge=0, le=2000)
    index: str
    unit: Literal["chars", "tokens"] = "chars"
    window: int = Field(default=2, ge=1, le=10)
    embedding: str = ""
    dimensions: Literal[128, 256, 512, 768] | None = None
    backend: Literal["sqlite_exact", "chroma", "faiss"] = "sqlite_exact"
    faiss: Literal["flat", "hnsw", "ivf", "pq"] = "flat"
    diversity: float = Field(default=0.5, ge=0, le=1)
    steps: int = Field(default=2, ge=1, le=5)
    num_queries: int = Field(default=3, ge=2, le=5)
    max_sub_queries: int = Field(default=3, ge=2, le=4)
    dense_weight: float = Field(default=0.7, ge=0, le=1)
    fetch_k: int = Field(default=20, ge=1, le=200)
    preserve_tables: bool = True
    context_prompt_mode: Literal["summary", "detailed"] = "summary"
    parent_size: int | None = Field(default=None, ge=81, le=50000)
    transform: Literal[
        "none",
        "rewrite",
        "multi_query",
        "hyde",
        "step_back",
        "decomposition",
        "routing",
    ] = "none"
    deduplicate: bool = False
    compressor: Literal["none", "extractive", "summarize"] = "none"
    budget: int = Field(default=1500, ge=100, le=16000)
    ordering: Literal["descending", "lost_in_middle"] = "descending"
    template: Literal["strict_grounded", "citations_with_quotes", "structured_json"] = (
        "strict_grounded"
    )
    temperature: float = Field(default=0, ge=0, le=2)
    context_limit: int = Field(default=4096, ge=1024, le=32768)
    verifier: Literal["none", "llm_judge", "hhem"] = "none"
    min_support: float = Field(default=0.5, ge=0, le=1)

    @model_validator(mode="after")
    def check_step(self):
        if self.index not in PIPELINES and self.index not in LIBRARY:
            raise ValueError("Unknown retrieval pipeline.")
        if self.transform == "routing" and self.index not in LIBRARY:
            raise ValueError("Use the library engine for query routing.")
        if self.index not in LIBRARY and self.backend != "sqlite_exact":
            raise ValueError(
                "Select an indexed library retriever to use this vector store."
            )
        if (
            self.strategy == "parent_child"
            and self.parent_size is not None
            and self.parent_size <= self.size
        ):
            raise ValueError("Parent size must be larger than child size.")
        if self.overlap > self.size * 0.8:
            raise ValueError("Overlap must be at most 80% of the chunk size.")
        return self


class Study(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    arms: list[Arm] = Field(min_length=2, max_length=len(PIPELINES) + len(LIBRARY))
    k: int = Field(ge=1, le=10)
    generate: bool = False
    document: str = ""
    additional_documents: list[str] = Field(default_factory=list, max_length=19)
    questions: str = Field(default="", max_length=12000)

    @model_validator(mode="after")
    def check_questions(self):
        if self.additional_documents and not self.document:
            raise ValueError("Select a primary document first.")
        if (
            self.document not in {"", FULL_SENTINEL} or self.questions.strip()
        ) and not getattr(self, "inspect_only", False):
            lines = [q.strip() for q in self.questions.splitlines() if q.strip()]
            if not 1 <= len(lines) <= 50 or any(len(q) > 600 for q in lines):
                raise ValueError("Enter 1–50 questions of up to 600 characters each.")
        return self


class Live(Study):
    arms: list[Arm] = Field(min_length=1, max_length=1)
    questions: str = Field(default="", max_length=600)
    inspect_only: bool = False


def custom_questions(text, sources, live=False):
    """Optional labels stay entirely outside the search and generation inputs."""
    questions = []
    for line in filter(None, map(str.strip, text.splitlines())):
        fields = [line] if live else [part.strip() for part in line.split("||", 3)]
        source = ", ".join(s["name"] for s in sources)
        pages, expected, status = [], "", "unknown"
        number = len(questions) + 1
        if len(fields) > 1:
            try:
                doc = int(fields[1])
                if not 1 <= doc <= len(sources) or not fields[0]:
                    raise ValueError
                source = sources[doc - 1]["name"]
                if fields[2] == "-":
                    status = "unanswerable"
                else:
                    pages = sorted({int(p) for p in fields[2].split(",")})
                    if min(pages) < 1:
                        raise ValueError
                    status = "answerable"
                expected = fields[3] if len(fields) == 4 else ""
            except (ValueError, IndexError):
                raise ValueError(
                    f"Check question {number}. Use question || file number || pages || answer."
                )
        questions.append(
            dict(
                id=f"Q{number}",
                question=fields[0],
                category="custom",
                source_pages=pages,
                answerability=status,
                expected_answer=expected,
                source_document=source,
            )
        )
    return questions


def load_sources(config, repo):
    if config.document == FULL_SENTINEL:
        full_dir = PROJECT_ROOT / "Engineering-RAG-Documents"
        segments = []
        for source in FULL:
            digest = source["sha256"]
            cache = DATA / (digest + ".json")
            if cache.exists():
                records = json.loads(cache.read_text(encoding="utf8"))
                if any(
                    r["document_id"] != digest or r["document_name"] != source["name"]
                    for r in records
                ):
                    raise ValueError(
                        f"Invalid cached PDF data for {source['name']}."
                    )
                segments.extend(DocumentSegment(**r) for r in records)
            else:
                pdf_path = full_dir / source["name"]
                if not pdf_path.is_file():
                    raise ValueError(f"Missing benchmark PDF: {source['name']}")
                raw = pdf_path.read_bytes()
                if sha256(raw).hexdigest() != digest:
                    raise ValueError(f"Changed benchmark PDF: {source['name']}")
                segments.extend(parse_document(digest, source["name"], raw)[0])
        questions = list(MANIFEST["questions"])
        if isinstance(config, Live) or config.questions.strip():
            questions = custom_questions(
                config.questions, FULL, isinstance(config, Live)
            )
        return segments, questions, FULL

    if config.document:
        segments, sources = [], []
        for doc_id in dict.fromkeys([config.document, *config.additional_documents]):
            doc = repo.get_document(doc_id)
            path = repo.get_document_file_path(doc_id)
            if not doc or not path or not path.is_file():
                raise ValueError("Source file missing. Upload the document again.")
            data = path.read_bytes()
            name = doc["name"]
            if any(s["name"] == name for s in sources):
                filename = Path(name)
                name = f"{filename.stem}-{doc_id[:8]}{filename.suffix}"
            segments.extend(parse_document(doc_id, name, data)[0])
            sources.append({"name": name, "sha256": sha256(data).hexdigest()})
        return (
            segments,
            custom_questions(config.questions, sources, isinstance(config, Live)),
            sources,
        )

    paths = PROJECT_ROOT / ".app-data/uploads"
    files = {sha256(p.read_bytes()).hexdigest(): p for p in paths.glob("*.pdf")}
    segments = []
    for source in PILOT:
        digest = source["sha256"]
        if digest not in files:
            raise ValueError(f"Missing or changed pilot PDF: {source['name']}")
        cache = DATA / (digest + ".json")
        if cache.exists():
            records = json.loads(cache.read_text(encoding="utf8"))
            if any(
                r["document_id"] != digest or r["document_name"] != source["name"]
                for r in records
            ):
                raise ValueError(
                    "Invalid pilot cache. Run backend/prepare_pilot.py again."
                )
            segments.extend(DocumentSegment(**r) for r in records)
        else:
            segments.extend(
                parse_document(digest, source["name"], files[digest].read_bytes())[0]
            )
    names = {s["name"] for s in PILOT}
    questions = [q for q in MANIFEST["questions"] if q["source_document"] in names]
    if isinstance(config, Live) or config.questions.strip():
        questions = custom_questions(config.questions, PILOT, isinstance(config, Live))
    return segments, questions, PILOT


def elapsed(start):
    return round(1000 * (perf_counter() - start), 3)


def page_scores(question, hits, chunks, k):
    """Deduplicate pages after cutting to K chunks. Unanswerable cases are unscored."""
    if question["answerability"] != "answerable":
        return None
    gold = {(question["source_document"], p) for p in question["source_pages"]}
    if not gold:
        return None
    pages = list(
        dict.fromkeys(
            (chunks[h["i"]].document_name, chunks[h["i"]].page_number) for h in hits
        )
    )
    ranks = [i for i, page in enumerate(pages, 1) if page in gold]
    ideal = sum(1 / log2(i + 2) for i in range(min(k, len(gold))))
    return dict(
        recall=len(ranks) / len(gold),
        mrr=1 / ranks[0] if ranks else 0,
        ndcg=sum(1 / log2(i + 1) for i in ranks) / ideal,
    )


def execute(config, repo, client, checkpoint, library=None):
    started = perf_counter()
    catalog = {**PIPELINES, **LIBRARY}
    inspect = getattr(config, "inspect_only", False)
    needs_llm = config.generate and not inspect
    encoders = set()
    for a in config.arms:
        need = catalog[a.index]["need"]
        if a.strategy == "semantic" and not a.embedding.startswith(
            "sentence-transformers/"
        ):
            encoders.add(a.embedding.removeprefix("ollama:") or client.embedding_model)
        if (
            need in {"embed", "both"}
            and not (inspect and a.index in LIBRARY)
            and not a.embedding.startswith("sentence-transformers/")
        ):
            encoders.add(a.embedding.removeprefix("ollama:") or client.embedding_model)
        needs_llm |= a.strategy == "contextual" or (
            not inspect
            and (
                a.reranker == "llm"
                or a.compressor == "summarize"
                or a.transform != "none"
                or need in {"generate", "both"}
            )
        )
    if (
        isinstance(client, OllamaClient)
        and (encoders or needs_llm)
        and len(config.arms) == 1
    ):
        health = client.health()
        if not health["available"]:
            raise ValueError(
                "Start Ollama or use a model-free pipeline and turn off generation."
            )
        models = set(health["models"])
        for model in encoders | ({client.generation_model} if needs_llm else set()):
            if model not in models and model + ":latest" not in models:
                raise ValueError(f"Missing model. Run ollama pull {model} first.")
    checkpoint("Reading sources")
    segments, questions, sources = load_sources(config, repo)
    pages = {}
    for s in segments:
        key = (s.document_name, s.page_number)
        pages.setdefault(key, []).append(s.content)
    pages = [
        dict(doc=d, page=p, text="\n\n".join(parts)) for (d, p), parts in pages.items()
    ]
    available = {(p["doc"], p["page"]) for p in pages}
    for question in questions:
        if any(
            (question["source_document"], p) not in available
            for p in question["source_pages"]
        ):
            raise ValueError("Reference page missing for " + question["id"])
    result = dict(
        config=config.model_dump(),
        sources=sources,
        pages=pages,
        questions=questions,
        engine="EngiRAG shared runner 3",
        arms=[],
        read_ms=elapsed(started),
        generator=client.generation_model if needs_llm else None,
        embedder=", ".join(
            sorted(
                encoders
                | {
                    a.embedding
                    for a in config.arms
                    if a.embedding.startswith("sentence-transformers/")
                    and (
                        a.strategy == "semantic"
                        or catalog[a.index]["need"] in {"embed", "both"}
                    )
                }
            )
        )
        or None,
    )
    for side, settings in enumerate(config.arms):
        label = f"{side + 1}/{len(config.arms)} · {settings.index}"
        arm = dict(chunks=[], rows=[], indexes={}, dimension=0)
        result["arms"].append(arm)
        search = None
        try:
            checkpoint(f"{label} · Splitting text", result)
            start = perf_counter()
            active_client = (
                StudyClient(client, settings)
                if settings.strategy == "semantic"
                or settings.index in {"Dense", "Hybrid fusion", "HyDE"}
                else client
            )
            chunks = split_documents(settings, segments, active_client, checkpoint)
            if not chunks:
                raise ValueError("Empty split.")
            arm.update(
                split_ms=elapsed(start),
                rows=[],
                chunks=[
                    dict(
                        doc=c.document_name,
                        page=c.page_number,
                        text=c.content,
                        heading=c.section_heading,
                    )
                    for c in chunks
                ],
            )

            checkpoint(f"{label} · Building {settings.index}", result)
            start = perf_counter()
            if settings.index in LIBRARY:
                search = DocumentSearch(settings, chunks, library)
            else:
                search = PipelineSearch(
                    settings.index, chunks, active_client, checkpoint
                )

            arm["samples"] = getattr(search, "samples", {})
            arm["dimension"] = search.dimension
            arm["indexes"] = search.indexes
            arm["method"] = catalog[settings.index]
            arm["lazy_index"] = isinstance(search, DocumentSearch)
            arm["build_ms"] = elapsed(start)
            for n, question in enumerate([] if inspect else questions):
                checkpoint(f"{label} · Question {n + 1} of {len(questions)}", result)
                row = dict(hits=[], metrics=None)
                try:
                    start = perf_counter()
                    query = question["question"]
                    if isinstance(search, DocumentSearch):
                        search.retrieve(settings, query, config.k, row)
                    else:
                        retrieve(search, settings, query, config.k, row)
                        if settings.deduplicate or settings.compressor != "none":
                            prepare_context(settings, query, row, chunks, client)
                    # Rank metrics must not change when only prompt placement changes.
                    row["metrics"] = page_scores(
                        question, row["hits"], chunks, config.k
                    )
                    if settings.ordering == "lost_in_middle":
                        hits = row["hits"]
                        for rank, hit in enumerate(hits, 1):
                            hit["rank"] = rank
                        row["hits"] = hits[::2] + hits[1::2][::-1]
                        row["trace"].append(
                            "Prompt order · strongest passages at the edges"
                        )
                    row["context_chars"] = sum(
                        len(h.get("context", chunks[h["i"]].content))
                        for h in row["hits"]
                    )
                    row["ms"] = elapsed(start)
                    if config.generate:
                        answer(settings, query, row, chunks, client)
                except Exception as error:
                    row["error"] = str(error)[:400]
                arm["rows"].append(row)
        except Exception as error:
            if getattr(error, "cancelled", False):
                raise
            arm["error"] = str(error)[:450] or type(error).__name__
            arm["rows"] = [
                dict(hits=[], metrics=None, error=arm["error"]) for _ in questions
            ]
        finally:
            if isinstance(search, DocumentSearch):
                search.close()
        del search
    result["wall_ms"] = elapsed(started)
    checkpoint("Saving results", result)
    return result
