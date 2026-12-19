"""Repeatable two-arm comparisons. The live document index is never modified."""

from collections import Counter
from hashlib import sha256
import json
from math import log2, log, sqrt
from time import perf_counter
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator
from rank_bm25 import BM25Okapi

from app.chunking import get_chunker
from app.config import PROJECT_ROOT
from app.domain import DocumentSegment, SearchResult
from app.embeddings.ollama import OllamaClient
from app.generation.generator import build_prompt_for_template
from app.ingestion.parser import parse_document
from app.retrieval.bm25 import tokenize

DATA = PROJECT_ROOT / "evaluation_dataset"
MANIFEST = json.loads((DATA / "questions_v0.1.json").read_text(encoding="utf8"))
PILOT = MANIFEST["source_documents"][:3]


class Arm(BaseModel):
    strategy: Literal["fixed", "recursive", "sentence", "structure_aware"]
    size: int = Field(ge=80, le=4000)
    overlap: int = Field(ge=0, le=2000)
    index: Literal["BM25", "TF-IDF", "Dense"]

    @model_validator(mode="after")
    def check_step(self):
        if self.overlap > self.size * 0.8:
            raise ValueError("Overlap must be at most 80% of the chunk size.")
        return self


class Study(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    arms: list[Arm] = Field(min_length=2, max_length=2)
    k: int = Field(ge=1, le=10)
    generate: bool = False
    document: str = ""
    questions: str = Field(default="", max_length=12000)

    @model_validator(mode="after")
    def check_questions(self):
        if self.document:
            lines = [q.strip() for q in self.questions.splitlines() if q.strip()]
            if not 1 <= len(lines) <= 50 or any(len(q) > 600 for q in lines):
                raise ValueError("Enter 1–50 questions of up to 600 characters each.")
        return self


def load_sources(config, repo):
    if config.document:
        doc = repo.get_document(config.document)
        path = repo.get_document_file_path(config.document)
        if not doc or not path or not path.is_file():
            raise ValueError("Source file missing. Upload the document again.")
        data = path.read_bytes()
        segments, _ = parse_document(doc["id"], doc["name"], data)
        questions = [
            dict(
                id=f"Q{i + 1}",
                question=q,
                category="custom",
                source_pages=[],
                answerability="unknown",
                expected_answer="",
                source_document=doc["name"],
            )
            for i, q in enumerate(
                filter(None, map(str.strip, config.questions.splitlines()))
            )
        ]
        return (
            segments,
            questions,
            [{"name": doc["name"], "sha256": sha256(data).hexdigest()}],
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
    return segments, questions, PILOT


def elapsed(start):
    return round(1000 * (perf_counter() - start), 3)


def terms(text):
    return [t.casefold() for t in tokenize(text) if any(c.isalnum() for c in t)]


def unit_vectors(vectors):
    m = np.asarray(vectors, dtype=np.float32)
    if not np.isfinite(m).all():
        raise ValueError("Non-finite embedding.")
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)


def build_index(method, chunks, client, checkpoint):
    """Build once per arm. Both lexical indexes use identical tokens and corpus."""
    texts = [c.content for c in chunks]
    if method == "Dense":
        vectors = []
        for start in range(0, len(texts), 24):
            checkpoint(f"Embedding {start} / {len(texts)}")
            vectors.extend(client.embed(texts[start : start + 24]))
        matrix = unit_vectors(vectors)
        return (
            lambda query: matrix @ unit_vectors(client.embed([query]))[0],
            matrix.shape[1],
        )

    corpus = [terms(t) for t in texts]
    vocab = Counter(term for row in corpus for term in set(row))
    if not vocab:
        raise ValueError("No searchable terms in this document.")
    if method == "BM25":
        index = BM25Okapi(corpus)
        return lambda query: index.get_scores(terms(query)), len(vocab)

    def vector(tokens):
        weights = {
            t: tf * (1 + log((1 + len(corpus)) / (1 + vocab[t])))
            for t, tf in Counter(tokens).items()
            if t in vocab
        }
        norm = sqrt(sum(w * w for w in weights.values())) or 1
        return {t: w / norm for t, w in weights.items()}

    rows = [vector(row) for row in corpus]

    def cosine(query):
        q = vector(terms(query))
        return [sum(row.get(t, 0) * weight for t, weight in q.items()) for row in rows]

    return cosine, len(vocab)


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


def execute(config, repo, client, checkpoint):
    started = perf_counter()
    needs_dense = any(a.index == "Dense" for a in config.arms)
    if isinstance(client, OllamaClient) and (needs_dense or config.generate):
        checkpoint("Checking Ollama")
        health = client.health()
        if not health["available"]:
            raise ValueError(
                "Start Ollama or choose lexical retrieval and turn off generation."
            )
        models = set(health["models"])
        for required, model in [
            (needs_dense, client.embedding_model),
            (config.generate, client.generation_model),
        ]:
            if required and model not in models and model + ":latest" not in models:
                raise ValueError(
                    f"Missing Ollama model. Run ollama pull {model} first."
                )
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
        engine="EngiRAG paired study 1",
        arms=[],
        read_ms=elapsed(started),
        generator=client.generation_model if config.generate else None,
        embedder=client.embedding_model
        if any(a.index == "Dense" for a in config.arms)
        else None,
    )
    for side, settings in enumerate(config.arms):
        label = "AB"[side]
        checkpoint(f"{label} · Splitting text", result)
        start = perf_counter()
        chunks = get_chunker(settings.strategy).chunk(
            segments, settings.size, settings.overlap
        )
        if not chunks:
            raise ValueError("Empty split.")
        arm = dict(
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
        result["arms"].append(arm)
        checkpoint(f"{label} · Building {settings.index}", result)
        start = perf_counter()
        search, arm["dimension"] = build_index(
            settings.index, chunks, client, checkpoint
        )
        arm["build_ms"] = elapsed(start)
        for n, question in enumerate(questions):
            checkpoint(f"{label} · Question {n + 1} of {len(questions)}", result)
            row = dict(hits=[], metrics=None)
            try:
                start = perf_counter()
                scores = search(question["question"])
                order = sorted(
                    (
                        i
                        for i in range(len(chunks))
                        if settings.index == "Dense" or scores[i] != 0
                    ),
                    key=lambda i: -scores[i],
                )[: config.k]
                row["hits"] = [dict(i=i, score=float(scores[i])) for i in order]
                row["ms"] = elapsed(start)
                row["metrics"] = page_scores(question, row["hits"], chunks, config.k)
                if config.generate:
                    evidence = [
                        SearchResult(chunks[h["i"]], h["score"], rank)
                        for rank, h in enumerate(row["hits"], 1)
                    ]
                    prompt, cut = build_prompt_for_template(
                        "strict_grounded", question["question"], evidence
                    )
                    row.update(prompt=prompt, truncated=cut)
                    start = perf_counter()
                    row["answer"] = client.generate(prompt, temperature=0, num_ctx=6144)
                    row["generation_ms"] = elapsed(start)
                    if not row["answer"].strip():
                        raise ValueError("Blank model response")
            except Exception as error:
                row["error"] = str(error)[:400]
            arm["rows"].append(row)
        del search
    result["wall_ms"] = elapsed(started)
    checkpoint("Saving results", result)
    return result
