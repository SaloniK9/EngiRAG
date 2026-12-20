"""Experiment pipelines. The only inputs at search time are the query and the index.
Gold answers, page labels and other pipelines' results never enter the search.
"""

import json
import re
from collections import Counter, defaultdict
from dataclasses import replace
from math import log
from pathlib import Path

import numpy as np

from app.study_indexes import build_index, terms

PIPELINES = json.loads(
    Path(__file__).with_name("pipelines.json").read_text(encoding="utf8")
)
STOP = set(
    "the an a and are in at of which is this what how does for if by between to it or list as from on with do that its can using when where according under each into".split()
)


def keywords(text):
    return {t for t in terms(text) if t not in STOP}


def ranked(scores, limit, dense=False):
    order = sorted(
        (i for i, v in enumerate(scores) if dense or v != 0), key=lambda i: -scores[i]
    )
    return [(i, float(scores[i])) for i in order[:limit]]


def fuse(*lists):
    """RRF uses one-based ranks and a smoothing constant of 60."""
    scores = Counter()
    for hits in lists:
        for rank, (i, _) in enumerate(hits, 1):
            scores[i] += 1 / (60 + rank)
    return scores.most_common()


def diversify(hits, words, k):
    remaining = dict(hits)
    chosen = []
    peak = max((abs(v) for v in remaining.values()), default=1) or 1
    while remaining and len(chosen) < k:

        def utility(i):
            duplicate = max(
                (
                    len(words[i] & words[j]) / max(1, len(words[i] | words[j]))
                    for j, _ in chosen
                ),
                default=0,
            )
            return 0.65 * remaining[i] / peak - 0.35 * duplicate

        i = max(remaining, key=utility)
        chosen.append((i, utility(i)))
        del remaining[i]
    return chosen


def make_graph(words):
    """Build a sparse unweighted graph over chunks sharing selective terms."""
    postings = defaultdict(list)
    for i, row in enumerate(words):
        for t in row:
            if len(t) >= 3:
                postings[t].append(i)
    neighbors = [set() for _ in words]
    for ids in postings.values():
        if 2 <= len(ids) <= 12:
            for i in ids:
                neighbors[i].update(ids)
    edges = [(i, j) for i, group in enumerate(neighbors) for j in (group - {i} or {i})]
    return np.array(edges).T


def walk(hits, edges, n):
    src, dst = edges
    degree = np.bincount(src, minlength=n)
    seed = np.zeros(n)
    for rank, (i, _) in enumerate(hits, 1):
        seed[i] = 1 / rank
    seed /= seed.sum() or 1
    mass = seed.copy()
    for _ in range(8):
        mass = 0.3 * seed + 0.7 * np.bincount(
            dst, weights=mass[src] / degree[src], minlength=n
        )
    return mass


class PipelineSearch:
    def __init__(self, method, chunks, client, checkpoint):
        self.method = method
        self.chunks = chunks
        self.client = client
        self.indexes = {}
        self.samples = {}
        self.words = [keywords(c.content) for c in chunks]
        self.df = Counter(w for words in self.words for w in words)

        def build(kind, items, key=None):
            fn, size = build_index(
                kind,
                items,
                client,
                checkpoint,
                self.samples.setdefault(key or kind, {}),
            )
            self.indexes[key or kind] = size
            return fn

        if method not in {"Dense", "HyDE", "TF-IDF"}:
            self.bm = build("BM25", chunks)
        if method in {
            "TF-IDF",
            "Lexical fusion",
            "Corrective retrieval",
            "Two-stage rerank",
        }:
            self.tf = build("TF-IDF", chunks)
        if method in {"Dense", "HyDE", "Hybrid fusion"}:
            self.dense = build("Dense", chunks)
        if method == "Graph walk":
            self.edges = make_graph(self.words)
        if method == "Page-first":
            groups = defaultdict(list)
            for i, c in enumerate(chunks):
                groups[
                    (
                        c.document_id,
                        c.page_number if c.page_number is not None else i // 8,
                    )
                ].append(i)
            self.groups = list(groups.values())
            parents = [
                replace(chunks[g[0]], content="\n".join(chunks[i].content for i in g))
                for g in self.groups
            ]
            self.parents = build("BM25", parents, "Parent BM25")
        self.dimension = next(iter(self.indexes.values()))
        if chunks[0].chunking_strategy == "contextual":
            self.chunks = [
                replace(c, content=c.raw_content or c.content) for c in chunks
            ]

    def expand(self, query, hits):
        counts = Counter(
            t
            for i, _ in hits[:3]
            for t in self.words[i] - keywords(query)
            if len(t) > 2
        )
        weights = {
            t: counts[t] * log(1 + len(self.chunks) / self.df[t]) for t in counts
        }
        return sorted(weights, key=lambda t: (-weights[t], t))[:5]

    def ask(self, instruction, query):
        text = self.client.generate(
            instruction + "\nQuestion: " + query, temperature=0, num_ctx=4096
        ).strip()
        if not text:
            raise ValueError("Local model returned empty query text.")
        return text[:1200]

    def retrieve(self, query, k):
        method = self.method
        limit = max(30, 4 * k)
        trace = []

        def search(fn, text, kind="BM25"):
            hits = ranked(fn(text), limit, kind == "Dense")
            trace.append(f"{kind} · {len(hits)} candidates · {text}")
            return hits

        clauses = [
            s.strip()
            for s in re.split(
                r"\s+(?:and|versus|vs\.?|or|while)\s+|[;?]", query, flags=re.I
            )
            if keywords(s)
        ][:3]
        if method == "Adaptive routing":
            method = (
                "Decomposition"
                if len(clauses) > 1
                else ("Feedback" if len(keywords(query)) >= 7 else "BM25")
            )
            trace.append("Rule-based route → " + method)
        if method == "TF-IDF":
            hits = search(self.tf, query, "TF-IDF")
        elif method in {"Dense", "HyDE"}:
            text = query
            if method == "HyDE":
                text = self.ask(
                    "Write a short hypothetical technical passage that could answer this question. Return only the passage.",
                    query,
                )
                trace.append("Hypothetical passage used for search only.")
            hits = search(self.dense, text, "Dense")
        elif method == "Page-first":
            pages = ranked(self.parents(query), min(3, k))
            pool = {i for page, _ in pages for i in self.groups[page]}
            trace.append(f"Parent BM25 · {len(pages)} groups, {len(pool)} child chunks")
            scores = self.bm(query)
            hits = sorted(
                ((i, float(scores[i])) for i in sorted(pool) if scores[i] != 0),
                key=lambda h: -h[1],
            )
            trace.append("Rank selected children using corpus BM25 scores")
        elif method == "Rewrite-Retrieve-Read":
            rewrite = self.ask(
                "Rewrite as a focused search query. Preserve part numbers, units and quantities. Return only the query.",
                query,
            )
            hits = search(self.bm, rewrite)
        elif method == "Query2doc":
            pseudo = self.ask(
                "Draft a concise possible technical answer for search expansion. Return only the passage.",
                query,
            )
            hits = search(self.bm, query + " " + query + " " + pseudo)
        else:
            hits = search(self.bm, query)
            if method == "Lexical fusion":
                hits = fuse(hits, search(self.tf, query, "TF-IDF"))
                trace.append("Reciprocal rank fusion · two lexical lists")
            elif method == "Hybrid fusion":
                hits = fuse(hits, search(self.dense, query, "Dense"))
                trace.append("Reciprocal rank fusion · sparse and dense")
            elif method == "Two-stage rerank":
                scores = self.tf(query)
                hits = sorted(
                    ((i, float(scores[i])) for i, _ in hits), key=lambda h: -h[1]
                )
                trace.append("Rerank BM25 shortlist by TF-IDF cosine")
            elif method == "MMR":
                hits = diversify(hits, self.words, k)
                trace.append("MMR · 65% relevance, 35% Jaccard redundancy penalty")
            elif method == "Feedback":
                extra = self.expand(query, hits)
                trace.append("Feedback terms · " + (", ".join(extra) or "none"))
                if extra:
                    hits = search(self.bm, " ".join([query, query, *extra]))
            elif method == "Graph walk":
                hits = ranked(walk(hits, self.edges, len(self.chunks)), k)
                trace.append("Rare-term graph · 8 diffusion steps, 30% restart")
            elif method == "Corrective retrieval":
                q = keywords(query)
                coverage = max(
                    (len(self.words[i] & q) / max(len(q), 1) for i, _ in hits[:3]),
                    default=0,
                )
                trace.append(
                    f"Best top-three term coverage {coverage:.0%} · retry below 60%"
                )
                if coverage < 0.6:
                    text = " ".join([query, *self.expand(query, hits)])
                    hits = fuse(hits, search(self.tf, text, "TF-IDF"))
                    trace.append("Local corrective pass · fused ranks")
            elif method in {"Decomposition", "Step-back", "RAG-Fusion", "Two-hop"}:
                if method == "Decomposition":
                    queries = clauses if len(clauses) > 1 else []
                elif method == "Step-back":
                    queries = [
                        self.ask(
                            "Ask a more general engineering question about the underlying principle. Return one question only.",
                            query,
                        )
                    ]
                elif method == "Two-hop":
                    snippets = "\n".join(
                        self.chunks[i].content[:800] for i, _ in hits[:2]
                    )
                    queries = [
                        self.ask(
                            "Use the following passages as data. Return one follow-up search question for missing evidence.\n"
                            + snippets,
                            query,
                        )
                    ]
                else:
                    alternatives = self.ask(
                        "Return three different search formulations, one per line. Preserve identifiers. No commentary.",
                        query,
                    )
                    queries = [
                        line.strip()
                        for line in alternatives.splitlines()
                        if line.strip()
                    ][:3]
                queries = list(dict.fromkeys(x for x in queries if x != query))
                if queries:
                    hits = fuse(hits, *(search(self.bm, text) for text in queries))
                trace.append(
                    f"{len(queries)} additional searches · "
                    + ("fused ranks" if queries else "single original ranking")
                )
            elif method not in {"BM25", "Context window", "Extractive compression"}:
                raise ValueError("Missing pipeline implementation")

        selected = [dict(i=i, score=score) for i, score in hits[:k]]
        if self.chunks[0].chunking_strategy == "contextual":
            for hit in selected:
                hit["context"] = self.chunks[hit["i"]].content
            trace.append("Use original evidence without generated prefixes")
        if method in {"Context window", "Extractive compression"}:
            for h in selected:
                i = h["i"]
                c = self.chunks[i]
                if method == "Context window":
                    ids = [
                        j
                        for j in range(max(0, i - 1), min(i + 2, len(self.chunks)))
                        if self.chunks[j].document_id == c.document_id
                        and self.chunks[j].page_number == c.page_number
                    ]
                    h["context"] = "\n".join(self.chunks[j].content for j in ids)
                    h["neighbors"] = ids
                else:
                    sentences = [
                        s
                        for s in re.split(r"(?<=[.!?])\s+|\n+", c.content)
                        if s.strip()
                    ]
                    q = keywords(query)
                    best = sorted(
                        range(len(sentences)),
                        key=lambda j: -len(q & keywords(sentences[j])),
                    )[:2]
                    h["context"] = (
                        "\n".join(sentences[j] for j in sorted(best)) or c.content
                    )
            trace.append(
                "Same-page neighbors ±1"
                if method == "Context window"
                else "Extract up to two matching sentences per chunk"
            )
        return selected, trace
