"""Local indexes and ranking utilities shared across experiment pipelines."""

from collections import Counter
from math import log, sqrt

import numpy as np
from rank_bm25 import BM25Okapi

from app.retrieval.bm25 import tokenize


def terms(text):
    return [t.casefold() for t in tokenize(text) if any(c.isalnum() for c in t)]


def unit_vectors(vectors):
    m = np.asarray(vectors, dtype=np.float32)
    if not np.isfinite(m).all():
        raise ValueError("Non-finite embedding.")
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)


def build_index(method, chunks, client, checkpoint, sample=None):
    """Build once per arm. Both lexical indexes use identical tokens and corpus."""
    texts = [c.content for c in chunks]
    if method == "Dense":
        vectors = []
        for start in range(0, len(texts), 24):
            checkpoint(f"Embedding {start} / {len(texts)}")
            vectors.extend(client.embed(texts[start : start + 24]))
        matrix = unit_vectors(vectors)
        if sample is not None:
            sample["kind"] = "Normalized coordinates · first 12 dimensions"
            sample["rows"] = [
                [str(i + 1), round(float(v), 5)] for i, v in enumerate(matrix[0, :12])
            ]
            if len(matrix) > 1:
                sample["cosine"] = round(float(matrix[0] @ matrix[1]), 5)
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
        # With two chunks a term occurring once gets IDF=0 in Okapi.
        # Use positive smoothed IDF on tiny corpora to retain actual matches.
        if len(corpus) <= 2:
            index.idf = {
                term: log(1 + (len(corpus) - df + 0.5) / (df + 0.5))
                for term, df in vocab.items()
            }
        if sample is not None:
            sample["kind"] = "Inverse document frequency"
            sample["rows"] = [
                [t, round(float(index.idf[t]), 5)] for t in dict.fromkeys(corpus[0])
            ][:12]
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

    if sample is not None:
        sample["kind"] = "Normalized TF-IDF weights"
        sample["rows"] = [[t, round(v, 5)] for t, v in list(rows[0].items())[:12]]
        if len(rows) > 1:
            sample["cosine"] = round(
                sum(v * rows[1].get(t, 0) for t, v in rows[0].items()), 5
            )

    def cosine(query):
        q = vector(terms(query))
        return [sum(row.get(t, 0) * weight for t, weight in q.items()) for row in rows]

    return cosine, len(vocab)
