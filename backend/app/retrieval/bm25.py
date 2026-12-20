import re

from collections import Counter
from math import log

from rank_bm25 import BM25Okapi

from app.domain import Chunk, SearchResult

_TOKEN_PATTERN = re.compile(
    r"[A-Za-z0-9]+(?:[._/%+-][A-Za-z0-9]+)*|[^\w\s]",
    flags=re.UNICODE,
)
_VCC_REFERENCE_PATTERN = re.compile(r"\bV\s*CC\s*(\d+)\b", flags=re.IGNORECASE)
_MODEL_IDENTIFIER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9]*\d[A-Za-z0-9]*(?![A-Za-z0-9])"
)
_QUERY_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "should",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "which",
        "who",
        "with",
    }
)
_QUERY_SYMBOLS = frozenset({"%", "+", "-", "<", ">", "±"})


def tokenize(text: str) -> list[str]:
    normalized = _VCC_REFERENCE_PATTERN.sub(r"VCC\1", text)
    return _TOKEN_PATTERN.findall(normalized)


class BM25Retriever:
    def retrieve(
        self,
        query: str,
        chunks: list[Chunk],
        top_k: int,
    ) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")
        query_tokens = [
            token
            for token in tokenize(query)
            if token.casefold() not in _QUERY_STOPWORDS
            and (any(character.isalnum() for character in token) or token in _QUERY_SYMBOLS)
        ]
        if not query_tokens or not chunks:
            return []
        query_identifiers = {
            token.casefold()
            for token in query_tokens
            if _MODEL_IDENTIFIER_PATTERN.fullmatch(token)
        }
        matching_documents = {
            chunk.document_name
            for chunk in chunks
            if query_identifiers
            & {
                identifier.casefold()
                for identifier in _MODEL_IDENTIFIER_PATTERN.findall(
                    chunk.document_name
                )
            }
        }
        if matching_documents:
            chunks = [
                chunk for chunk in chunks if chunk.document_name in matching_documents
            ]
        corpus = [
            tokenize(f"{chunk.section_heading or ''}\n{chunk.content}")
            for chunk in chunks
        ]
        if not any(corpus):
            return []
        model = BM25Okapi(corpus)
        if len(corpus) <= 2:
            # Plain Okapi gives zero weight to terms present in exactly half the chunks.
            df = Counter(term for row in corpus for term in set(row))
            model.idf = {
                term: log(1 + (len(corpus) - count + 0.5) / (count + 0.5))
                for term, count in df.items()
            }
        scores = model.get_scores(query_tokens)
        ranked = sorted(
            ((i, v) for i, v in enumerate(scores) if v != 0),
            key=lambda item: (-float(item[1]), item[0]),
        )
        return [
            SearchResult(chunk=chunks[index], score=float(score), rank=rank)
            for rank, (index, score) in enumerate(ranked[:top_k], start=1)
        ]
