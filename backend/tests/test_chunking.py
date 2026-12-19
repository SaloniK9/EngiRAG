import pytest
import tiktoken

from app.chunking import (
    CHUNKER_REGISTRY,
    ContextualChunker,
    FixedSizeChunker,
    ParentChildChunker,
    RecursiveChunker,
    SemanticChunker,
    SentenceChunker,
    SentenceWindowChunker,
    SlidingWindowChunker,
    StructureAwareChunker,
    expand_retrieved_context,
    get_chunker,
)
from app.chunking.base import tail_text
from app.domain import DocumentSegment, SearchResult
from app.embeddings.ollama import OllamaUnavailableError


def _segment(text: str, *, page_number: int = 4, section_heading: str = "3.2 Pressure") -> DocumentSegment:
    return DocumentSegment(
        document_id="doc-1",
        document_name="spec.txt",
        content=text,
        page_number=page_number,
        section_heading=section_heading,
        source_location=f"page {page_number}",
        metadata={"revision": "A"},
    )


def _table_segment() -> DocumentSegment:
    return DocumentSegment(
        document_id="doc-1",
        document_name="spec.txt",
        content=(
            "Table:\nParameter | Limit\n"
            "Burst pressure | 10 MPa\nLeakage tolerance | 10 mPa"
        ),
        page_number=2,
        section_heading="Limits",
        source_location="page 2, table",
        metadata={"content_type": "table"},
    )


class _FakeSemanticOllama:
    def __init__(self, vectors: list[list[float]]) -> None:
        self.vectors = vectors
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return self.vectors[: len(texts)]


class _FakeContextualOllama:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return "Summary: Valve pressure specification section."


class _OfflineOllama:
    def embed(self, texts: list[str]) -> list[list[float]]:
        raise OllamaUnavailableError("Ollama embedding service offline")

    def generate(self, prompt: str) -> str:
        raise OllamaUnavailableError("Ollama generation service offline")


def test_registry_exposes_all_strategies_and_rejects_unknown() -> None:
    expected = {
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
    assert set(CHUNKER_REGISTRY) == expected
    for name in expected:
        assert get_chunker(name).strategy == name

    with pytest.raises(ValueError, match="Unsupported chunking strategy"):
        get_chunker("unknown_strategy")


def test_fixed_chunking_keeps_metadata_and_overlaps() -> None:
    chunks = FixedSizeChunker().chunk([_segment("abcdefghij")], 6, 2)

    assert [chunk.content for chunk in chunks] == ["abcdef", "efghij"]
    assert chunks[0].page_number == 4
    assert chunks[0].section_heading == "3.2 Pressure"
    assert chunks[0].metadata == {"revision": "A"}
    assert chunks[0].id != chunks[1].id


def test_fixed_chunking_rejects_invalid_overlap() -> None:
    try:
        FixedSizeChunker().chunk([_segment("abc")], 5, 5)
    except ValueError as error:
        assert "chunk_overlap" in str(error)
    else:
        raise AssertionError("Invalid overlap should be rejected.")


def test_recursive_chunking_prefers_paragraph_boundaries() -> None:
    chunks = RecursiveChunker().chunk(
        [_segment("First paragraph.\n\nSecond paragraph.")],
        20,
        0,
    )

    assert [chunk.content for chunk in chunks] == [
        "First paragraph.",
        "Second paragraph.",
    ]
    assert all(chunk.chunking_strategy == "recursive" for chunk in chunks)


def test_recursive_chunking_applies_overlap_within_size_limit() -> None:
    chunks = RecursiveChunker().chunk(
        [_segment("First paragraph.\n\nSecond paragraph.")],
        24,
        5,
    )

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 24 for chunk in chunks)
    assert chunks[1].content.startswith(chunks[0].content[-5:])


def test_fixed_chunking_keeps_table_rows_with_headers() -> None:
    chunks = FixedSizeChunker().chunk([_table_segment()], 48, 0)

    assert len(chunks) == 2
    assert all("Parameter | Limit" in chunk.content for chunk in chunks)
    assert "Burst pressure | 10 MPa" in chunks[0].content
    assert "Leakage tolerance | 10 mPa" in chunks[1].content
    assert chunks[1].source_location == "page 2, table"


def test_fixed_token_chunking_respects_token_limit_and_overlap() -> None:
    source = (
        "Rated pressure is 10 MPa. Maximum operating temperature is 80 C. "
        "Inspection interval is 500 hours."
    )
    chunks = FixedSizeChunker().chunk([_segment(source)], 8, 2, "tokens")
    encoding = tiktoken.get_encoding("cl100k_base")

    assert len(chunks) > 1
    assert all(len(encoding.encode(chunk.content)) <= 8 for chunk in chunks)
    assert any("10 MPa" in chunk.content for chunk in chunks)
    assert chunks[1].content.startswith(tail_text(chunks[0].content, 2, "tokens"))


def test_sentence_chunking_respects_bounds_units_and_metadata() -> None:
    source = (
        "Rated pressure is 10 MPa. Leakage limit is 10 mPa. "
        "Operating temperature is 80 C. Inspection interval is 500 hours."
    )
    char_chunks = SentenceChunker().chunk([_segment(source)], 60, 25, "chars")
    assert len(char_chunks) >= 2
    assert all(len(chunk.content) <= 60 for chunk in char_chunks)
    assert any("10 MPa" in chunk.content and "10 mPa" in chunk.content for chunk in char_chunks)
    assert all(chunk.page_number == 4 and chunk.metadata == {"revision": "A"} for chunk in char_chunks)

    token_chunks = SentenceChunker().chunk([_segment(source)], 14, 4, "tokens")
    encoding = tiktoken.get_encoding("cl100k_base")
    assert len(token_chunks) >= 2
    assert all(len(encoding.encode(chunk.content)) <= 14 for chunk in token_chunks)

    table_chunks = SentenceChunker().chunk([_table_segment()], 50, 0)
    assert len(table_chunks) == 2
    assert all("Parameter | Limit" in chunk.content for chunk in table_chunks)


def test_structure_aware_chunking_preserves_headings_and_table_blocks() -> None:
    document = (
        "# 1. Overview\n"
        "System rated at 10 MPa nominal.\n\n"
        "## 1.1 Limits\n"
        "Table 1:\n"
        "Metric | Value\n"
        "High | 10 MPa\n"
        "Low | 10 mPa\n\n"
        "## 1.2 Notes\n"
        "Verify relief valve every 500 hours."
    )
    chunks = StructureAwareChunker().chunk([_segment(document)], 120, 0)

    assert len(chunks) >= 3
    headings = [chunk.section_heading for chunk in chunks]
    assert "1. Overview" in headings
    assert "1.1 Limits" in headings
    assert "1.2 Notes" in headings
    table_chunk = next(chunk for chunk in chunks if "Metric | Value" in chunk.content)
    assert "High | 10 MPa" in table_chunk.content
    assert "Low | 10 mPa" in table_chunk.content
    assert table_chunk.metadata["content_type"] == "table"
    assert table_chunk.page_number == 4
    assert table_chunk.metadata["revision"] == "A"


def test_sliding_window_chunking_maintains_high_overlap_and_tokens() -> None:
    source = (
        "Sentence one sets 10 MPa. "
        "Sentence two sets 10 mPa. "
        "Sentence three sets 80 C. "
        "Sentence four sets 500 h."
    )
    char_chunks = SlidingWindowChunker().chunk([_segment(source)], 55, 30, "chars")
    assert len(char_chunks) >= 3
    assert "Sentence two sets 10 mPa." in char_chunks[0].content
    assert "Sentence two sets 10 mPa." in char_chunks[1].content
    assert all(chunk.page_number == 4 for chunk in char_chunks)

    token_chunks = SlidingWindowChunker().chunk([_segment(source)], 10, 6, "tokens")
    encoding = tiktoken.get_encoding("cl100k_base")
    assert len(token_chunks) >= 3
    assert all(len(encoding.encode(chunk.content)) <= 10 for chunk in token_chunks)


def test_parent_child_chunking_links_parents_and_expands_context() -> None:
    source = (
        "Section 3.2 specifies rated burst pressure at 10 MPa for continuous duty. "
        "Leakage allowance must remain below 10 mPa across the seal assembly. "
        "Thermal testing is performed at 80 C for 500 hours."
    )
    chunks = ParentChildChunker().chunk(
        [_segment(source)],
        chunk_size=75,
        chunk_overlap=15,
        parent_chunk_size=220,
    )

    assert len(chunks) >= 2
    assert all(chunk.parent_id is not None for chunk in chunks)
    assert all(chunk.parent_content is not None for chunk in chunks)
    assert all(len(chunk.content) <= 75 for chunk in chunks)
    assert len({chunk.parent_id for chunk in chunks}) == 1
    assert "10 MPa" in chunks[0].parent_content
    assert "500 hours" in chunks[0].parent_content

    expanded = expand_retrieved_context(
        [
            SearchResult(chunk=chunks[0], score=0.9, rank=1),
            SearchResult(chunk=chunks[1], score=0.8, rank=2),
        ],
        chunks,
    )
    assert len(expanded) == 1
    assert expanded[0].chunk.content == chunks[0].parent_content


def test_sentence_window_chunking_indexes_sentences_and_expands_window() -> None:
    source = (
        "First sentence gives context. "
        "Second sentence states 10 MPa limit. "
        "Third sentence states 10 mPa tolerance. "
        "Fourth sentence gives inspection interval."
    )
    chunks = SentenceWindowChunker().chunk(
        [_segment(source)],
        chunk_size=200,
        chunk_overlap=0,
        window_size=1,
    )

    assert len(chunks) == 4
    assert chunks[1].content == "Second sentence states 10 MPa limit."
    assert chunks[1].metadata["window_size"] == 1

    expanded = expand_retrieved_context(
        [SearchResult(chunk=chunks[1], score=1.0, rank=1)],
        chunks,
    )
    assert len(expanded) == 1
    assert expanded[0].chunk.content == (
        "First sentence gives context. "
        "Second sentence states 10 MPa limit. "
        "Third sentence states 10 mPa tolerance."
    )
    assert "Fourth sentence" not in expanded[0].chunk.content


def test_semantic_chunking_splits_on_similarity_drop_and_surfaces_offline_error() -> None:
    source = (
        "Operating pressure is 10 MPa. "
        "Proof pressure is 15 MPa. "
        "Electrical supply is 24 V DC."
    )
    ollama = _FakeSemanticOllama(
        [
            [1.0, 0.0],
            [0.98, 0.1],
            [0.0, 1.0],
        ]
    )
    chunks = SemanticChunker(ollama=ollama).chunk(
        [_segment(source)],
        chunk_size=200,
        chunk_overlap=0,
        similarity_threshold=0.8,
    )

    assert len(chunks) == 2
    assert "10 MPa" in chunks[0].content and "15 MPa" in chunks[0].content
    assert chunks[1].content == "Electrical supply is 24 V DC."
    assert chunks[0].metadata["similarity_threshold"] == 0.8
    assert chunks[0].page_number == 4

    with pytest.raises(OllamaUnavailableError, match="offline"):
        SemanticChunker(ollama=_OfflineOllama()).chunk([_segment(source)], 200, 0)

    with pytest.raises(OllamaUnavailableError, match="required"):
        SemanticChunker(ollama=None).chunk([_segment(source)], 200, 0)


def test_contextual_chunking_stores_raw_and_contextual_text_and_surfaces_offline_error() -> None:
    source = "Rated burst pressure is 10 MPa and leakage limit is 10 mPa."
    ollama = _FakeContextualOllama()
    chunks = ContextualChunker(ollama=ollama).chunk(
        [_segment(source)],
        chunk_size=200,
        chunk_overlap=0,
    )

    assert len(chunks) == 1
    assert chunks[0].raw_content == source
    assert chunks[0].content.startswith("Summary: Valve pressure specification section.")
    assert source in chunks[0].content
    assert chunks[0].metadata["raw_content"] == source
    assert chunks[0].page_number == 4

    with pytest.raises(OllamaUnavailableError, match="offline"):
        ContextualChunker(ollama=_OfflineOllama()).chunk([_segment(source)], 200, 0)

    with pytest.raises(OllamaUnavailableError, match="required"):
        ContextualChunker(ollama=None).chunk([_segment(source)], 200, 0)


def test_structure_aware_respects_preserve_tables_flag() -> None:
    document = (
        "## 1.1 Limits\n"
        "Metric | Value\n"
        "High | 10 MPa\n"
        "Low | 10 mPa"
    )
    preserved = StructureAwareChunker().chunk(
        [_segment(document)], 40, 0, preserve_tables=True
    )
    assert all(chunk.metadata.get("preserve_tables") is True for chunk in preserved)
    assert any(chunk.metadata.get("content_type") == "table" for chunk in preserved)

    unpreserved = StructureAwareChunker().chunk(
        [_segment(document)], 40, 0, preserve_tables=False
    )
    assert all(chunk.metadata.get("preserve_tables") is False for chunk in unpreserved)
    assert all(chunk.metadata.get("content_type") != "table" for chunk in unpreserved)


def test_contextual_chunker_supports_prompt_modes() -> None:
    source = "Rated burst pressure is 10 MPa."
    off_chunks = ContextualChunker(ollama=None).chunk(
        [_segment(source)], 200, 0, context_prompt_mode="off"
    )
    assert len(off_chunks) == 1
    assert off_chunks[0].content == source
    assert off_chunks[0].raw_content == source
    assert off_chunks[0].metadata["context_prompt_mode"] == "off"

    ollama = _FakeContextualOllama()
    detailed_chunks = ContextualChunker(ollama=ollama).chunk(
        [_segment(source)], 200, 0, context_prompt_mode="detailed"
    )
    assert len(detailed_chunks) == 1
    assert "operating conditions" in ollama.prompts[0]
    assert detailed_chunks[0].metadata["context_prompt_mode"] == "detailed"
