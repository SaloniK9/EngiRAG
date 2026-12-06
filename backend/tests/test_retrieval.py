import math

import pytest

from app.domain import Chunk, SearchResult
from app.retrieval.bm25 import BM25Retriever, tokenize
from app.retrieval.dense import DenseRetriever
from app.retrieval.graph import GraphRetriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranking import LexicalReranker
from app.rag.agentic import route_query


def _chunk(
    identifier: str,
    content: str,
    document_name: str = "manual.pdf",
    section_heading: str | None = None,
) -> Chunk:
    return Chunk(
        id=identifier,
        document_id="doc",
        document_name=document_name,
        content=content,
        source_location="page 2",
        section_heading=section_heading,
    )


def test_bm25_retrieves_split_vcc2_table_evidence_for_l293d_query() -> None:
    chunks = [
        _chunk(
            "unrelated-vcc2-note",
            "For the L293D, VCC2 should fall within the limits described in the "
            "Recommended Operating Conditions. The drivers use a separate supply.",
            "02_L293D.pdf",
        ),
        _chunk(
            "unrelated-device-description",
            "The L293D provides bidirectional drive currents. VCC2 is the power "
            "supply for the drivers.",
            "02_L293D.pdf",
        ),
        _chunk(
            "other-device-supply-range",
            "The supply voltage range specified in Recommended Operating Conditions "
            "for this device is wide.",
            "01_LM358.pdf",
        ),
        Chunk(
            id="vcc2-table",
            document_id="doc",
            document_name="02_L293D.pdf",
            content=(
                "Table:\nNAME | NO. | DESCRIPTION\n"
                "V\nCC2 | 8 | Power VCC for drivers 4.5 V to 36 V"
            ),
            page_number=3,
            section_heading="VCC2",
            source_location="page 3, table",
            metadata={"content_type": "table"},
        ),
    ]

    results = BM25Retriever().retrieve(
        "For the L293D, what VCC2 supply range is specified for the drivers?",
        chunks,
        3,
    )

    assert any(
        result.chunk.id == "vcc2-table" and "4.5 V to 36 V" in result.chunk.content
        for result in results
    )


def test_bm25_ranks_exact_engineering_terms_and_case_sensitive_units() -> None:
    chunks = [
        _chunk("wrong-unit", "The limit is 10 mPa."),
        _chunk("right-unit", "The limit is 10 MPa."),
        _chunk("other", "The operating temperature is 80 C."),
    ]

    results = BM25Retriever().retrieve("10 MPa", chunks, 2)

    assert results[0].chunk.id == "right-unit"
    assert "10" in tokenize("10 MPa")
    assert "MPa" in tokenize("10 MPa")


def test_dense_retrieval_ranks_by_cosine_similarity() -> None:
    vectors = {
        "query": [1.0, 0.0],
        "steel pressure rating": [0.9, 0.1],
        "pump curve": [0.0, 1.0],
    }
    retriever = DenseRetriever(lambda texts: [vectors[text] for text in texts])
    chunks = [_chunk("steel", "steel pressure rating"), _chunk("pump", "pump curve")]

    results = retriever.retrieve("query", chunks, 2)

    assert results[0].chunk.id == "steel"
    assert math.isclose(results[0].score, 0.9 / math.sqrt(0.82))


def test_dense_retrieval_rejects_mismatched_dimensions() -> None:
    retriever = DenseRetriever(lambda _: [[1.0, 0.0], [1.0]])
    with pytest.raises(ValueError, match="dimensions"):
        retriever.retrieve("query", [_chunk("a", "text")], 1)


def test_hybrid_rrf_fuses_duplicate_chunks() -> None:
    chunks = [_chunk("a", "pressure"), _chunk("b", "temperature")]
    bm25 = [
        SearchResult(chunk=chunks[0], score=2.0, rank=1),
        SearchResult(chunk=chunks[1], score=1.0, rank=2),
    ]
    dense = [
        SearchResult(chunk=chunks[1], score=0.9, rank=1),
        SearchResult(chunk=chunks[0], score=0.8, rank=2),
    ]

    results = HybridRetriever(rrf_k=60).fuse([bm25, dense], 2)

    assert len(results) == 2
    assert {result.chunk.id for result in results} == {"a", "b"}


def test_lexical_reranker_boosts_query_term_overlap() -> None:
    chunks = [
        _chunk("specific", "Maximum pressure is 10 MPa."),
        _chunk("general", "The manual discusses equipment safety."),
    ]
    candidates = [
        SearchResult(chunk=chunks[1], score=1.0, rank=1),
        SearchResult(chunk=chunks[0], score=0.5, rank=2),
    ]

    results = LexicalReranker().rerank("maximum pressure MPa", candidates, 2)

    assert results[0].chunk.id == "specific"


def test_graph_retriever_matches_engineering_entities() -> None:
    chunks = [
        _chunk("range", "VCC2 supply range is 4.5 V to 36 V."),
        _chunk("unrelated", "Mount the unit on a vibration-resistant plate."),
    ]

    results = GraphRetriever().retrieve("What is the VCC2 voltage range?", chunks, 2)

    assert results and results[0].chunk.id == "range"


def test_agent_routes_engineering_values_to_hybrid() -> None:
    primary, tools = route_query("What is the maximum pressure?", [_chunk("a", "10 MPa")])

    assert primary == "hybrid"
    assert "bm25" in tools
    assert "graph" in tools
