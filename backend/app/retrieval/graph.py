import re

from app.domain import Chunk, SearchResult


_ENTITY_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Za-z][A-Za-z0-9]*\d[A-Za-z0-9]*|"
    r"\d+(?:\.\d+)?\s?(?:MPa|kPa|Pa|kN|N|V|A|mA|°C|C|mm|cm|m|Hz|rpm|%))"
    r"(?![A-Za-z0-9])",
    flags=re.IGNORECASE,
)


def extract_entities(text: str) -> set[str]:
    return {match.casefold().replace(" ", "") for match in _ENTITY_PATTERN.findall(text)}


class GraphRetriever:
    def retrieve(self, query: str, chunks: list[Chunk], top_k: int) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")

        query_entities = extract_entities(query)
        scored: list[tuple[int, int, Chunk]] = []
        for index, chunk in enumerate(chunks):
            chunk_entities = extract_entities(
                f"{chunk.document_name} {chunk.section_heading or ''} {chunk.content}"
            )
            overlap = len(query_entities & chunk_entities)
            if overlap:
                scored.append((overlap, -index, chunk))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            SearchResult(chunk=chunk, score=float(overlap), rank=rank)
            for rank, (overlap, _, chunk) in enumerate(scored[:top_k], start=1)
        ]
