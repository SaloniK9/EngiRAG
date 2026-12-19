from app.domain import Chunk


ENGINEERING_VALUE_TERMS = (
    "range",
    "rating",
    "limit",
    "maximum",
    "minimum",
    "pressure",
    "temperature",
    "voltage",
    "current",
    "load",
)


def route_query(query: str, chunks: list[Chunk]) -> tuple[str, list[str]]:
    normalized = query.casefold()
    tools: list[str] = []

    if any(term in normalized for term in ENGINEERING_VALUE_TERMS):
        tools.append("hybrid")
    else:
        tools.append("dense")

    tools.append("graph")
    tools.append("bm25")
    return tools[0], tools
