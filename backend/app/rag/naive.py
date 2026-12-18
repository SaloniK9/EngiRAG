from app.domain import SearchResult
from app.generation.generator import build_prompt_for_template


def build_prompt(query: str, sources: list[SearchResult]) -> str:
    prompt, _ = build_prompt_for_template("strict_grounded", query, sources)
    return prompt
