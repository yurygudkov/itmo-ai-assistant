import re
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

ROOT = Path(__file__).parent / "data" / "materials"
CATALOG = {
    "mcp": "MCP и инструменты",
    "context": "Контекстное окно и структурированный вывод",
    "reliability": "Идемпотентность и доставка",
}


class MaterialHit(BaseModel):
    id: str
    title: str
    excerpt: str


class SearchResult(BaseModel):
    hits: list[MaterialHit]


def catalog() -> dict:
    return {"materials": [{"id": key, "title": title} for key, title in CATALOG.items()]}


def search(
    query: Annotated[str, Field(min_length=1, max_length=400)],
    limit: Annotated[int, Field(ge=1, le=3)] = 2,
) -> SearchResult:
    """Найти в локальных учебных материалах подходящие фрагменты с названиями и ID источников."""
    terms = {word for word in re.findall(r"\w{3,}", query.casefold())}
    ranked = []
    for key, title in CATALOG.items():
        excerpt = (ROOT / f"{key}.md").read_text(encoding="utf-8-sig").partition("\n")[2].strip()
        words = {word for word in re.findall(r"\w{3,}", (title + excerpt).casefold())}
        score = sum(
            any(
                term == word
                or (
                    min(len(term), len(word)) >= 6
                    and term[:6] == word[:6]
                    and abs(len(term) - len(word)) <= 4
                )
                for word in words
            )
            for term in terms
        )
        if score:
            ranked.append((score, MaterialHit(id=key, title=title, excerpt=excerpt[:450])))
    return SearchResult(hits=[item for _, item in sorted(ranked, key=lambda x: -x[0])[:limit]])
