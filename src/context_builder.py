"""Сборка контекста: запрос + найденные фрагменты с ID, текстом,
источником и оценкой релевантности.

Запуск из корня репозитория:
    python -m src.context_builder "Какие задачи просрочены?"
    python -m src.context_builder "Кто отвечает за TASK-003?" --top-k 3 --format text
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .chunker import Chunk, chunk_documents
from .document_loader import DEFAULT_DOCUMENTS_DIR, load_documents
from .retriever import DEFAULT_TOP_K, BM25Retriever


class ContextBuilder:
    def __init__(self, documents_dir: str | Path = DEFAULT_DOCUMENTS_DIR):
        self.documents = load_documents(documents_dir)
        self.chunks: list[Chunk] = chunk_documents(self.documents)
        self.retriever = BM25Retriever(self.chunks)

    def build(self, query: str, top_k: int = DEFAULT_TOP_K) -> dict:
        results = self.retriever.search(query, top_k=top_k)
        return {
            "query": query,
            "top_k": top_k,
            "retrieved": len(results),
            "results": [
                {
                    "rank": rank,
                    "chunk_id": r.chunk.chunk_id,
                    "source": r.chunk.source,
                    "section": r.chunk.section,
                    "score": round(r.score, 4),
                    "text": r.chunk.text,
                }
                for rank, r in enumerate(results, start=1)
            ],
        }


def format_context(context: dict) -> str:
    """Текстовое представление контекста (например, для подстановки в промпт LLM)."""
    lines = [f"Запрос: {context['query']}", ""]
    if not context["results"]:
        lines.append("Релевантные фрагменты не найдены.")
    for r in context["results"]:
        lines.append(
            f"[{r['rank']}] {r['chunk_id']} | источник: {r['source']} | "
            f"раздел: {r['section']} | score={r['score']}"
        )
        lines.append(r["text"])
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Поиск контекста по документам проекта (BM25)")
    parser.add_argument("query", help="Поисковый запрос")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--docs", default=str(DEFAULT_DOCUMENTS_DIR), help="Каталог с .md")
    parser.add_argument("--format", choices=["json", "text"], default="json")
    args = parser.parse_args(argv)

    context = ContextBuilder(args.docs).build(args.query, top_k=args.top_k)
    if args.format == "json":
        json.dump(context, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
    else:
        sys.stdout.write(format_context(context))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
