"""Оценка качества поиска: Recall@5 и разбор ошибок.

Запуск из корня репозитория:
    python -m evaluation.evaluate
    python -m evaluation.evaluate --k 5 --output evaluation/results.json

Метрики:
- Recall@k (основная): доля эталонных фрагментов запроса, попавших в top-k;
  усредняется по запросам (macro).
- Hit@k: доля запросов, где в top-k есть хотя бы один эталонный фрагмент.
- Source Recall@k: то же, что Recall@k, но на уровне файлов-источников.
- MRR: средний обратный ранг первого эталонного фрагмента.

Для каждого пропущенного фрагмента в results.json пишется его фактический
ранг, оценка, что заняло top-k вместо него и какие термины запроса
отсутствуют во фрагменте после нормализации (основная причина промахов BM25).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from src.context_builder import ContextBuilder
from src.document_loader import DEFAULT_DOCUMENTS_DIR, PROJECT_ROOT
from src.text_processing import tokenize

DEFAULT_CASES = PROJECT_ROOT / "data" / "test_cases.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluation" / "results.json"


def load_cases(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["cases"]


def evaluate(builder: ContextBuilder, cases: list[dict], k: int = 5) -> dict:
    retriever = builder.retriever
    by_id = {c.chunk_id: c for c in builder.chunks}

    unknown = sorted({cid for case in cases for cid in case["relevant_chunks"] if cid not in by_id})
    if unknown:
        raise ValueError(f"В test_cases.json есть несуществующие ID фрагментов: {unknown}")

    per_case = []
    for case in cases:
        relevant = list(dict.fromkeys(case["relevant_chunks"]))
        relevant_sources = sorted({by_id[cid].source for cid in relevant})

        full_ranking = retriever.search(case["query"], top_k=len(builder.chunks))
        rank_of = {sc.chunk.chunk_id: (i, sc.score) for i, sc in enumerate(full_ranking, start=1)}
        top = full_ranking[:k]
        top_ids = [sc.chunk.chunk_id for sc in top]
        top_sources = {sc.chunk.source for sc in top}

        found = [cid for cid in relevant if cid in top_ids]
        missed = [cid for cid in relevant if cid not in top_ids]
        first_rank = next((i for i, cid in enumerate(top_ids, start=1) if cid in relevant), None)

        query_terms = list(dict.fromkeys(tokenize(case["query"], retriever.default_year)))
        misses = []
        for cid in missed:
            chunk_terms = set(tokenize(by_id[cid].search_text, retriever.default_year))
            rank, score = rank_of.get(cid, (None, 0.0))
            misses.append(
                {
                    "chunk_id": cid,
                    "rank": rank,
                    "score": round(score, 4),
                    "query_terms_absent_in_chunk": [t for t in query_terms if t not in chunk_terms],
                }
            )

        per_case.append(
            {
                "id": case["id"],
                "category": case.get("category", ""),
                "query": case["query"],
                "query_terms": query_terms,
                "relevant_chunks": relevant,
                "relevant_sources": relevant_sources,
                "retrieved": [
                    {
                        "rank": i,
                        "chunk_id": sc.chunk.chunk_id,
                        "source": sc.chunk.source,
                        "score": round(sc.score, 4),
                        "relevant": sc.chunk.chunk_id in relevant,
                    }
                    for i, sc in enumerate(top, start=1)
                ],
                "recall_at_k": round(len(found) / len(relevant), 4),
                "source_recall_at_k": round(
                    len([s for s in relevant_sources if s in top_sources]) / len(relevant_sources), 4
                ),
                "hit_at_k": bool(found),
                "reciprocal_rank": round(1 / first_rank, 4) if first_rank else 0.0,
                "found": found,
                "missed": misses,
            }
        )

    def mean(key: str, rows: list[dict]) -> float:
        return round(sum(float(r[key]) for r in rows) / len(rows), 4) if rows else 0.0

    by_category: dict[str, list[dict]] = defaultdict(list)
    for row in per_case:
        by_category[row["category"]].append(row)

    total_relevant = sum(len(r["relevant_chunks"]) for r in per_case)
    total_found = sum(len(r["found"]) for r in per_case)

    return {
        "config": {
            "retriever": "BM25 (Okapi)",
            "k1": retriever.k1,
            "b": retriever.b,
            "k": k,
            "documents": len(builder.documents),
            "chunks": len(builder.chunks),
            "cases": len(per_case),
        },
        "summary": {
            f"recall@{k}": mean("recall_at_k", per_case),
            f"micro_recall@{k}": round(total_found / total_relevant, 4),
            f"hit@{k}": mean("hit_at_k", per_case),
            f"source_recall@{k}": mean("source_recall_at_k", per_case),
            "mrr": mean("reciprocal_rank", per_case),
            "relevant_total": total_relevant,
            "relevant_found": total_found,
            "cases_with_full_recall": sum(1 for r in per_case if r["recall_at_k"] == 1.0),
        },
        "by_category": {
            cat: {
                "cases": len(rows),
                f"recall@{k}": mean("recall_at_k", rows),
                "mrr": mean("reciprocal_rank", rows),
            }
            for cat, rows in sorted(by_category.items())
        },
        "cases": per_case,
    }


def print_report(results: dict) -> None:
    k = results["config"]["k"]
    s = results["summary"]
    print(f"Документов: {results['config']['documents']}, фрагментов: {results['config']['chunks']}, "
          f"запросов: {results['config']['cases']}")
    print(f"Recall@{k} (macro): {s[f'recall@{k}']:.3f}   micro: {s[f'micro_recall@{k}']:.3f}   "
          f"Hit@{k}: {s[f'hit@{k}']:.3f}   Source Recall@{k}: {s[f'source_recall@{k}']:.3f}   "
          f"MRR: {s['mrr']:.3f}")
    print("\nПо категориям:")
    for cat, m in results["by_category"].items():
        print(f"  {cat:<11} n={m['cases']}  Recall@{k}={m[f'recall@{k}']:.3f}  MRR={m['mrr']:.3f}")
    print("\nПо запросам:")
    for row in results["cases"]:
        print(f"  {row['id']} R@{k}={row['recall_at_k']:.2f}  {row['query']}")
        for miss in row["missed"]:
            rank = miss["rank"] if miss["rank"] is not None else "—"
            absent = ", ".join(miss["query_terms_absent_in_chunk"]) or "—"
            print(f"      промах: {miss['chunk_id']} (ранг {rank}); нет терминов запроса: {absent}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Оценка BM25-поиска (Recall@k)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--cases", default=str(DEFAULT_CASES))
    parser.add_argument("--docs", default=str(DEFAULT_DOCUMENTS_DIR))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)

    builder = ContextBuilder(args.docs)
    results = evaluate(builder, load_cases(args.cases), k=args.k)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print_report(results)
    print(f"\nРезультаты сохранены: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
