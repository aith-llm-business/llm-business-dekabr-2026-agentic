"""Тесты пайплайна поиска контекста. Запуск: python -m unittest discover -s tests -v"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.evaluate import DEFAULT_CASES, evaluate, load_cases
from src.chunker import chunk_document, chunk_documents
from src.context_builder import ContextBuilder, format_context
from src.document_loader import Document, load_documents
from src.retriever import BM25Retriever
from src.text_processing import stem_ru, tokenize

BUILDER = ContextBuilder()  # индекс по data/documents строится один раз


class DocumentLoaderTest(unittest.TestCase):
    def test_loads_all_markdown_files_in_utf8(self):
        docs = load_documents()
        self.assertEqual(len(docs), 18)
        sources = [d.source for d in docs]
        self.assertEqual(sources, sorted(sources))
        for name in ["project_plan.md", "tasks.md", "meeting_01.md", "meeting_02.md", "progress_report.md"]:
            self.assertIn(name, sources)
        tasks = next(d for d in docs if d.source == "tasks.md")
        self.assertIn("Разработка личного кабинета", tasks.text)

    def test_missing_directory_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_documents("/nonexistent/dir")

    def test_empty_directory_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_documents(tmp)

    def test_ignores_non_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.md").write_text("# A\nтекст", encoding="utf-8")
            Path(tmp, "b.txt").write_text("не markdown", encoding="utf-8")
            self.assertEqual([d.source for d in load_documents(tmp)], ["a.md"])


class ChunkerTest(unittest.TestCase):
    def test_ids_unique_and_sources_kept(self):
        chunks = BUILDER.chunks
        ids = [c.chunk_id for c in chunks]
        self.assertEqual(len(ids), len(set(ids)))
        sources = {d.source for d in BUILDER.documents}
        self.assertTrue(all(c.source in sources for c in chunks))
        self.assertTrue(all(c.chunk_id.startswith(c.source[:-3] + "#") for c in chunks))

    def test_task_description_and_deadline_stay_together(self):
        by_id = {c.chunk_id: c for c in BUILDER.chunks}
        task = by_id["tasks#02"]
        self.assertIn("TASK-002", task.text)
        self.assertIn("Анна Смирнова", task.text)
        self.assertIn("2026-12-15", task.text)
        self.assertIn("В работе", task.text)
        self.assertNotIn("TASK-003 —", task.text)

    def test_heading_path_includes_title_and_parent(self):
        by_id = {c.chunk_id: c for c in BUILDER.chunks}
        chunk = by_id["meeting_01#03"]
        self.assertEqual(chunk.heading_path[0], "Протокол встречи № 1")
        self.assertEqual(chunk.heading_path[-1], "3. Платёжная интеграция")
        self.assertIn("Протокол встречи № 1", chunk.search_text)

    def test_deterministic(self):
        again = chunk_documents(load_documents())
        self.assertEqual([c.chunk_id for c in again], [c.chunk_id for c in BUILDER.chunks])
        self.assertEqual([c.text for c in again], [c.text for c in BUILDER.chunks])

    def test_no_text_is_lost(self):
        """Каждая непустая строка документа попадает во фрагмент; заголовок
        пустого родительского раздела — хотя бы в путь заголовков."""
        for doc in BUILDER.documents:
            joined = "\n".join(c.search_text for c in BUILDER.chunks if c.source == doc.source)
            for line in doc.text.split("\n"):
                stripped = line.strip()
                if not stripped or stripped == "---":
                    continue
                if stripped.startswith("#"):
                    stripped = stripped.lstrip("#").strip()
                self.assertIn(stripped, joined, f"{doc.source}: {line!r}")

    def test_long_table_split_by_rows_with_header(self):
        rows = "\n".join(f"| row{i} | {'x' * 40} |" for i in range(30))
        doc = Document("t.md", f"# T\n\n## Таблица\n| A | B |\n|---|---|\n{rows}\n")
        chunks = chunk_document(doc, max_chars=500)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertIn("| A | B |", c.text)
            self.assertLessEqual(len(c.text), 600)
        all_text = "\n".join(c.text for c in chunks)
        for i in range(30):
            self.assertEqual(all_text.count(f"| row{i} |"), 1)

    def test_empty_parent_section_skipped(self):
        doc = Document("x.md", "# X\n\n## Раздел\n\n### Подраздел\nтекст\n")
        chunks = chunk_document(doc)
        # шапка без метаданных и пустой «## Раздел» не становятся фрагментами,
        # но их заголовки остаются в пути заголовков подраздела
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].heading_path, ("X", "Раздел", "Подраздел"))
        self.assertIn("Раздел", chunks[0].search_text)


class TextProcessingTest(unittest.TestCase):
    def test_ids_and_dates_kept_whole(self):
        tokens = tokenize("Кто отвечает за TASK-003 до 2026-12-19?")
        self.assertIn("task-003", tokens)
        self.assertIn("2026-12-19", tokens)
        self.assertNotIn("за", tokens)

    def test_date_formats_and_calendar_validation(self):
        for day, month, iso in [(8, "декабря", "2026-12-08"),
                                (1, "января", "2026-01-01"),
                                (29, "февраля", "2024-02-29")]:
            with self.subTest(iso=iso):
                self.assertEqual(tokenize(f"{day} {month} {iso[:4]} года"),
                                 tokenize(f"{iso} года"))
                self.assertEqual(tokenize(f"{day} {month}", int(iso[:4])), tokenize(iso))
        self.assertNotIn("2026-02-31", tokenize("31 февраля 2026"))
        self.assertEqual(tokenize("8 декабря"), ["date-12-08"])
        self.assertNotEqual(tokenize("2025-12-08"), tokenize("2026-12-08"))

    def test_stemming_unifies_forms(self):
        self.assertEqual(stem_ru("задачи"), stem_ru("задача"))
        self.assertEqual(stem_ru("блокеры"), stem_ru("блокер"))
        self.assertEqual(stem_ru("тестирования"), stem_ru("тестирование"))
        self.assertEqual(stem_ru("ёлка"), stem_ru("елка"))


class RetrieverTest(unittest.TestCase):
    def test_meeting_date_formats_have_identical_ranking(self):
        rankings = [BUILDER.retriever.search(f"О чём договорились на встрече {value}?", 122)
                    for value in ("8 декабря", "8 декабря 2026", "2026-12-08")]
        self.assertEqual(rankings[0], rankings[1])
        self.assertEqual(rankings[1], rankings[2])
        rank = next(i for i, result in enumerate(rankings[0], 1)
                    if result.chunk.chunk_id == "meeting_01#05")
        self.assertLessEqual(rank, 10)
        agreement = next(c for c in BUILDER.chunks if c.chunk_id == "meeting_01#05")
        self.assertIn("2026-12-08", agreement.search_text)
        self.assertNotIn("2026-12-08", agreement.text)

    def test_year_is_not_guessed_for_multi_year_corpus(self):
        chunks = chunk_documents([
            Document("a.md", "# A\n## Встреча\n8 декабря 2025"),
            Document("b.md", "# B\n## Встреча\n2026-12-08"),
        ])
        retriever = BM25Retriever(chunks)
        self.assertIsNone(retriever.default_year)
        self.assertEqual(len(retriever.search("8 декабря")), 2)
        self.assertEqual(retriever.search("2025-12-08")[0].chunk.source, "a.md")
        self.assertEqual(retriever.search("2026-12-08")[0].chunk.source, "b.md")

    def test_returns_at_most_five_sorted(self):
        results = BUILDER.retriever.search("просроченные задачи")
        self.assertLessEqual(len(results), 5)
        self.assertGreater(len(results), 0)
        scores = [r.score for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_task_id_query_finds_task_card(self):
        results = BUILDER.retriever.search("TASK-006 подготовка к запуску")
        self.assertEqual(results[0].chunk.chunk_id, "tasks#06")

    def test_empty_and_unknown_queries(self):
        self.assertEqual(BUILDER.retriever.search(""), [])
        self.assertEqual(BUILDER.retriever.search("и в на"), [])
        self.assertEqual(BUILDER.retriever.search("квазар"), [])
        self.assertEqual(BUILDER.retriever.search("задачи", top_k=0), [])

    def test_bm25_prefers_rarer_term(self):
        chunks = chunk_documents([
            Document("a.md", "# A\n## S\nпортал портал портал"),
            Document("b.md", "# B\n## S\nпортал блокер"),
            Document("c.md", "# C\n## S\nпортал"),
        ])
        results = BM25Retriever(chunks).search("портал блокер")
        self.assertEqual(results[0].chunk.source, "b.md")


class ContextBuilderTest(unittest.TestCase):
    def test_context_structure(self):
        ctx = BUILDER.build("Какие задачи просрочены?")
        self.assertEqual(ctx["query"], "Какие задачи просрочены?")
        self.assertLessEqual(len(ctx["results"]), 5)
        self.assertEqual(ctx["retrieved"], len(ctx["results"]))
        for i, r in enumerate(ctx["results"], start=1):
            self.assertEqual(r["rank"], i)
            self.assertEqual(set(r), {"rank", "chunk_id", "source", "section", "score", "text"})
            self.assertTrue(r["source"].endswith(".md"))
        json.dumps(ctx, ensure_ascii=False)  # сериализуемо
        self.assertIn("источник:", format_context(ctx))


class EvaluationTest(unittest.TestCase):
    def test_test_cases_reference_existing_chunks(self):
        cases = load_cases(DEFAULT_CASES)
        self.assertGreaterEqual(len(cases), 15)
        ids = {c.chunk_id for c in BUILDER.chunks}
        for case in cases:
            self.assertTrue(case["relevant_chunks"])
            for cid in case["relevant_chunks"]:
                self.assertIn(cid, ids, case["id"])

    def test_recall_metric(self):
        cases = [
            {"id": "X1", "query": "TASK-006 подготовка к запуску", "relevant_chunks": ["tasks#06"]},
            {"id": "X2", "query": "квазар", "relevant_chunks": ["tasks#01"]},
        ]
        res = evaluate(BUILDER, cases, k=5)
        self.assertEqual(res["cases"][0]["recall_at_k"], 1.0)
        self.assertEqual(res["cases"][0]["reciprocal_rank"], 1.0)
        self.assertEqual(res["cases"][1]["recall_at_k"], 0.0)
        self.assertEqual(res["summary"]["recall@5"], 0.5)

    def test_unknown_chunk_id_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(BUILDER, [{"id": "X", "query": "q", "relevant_chunks": ["nope#99"]}])


if __name__ == "__main__":
    unittest.main()
