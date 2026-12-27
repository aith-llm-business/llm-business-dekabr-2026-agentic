"""Проверки учёта расходов, ошибок и мощности. Моки не являются замерами для сдачи."""
from __future__ import annotations

import copy
import csv
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from benchmarks.api import ApiError, verified_tls_context
from benchmarks.billing import period_at, price_attempt
from benchmarks.common import (DEFAULT_CONFIG, ROOT, price_usage, read_json, usage_values,
                               validate_answer, validate_config)
from benchmarks.economics import build_economics, comparison, draw_chart, server_cost
from benchmarks.journal import load_runs
from benchmarks.pipeline import deadline_facts
from benchmarks.report import quantile, run_metrics, summarize
from benchmarks.review import load_reviews
from benchmarks.run import Budget, append_event, prepare, run_one
from src.context_builder import ContextBuilder

CONFIG = read_json(DEFAULT_CONFIG)
USAGE = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100,
         "prompt_cache_hit_tokens": 400, "prompt_cache_miss_tokens": 600}


def response(model="deepseek-flash", valid=True):
    return {"id": "synthetic-test-id", "model": model, "system_fingerprint": "test-only",
            "usage": copy.deepcopy(USAGE), "choices": [{"finish_reason": "stop", "message": {
                "content": json.dumps({"answer": "Нужны сведения", "sources": [], "needs_clarification": True,
                                       "missing_information": ["Уточните данные"]}) if valid else "broken-json"}}]}


class FakeClient:
    def __init__(self, values):
        self.values, self.calls = iter(values), []

    def chat(self, payload):
        self.calls.append(payload)
        value = next(self.values)
        if isinstance(value, Exception):
            raise value
        return value


class AccountingTest(unittest.TestCase):
    def test_tls_verification_remains_enabled(self):
        import ssl
        context = verified_tls_context()
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)

    def test_explicit_ca_configuration_is_not_overridden(self):
        import os
        from types import SimpleNamespace
        with patch("benchmarks.api.ssl.get_default_verify_paths", return_value=SimpleNamespace(cafile=None, capath=None)):
            with patch.dict(os.environ, {"SSL_CERT_FILE": "/custom/ca.pem"}):
                with patch("benchmarks.api.ssl.create_default_context") as create_context:
                    verified_tls_context()
                    create_context.assert_called_once_with()

    def test_native_cache_is_not_double_charged(self):
        pricing = CONFIG["models"][0]["pricing"]["peak"]
        self.assertAlmostEqual(price_usage(USAGE, pricing), (600*.3 + 400*.006 + 100*1.2)/1e6)
        self.assertEqual(usage_values(USAGE)["input_tokens"], 1000)
        incomplete = {"prompt_tokens": 1000, "completion_tokens": 100}
        self.assertIsNone(price_usage(incomplete, pricing))
        invalid = {**USAGE, "prompt_cache_miss_tokens": 700}
        self.assertIsNone(price_usage(invalid, pricing))
        self.assertIsNone(price_usage({**USAGE, "server_tool_use": {"tool_search": 1}}, pricing))

    def test_tariff_weekend_peak_holiday_and_boundary(self):
        self.assertEqual(period_at(datetime.fromisoformat("2026-12-26T02:00:00+00:00"), CONFIG), "off_peak")
        self.assertEqual(period_at(datetime.fromisoformat("2026-12-28T02:00:00+00:00"), CONFIG), "peak")
        self.assertEqual(period_at(datetime.fromisoformat("2026-10-01T02:00:00+00:00"), CONFIG), "off_peak")
        result = price_attempt(USAGE, "2026-12-28T03:59:50+00:00", "2026-12-28T04:00:10+00:00",
                               CONFIG["models"][0], CONFIG)
        self.assertIsNone(result["api_cost_usd"])
        with self.assertRaises(ValueError):
            period_at(datetime.fromisoformat("2027-01-01T02:00:00+00:00"), CONFIG)

    def test_linear_quantiles_and_total_tokens_per_run(self):
        self.assertEqual(quantile([1, 2, 3, 4], .5), 2.5)
        self.assertAlmostEqual(quantile([1, 2, 3, 4], .95), 3.85)
        self.assertIsNone(quantile([], .95))
        rows = [dict(input_tokens=1, output_tokens=100), dict(input_tokens=100, output_tokens=1)]
        self.assertEqual(quantile([r["input_tokens"] + r["output_tokens"] for r in rows], .95), 101)

    def test_config_excludes_other_providers_and_unbounded_settings(self):
        validate_config(CONFIG)
        cfg = copy.deepcopy(CONFIG)
        cfg["budget_usd"] = 4
        with self.assertRaises(ValueError): validate_config(cfg)
        cfg = copy.deepcopy(CONFIG)
        cfg["settings"]["thinking"]["type"] = "enabled"
        with self.assertRaises(ValueError): validate_config(cfg)

    def test_answer_sources_and_unknowns_validated(self):
        answer = {"answer": "Ответ", "sources": ["tasks#01"], "needs_clarification": False, "missing_information": []}
        self.assertEqual(validate_answer(json.dumps(answer), ["tasks#01"]), answer)
        with self.assertRaises(ValueError): validate_answer(json.dumps(answer), [])
        answer["needs_clarification"] = True
        with self.assertRaises(ValueError): validate_answer(json.dumps(answer), ["tasks#01"])


class ExecutionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.builder = ContextBuilder()
        cls.case = read_json(ROOT / "data/test_cases.json")["cases"][0]

    def execute(self, tmp, client, config=None, budget_limit=3):
        budget = Budget(Path(tmp)/"budget.json", budget_limit)
        with patch("benchmarks.run.now", return_value="2026-12-26T02:00:00+00:00"):
            record, halt = run_one(self.builder, self.case, "2026-12-18", config or CONFIG,
                                   CONFIG["models"][0], 1, client, Path(tmp)/"journal.jsonl", budget, "test")
        return record, halt, budget

    def test_retry_charged_and_full_run_includes_both_calls(self):
        first = ApiError(503, {"usage": USAGE})
        config = copy.deepcopy(CONFIG)
        config["retry_delay_seconds"] = 0
        with tempfile.TemporaryDirectory() as tmp:
            run, halt, budget = self.execute(tmp, FakeClient([first, response()]), config)
            self.assertFalse(halt)
            self.assertEqual(run["status"], "ok")
            self.assertEqual(run["call_count"], 2)
            self.assertGreaterEqual(run["duration_seconds"], sum(a["duration_seconds"] for a in run["attempts"]))
            metrics = run_metrics(run, {"outcome": "solved"})
            self.assertEqual(metrics["input_tokens"], 2000)
            self.assertEqual(metrics["total_tokens"], 2200)
            self.assertAlmostEqual(metrics["cost_usd"], budget.state["spent_usd"])
            self.assertEqual(load_runs(Path(tmp)/"journal.jsonl")[0], run)
            self.assertEqual(run["request"]["thinking"], {"type": "disabled"})
            self.assertNotIn("provider", run["request"])

    def test_unknown_payment_stops_and_persists_across_restarts(self):
        client = FakeClient([ApiError(None), response()])
        with tempfile.TemporaryDirectory() as tmp:
            run, halt, budget = self.execute(tmp, client)
            self.assertTrue(halt)
            self.assertEqual(len(client.calls), 1)
            self.assertIsNone(run_metrics(run, {})["cost_usd"])
            with self.assertRaises(ValueError): Budget(Path(tmp)/"budget.json", 3)

    def test_invalid_json_is_paid_but_not_solved(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, halt, budget = self.execute(tmp, FakeClient([response(valid=False)]))
            self.assertFalse(halt)
            self.assertEqual(run["status"], "invalid_response")
            self.assertGreater(budget.state["spent_usd"], 0)
            self.assertEqual(run_metrics(run, {})["outcome"], "not_solved")
            summary = summarize([run], CONFIG, {}, 51)
            self.assertEqual(summary["models"][0]["solved"], 0)
            self.assertIsNone(summary["models"][0]["variable_usd_per_solved"])

    def test_budget_prevents_call(self):
        client = FakeClient([])
        with tempfile.TemporaryDirectory() as tmp:
            run, halt, _ = self.execute(tmp, client, budget_limit=0.000001)
            self.assertTrue(halt)
            self.assertEqual(run["status"], "budget_skipped")
            self.assertEqual(client.calls, [])

    def test_cost_of_failures_divided_by_solved_not_all_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, _, _ = self.execute(tmp, FakeClient([response()]))
            failed = copy.deepcopy(run)
            failed.update(run_id="failed", status="invalid_response", outcome="not_solved")
            summary = summarize([run, failed], CONFIG, {run["run_id"]: {"outcome": "solved"}}, 51)
            stats = summary["models"][0]
            self.assertEqual(stats["solved"], 1)
            self.assertAlmostEqual(stats["variable_usd_per_solved"], stats["cost_usd"])
            pending = summarize([run], CONFIG, {}, 51)["models"][0]
            self.assertIsNone(pending["variable_usd_per_solved"])

    def test_agent_review_and_unreconciled_billing_are_visible(self):
        from benchmarks.report import render_report
        with tempfile.TemporaryDirectory() as tmp:
            run, _, _ = self.execute(tmp, FakeClient([response()]))
            summary = summarize([run], CONFIG,
                                {run["run_id"]: {"outcome": "solved", "reviewer": "codex-agent"}}, 51)
            self.assertEqual(summary["review"]["method"], "assistant_semantic_review")
            self.assertIs(summary["review"]["human_review"], False)
            summary["billing_reconciliation"] = {"status": "requires_provider_statement"}
            render_report(summary, Path(tmp))
            text = (Path(tmp)/"report.md").read_text()
            self.assertIn("codex-agent", text)
            self.assertIn("человеческая проверка не заявляется", text)
            self.assertIn("Денежное списание не сверено", text)
            summary["billing_reconciliation"] = {"status": "aggregate_reconciled_to_dashboard_precision",
                                                  "dashboard_total_cny": 0.28,
                                                  "calculated_total_cny": 0.2805098}
            render_report(summary, Path(tmp))
            reconciled = (Path(tmp)/"report.md").read_text()
            self.assertIn("Общая сумма сверена", reconciled)
            self.assertIn("0.2805098 CNY", reconciled)
            self.assertNotIn("Денежное списание не сверено", reconciled)

    def test_cny_settlement_converts_without_mutating_historical_cost(self):
        settlement = read_json(ROOT/"checkpoint3/settlement.json")
        with tempfile.TemporaryDirectory() as tmp:
            run, _, _ = self.execute(tmp, FakeClient([response()]))
            original = run_metrics(run, {})
            final = run_metrics(run, {}, settlement)
            cny = (600*1 + 400*.02 + 100*4)/1e6
            self.assertAlmostEqual(final["api_cost_cny"], cny)
            self.assertAlmostEqual(final["cost_usd"], cny/6.7004)
            self.assertEqual(final["original_usd_tariff_cost"], original["cost_usd"])
            self.assertEqual(run_metrics(run, {})["cost_usd"], original["cost_usd"])
            invalid = copy.deepcopy(settlement)
            invalid["cny_per_usd"] = 0
            with self.assertRaises(ValueError): run_metrics(run, {}, invalid)

    def test_interrupted_call_not_lost(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"journal.jsonl"
            append_event(path, {"event": "start", "run_id": "x", "model": "deepseek-flash", "case_id": "Q01", "repeat": 1})
            append_event(path, {"event": "call_start", "run_id": "x", "attempt": 1})
            run = load_runs(path)[0]
            self.assertEqual(run["status"], "interrupted")
            self.assertIsNone(run_metrics(run, {})["cost_usd"])
            self.assertIsNone(run_metrics(run, {})["input_tokens"])
            with path.open("a") as file: file.write('{"broken":')
            with self.assertRaises(ValueError): load_runs(path)

    def test_manual_review_requires_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"review.csv"
            with path.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["run_id", "outcome", "reviewer", "note"])
                writer.writeheader()
                writer.writerow(dict(run_id="x", outcome="solved", reviewer="", note=""))
            with self.assertRaises(ValueError): load_reviews(path, [{"run_id": "x", "status": "ok"}])

    def test_cli_review_report_and_measured_economics_roundtrip(self):
        from benchmarks.review import main as review_main
        from benchmarks.report import main as report_main
        from benchmarks.economics import main as economics_main
        from benchmarks.common import write_json
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config = copy.deepcopy(CONFIG)
            config["repeats"] = 1
            budget = Budget(directory/"budget.json", 3)
            runs = []
            for model in config["models"]:
                with patch("benchmarks.run.now", return_value="2026-12-26T02:00:00+00:00"):
                    run, halt = run_one(self.builder, self.case, "2026-12-18", config, model, 1,
                                        FakeClient([response(model["id"])]), directory/"journal.jsonl", budget, "test")
                self.assertFalse(halt)
                runs.append(run)
            _, _, manifest = prepare(config)
            manifest.update(kind="real_api_experiment", inputs=[{"case_id": self.case["id"]}])
            write_json(directory/"manifest.json", manifest)
            # Искусственные ответы существуют только внутри временного каталога unit-теста.
            review_main(["--directory", tmp])
            with (directory/"review.csv").open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            for row in rows:
                row.update(outcome="solved", reviewer="unit-test-only", note="synthetic fixture")
            with (directory/"review.csv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            report_main(["--directory", tmp])
            summary = read_json(directory/"summary.json")
            self.assertEqual(len(summary["runs"]), 2)
            self.assertEqual(summary["models"][0]["solved"], 1)
            economics_main(["--summary", str(directory/"summary.json"), "--output", str(directory/"calculation")])
            self.assertTrue((directory/"calculation/costs.svg").is_file())
            self.assertEqual(read_json(directory/"calculation/economics_results.json")["kind"],
                             "measured_api_plus_assumed_server")

    def test_prepare_is_offline_and_never_sends_expected_answers(self):
        _, _, manifest = prepare(CONFIG)
        self.assertEqual(manifest["planned_runs"], 102)
        self.assertEqual(len(manifest["criteria"]["cases"]), 17)
        self.assertIn("offline", manifest["kind"])
        for item in manifest["inputs"]:
            self.assertNotIn("expected_answer", json.dumps(item["messages"]))
        facts = deadline_facts(self.builder, "2026-12-18")
        self.assertEqual({f["task_id"] for f in facts if f["overdue"]}, {"TASK-002", "TASK-003"})
        same_day = deadline_facts(self.builder, "2026-12-15")
        self.assertFalse(next(f["overdue"] for f in same_day if f["task_id"] == "TASK-002"))


class EconomicsTest(unittest.TestCase):
    def test_capacity_stops_line_and_costs_include_idle_and_marginal_power(self):
        assumptions = read_json(ROOT/"checkpoint3/economics.json")
        result = build_economics(CONFIG, assumptions)
        self.assertEqual(result["kind"], "planning_only_no_api_measurements")
        server = result["server"]
        self.assertGreater(server["capacity_solved_month"], 0)
        self.assertGreater(server["fixed_parts_usd"]["idle_electricity"], 0)
        self.assertGreater(server["variable_usd_per_solved"], 0)
        self.assertIsNone(result["comparisons"][0]["server_cheaper_interval_tasks"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"chart.svg"
            draw_chart(result, path)
            import xml.etree.ElementTree as ET
            ET.parse(path)
        overloaded = copy.deepcopy(assumptions)
        overloaded["load_scenarios"] = [server["capacity_solved_month"]+1]
        self.assertIsNone(build_economics(CONFIG, overloaded)["scenarios"][0]["server_monthly_usd"])

    def test_crossings_and_capacity(self):
        server = dict(fixed_monthly_usd=100, variable_usd_per_solved=1, capacity_solved_month=50)
        api = dict(model="test", fixed_monthly_usd=0, variable_usd_per_solved=2)
        self.assertEqual(comparison(server, api)["algebraic_intersection_tasks"], 100)
        self.assertIsNone(comparison(server, api)["server_cheaper_interval_tasks"])
        server["capacity_solved_month"] = 200
        self.assertEqual(comparison(server, api)["server_cheaper_interval_tasks"], [100, 200])

    def test_missing_measured_results_cannot_be_replaced_by_planning(self):
        assumptions = read_json(ROOT/"checkpoint3/economics.json")
        summary = summarize([], CONFIG, {}, 51)
        with self.assertRaises(ValueError): build_economics(CONFIG, assumptions, summary)
        overloaded = copy.deepcopy(assumptions)
        overloaded["server"]["gpu_memory_gb"] = 100
        with self.assertRaises(ValueError): build_economics(CONFIG, overloaded)


if __name__ == "__main__":
    unittest.main()
