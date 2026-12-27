"""Подготовка без сети или платный прогон DeepSeek с лимитом расходов.

python3 -m benchmarks.run --prepare
python3 -m benchmarks.run --execute
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from src.context_builder import ContextBuilder
from .api import ApiError, Client
from .billing import period_at, price_attempt
from .common import (DEFAULT_CONFIG, ROOT, digest, load_key, read_json, usage_values,
                     validate_answer, validate_config, write_json)
from .pipeline import prepare_input


def now():
    return datetime.now(timezone.utc).isoformat()


def payload_for(config, model, prepared):
    return {"model": model["id"], "messages": prepared["messages"], "stream": False,
            **config["settings"]}


def reserve_cost(payload, model, config):
    # Консервативная оценка для byte-level tokenizer с запасом на chat template.
    upper_input = len(json.dumps(payload["messages"], ensure_ascii=False).encode()) + 2048
    pricing = model["pricing"]["peak"]
    return ((upper_input * pricing["input_per_million"] +
             payload["max_tokens"] * pricing["output_per_million"]) / 1e6 +
            config["other_variable_usd_per_run"])


class Budget:
    """Общий локальный бюджет сохраняется между экспериментами, включая неизвестную оплату."""
    def __init__(self, path, limit):
        self.path, self.limit = Path(path), limit
        self.state = read_json(path) if self.path.exists() else {"spent_usd": 0, "pending": None}
        if self.state["pending"] is not None:
            raise ValueError("Есть неизвестно оплаченный вызов в бюджете; сначала сверка")
        if self.state["spent_usd"] > limit:
            raise ValueError("Лимит расходов уже исчерпан")

    def reserve(self, amount, run_id):
        if self.state["pending"] is not None:
            raise ValueError("Нельзя продолжать при неизвестной оплате")
        if self.state["spent_usd"] + amount > self.limit:
            return False
        self.state["pending"] = {"run_id": run_id, "reserved_usd": amount}
        write_json(self.path, self.state)
        return True

    def settle(self, cost):
        if cost is None:
            return False  # резерв остаётся, следующий запуск тоже заблокирован
        reserve = self.state["pending"]["reserved_usd"]
        self.state["spent_usd"] += cost
        self.state["pending"] = None
        write_json(self.path, self.state)
        return cost <= reserve and self.state["spent_usd"] <= self.limit


def append_event(path, event):
    with Path(path).open("a", encoding="utf-8") as file:
        file.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def run_one(builder, case, report_date, config, model, repeat, client, journal,
            budget, experiment_id):
    started_at, started = now(), time.perf_counter()
    run_id = f"{experiment_id}:{model['id']}:{case['id']}:{repeat}"
    append_event(journal, {"event": "start", "run_id": run_id, "case_id": case["id"],
                           "model": model["id"], "repeat": repeat, "started_at": started_at})
    attempts, answer, status = [], None, "pipeline_error"
    prepared, payload = None, None
    halt = False
    try:
        prepared = prepare_input(builder, case, report_date, config["top_k"])
        payload = payload_for(config, model, prepared)
        for attempt_index in range(1, config["max_attempts"] + 1):
            reserve = reserve_cost(payload, model, config)
            if not budget.reserve(reserve, run_id):
                status, halt = "budget_skipped", True
                break
            call_started, call_at = time.perf_counter(), now()
            append_event(journal, {"event": "call_start", "run_id": run_id,
                                   "attempt": attempt_index, "reserved_usd": reserve,
                                   "request": payload, "started_at": call_at})
            api_status, response = 200, {}
            try:
                response = client.chat(payload)
            except ApiError as error:
                api_status, response = error.status, error.payload
            call_finished_at = now()
            attempt = {"index": attempt_index, "started_at": call_at, "finished_at": call_finished_at,
                       "duration_seconds": time.perf_counter() - call_started,
                       "http_status": api_status, "generation_id": response.get("id"),
                       "actual_model": response.get("model"), "system_fingerprint": response.get("system_fingerprint"),
                       "usage": response.get("usage"), "finish_reason": None,
                       "content": None, "validation_error": None}
            attempt.update(usage_values(attempt["usage"]))
            try:
                attempt.update(price_attempt(attempt["usage"], call_at, call_finished_at, model, config))
            except ValueError:
                attempt.update({"pricing_period": None, "pricing": None, "api_cost_usd": None,
                                "cost_unknown_reason": "Нет проверенного тарифа на время вызова"})
            if api_status == 200:
                try:
                    choice = response["choices"][0]
                    attempt["finish_reason"] = choice.get("finish_reason")
                    attempt["content"] = choice["message"]["content"]
                    if choice.get("finish_reason") != "stop":
                        raise ValueError("Генерация не завершена штатно")
                    if response.get("model") not in {model["id"], model["documented_version"]}:
                        raise ValueError("API вернул неожиданную модель")
                    answer = validate_answer(attempt["content"], prepared["allowed_sources"])
                    status = "ok"
                except (KeyError, IndexError, TypeError, ValueError) as error:
                    attempt["validation_error"] = str(error) if isinstance(error, ValueError) else "Неверная структура ответа API"
                    status = "invalid_response"
            else:
                status = "api_error"
            attempts.append(attempt)
            append_event(journal, {"event": "attempt", "run_id": run_id, "attempt": attempt})
            # Доп. внешние услуги учитываются один раз за полный запуск, не за каждый повтор.
            other = config["other_variable_usd_per_run"] if attempt_index == 1 else 0
            total = attempt["api_cost_usd"]
            safe = budget.settle(total + other if total is not None else None)
            if not safe:
                halt = True
                break
            if api_status not in {408, 429, 500, 502, 503, 504}:
                break
            if attempt_index < config["max_attempts"]:
                time.sleep(config["retry_delay_seconds"])
    except (ValueError, KeyError, TypeError):
        status = "pipeline_error"
        halt = budget.state["pending"] is not None
    record = {"event": "run", "run_id": run_id, "case_id": case["id"], "query": case["query"],
              "repeat": repeat, "model": model["id"], "provider": "DeepSeek direct API",
              "documented_version": model["documented_version"],
              "started_at": started_at, "finished_at": now(),
              "duration_seconds": time.perf_counter() - started,
              "status": status, "call_count": len(attempts), "attempts": attempts,
              "prepared_input": prepared, "request": payload, "answer": answer,
              "other_cost_usd": config["other_variable_usd_per_run"] if attempts else 0,
              "cost_complete": all(a["api_cost_usd"] is not None for a in attempts),
              "outcome": "pending_review" if status == "ok" else "not_solved"}
    append_event(journal, record)
    return record, halt


def prepare(config):
    cases = read_json(ROOT / "data/test_cases.json")
    builder = ContextBuilder()
    inputs = [{"case_id": c["id"], "query": c["query"],
               **prepare_input(builder, c, cases["reporting_date"], config["top_k"])}
              for c in cases["cases"]]
    criteria = read_json(ROOT / "checkpoint3/criteria.json")
    code = {str(p.relative_to(ROOT)): digest(p.read_text(encoding="utf-8"))
            for folder in ("src", "benchmarks") for p in sorted((ROOT / folder).glob("*.py"))}
    return builder, cases, {"created_at": now(), "kind": "offline_preparation_not_measurements",
                            "config": config, "config_sha256": digest(config), "code_sha256": code,
                            "corpus_sha256": {d.source: digest(d.text) for d in builder.documents},
                            "cases_sha256": digest(cases), "criteria": criteria, "criteria_sha256": digest(criteria),
                            "reporting_date": cases["reporting_date"], "inputs": inputs,
                            "planned_runs": len(inputs) * config["repeats"] * len(config["models"])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="Локальная подготовка, без ключа и сети")
    mode.add_argument("--execute", action="store_true", help="Реальные платные вызовы")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoint3/prepared.json")
    parser.add_argument("--directory", type=Path, default=ROOT / "checkpoint3/runs")
    args = parser.parse_args(argv)
    config = validate_config(read_json(args.config))
    builder, cases, manifest = prepare(config)
    if args.prepare:
        write_json(args.output, manifest)
        print(f"Подготовлено {len(manifest['inputs'])} вопросов, план {manifest['planned_runs']} запусков. API не вызывался.")
        return 0
    key = load_key()
    if not key:
        print("Нет DEEPSEEK_API_KEY. Добавьте ключ локально в .env; не публикуйте его.", file=sys.stderr)
        return 2
    today = datetime.now(timezone.utc).date().isoformat()
    if not config["pricing_checked_at"] <= today <= config["pricing_valid_through"]:
        print("Снимок тарифов устарел или датирован будущим. Проверьте цены и обновите даты.", file=sys.stderr)
        return 2
    period_at(datetime.now(timezone.utc), config)
    # Общий блокировщик/бюджет не зависит от --directory; нет скрытого сброса $3.
    guard = ROOT / "checkpoint3/.execution.lock"
    try:
        with guard.open("x", encoding="utf-8") as file:
            file.write(now() + "\n")
    except FileExistsError:
        print("Прогон уже начат. Сверьте журнал и бюджет; повторный запуск заблокирован.", file=sys.stderr)
        return 2
    budget = Budget(ROOT / "checkpoint3/.budget-ledger.json", config["budget_usd"])
    args.directory.mkdir(parents=True, exist_ok=True)
    if any(args.directory.iterdir()):
        print("Каталог результатов должен быть пустым.", file=sys.stderr)
        return 2
    experiment_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    manifest.update({"kind": "real_api_experiment", "experiment_id": experiment_id})
    write_json(args.directory / "manifest.json", manifest)
    client = Client(key, config["timeout_seconds"])
    try:
        models = client.request("/models")
        available = {m["id"] for m in models.get("data", [])}
        if not {m["id"] for m in config["models"]} <= available:
            raise ValueError("Согласованные модели отсутствуют в /models")
        write_json(args.directory / "models.json", {"captured_at": now(), "response": models})
        write_json(args.directory / "balance_before.json", client.request("/user/balance"))
    except (ApiError, ValueError):
        write_json(args.directory / "preflight_error.json", {"when": now(), "message": "Проверьте доступ к моделям и баланс"})
        print("Предварительная проверка не пройдена. Генерации не запускались.", file=sys.stderr)
        return 2
    journal = args.directory / "journal.jsonl"
    halted = False
    for repeat in range(1, config["repeats"] + 1):
        for case in cases["cases"]:
            # Чередование порядка моделей между повторами уменьшает влияние кэша/нагрузки.
            order = config["models"] if repeat % 2 else list(reversed(config["models"]))
            for model in order:
                record, halted = run_one(builder, case, cases["reporting_date"], config,
                                         model, repeat, client, journal, budget, experiment_id)
                print(f"{case['id']} {repeat} {model['id']}: {record['status']}; "
                      f"известно расходов {budget.state['spent_usd']:.6f} USD", flush=True)
                if halted:
                    break
            if halted:
                break
        if halted:
            break
    try:
        write_json(args.directory / "balance_after.json", client.request("/user/balance"))
    except ApiError:
        write_json(args.directory / "balance_after.json", {"error": "Баланс после прогона недоступен"})
    write_json(args.directory / "completion.json", {"halted": halted, "budget": budget.state, "finished_at": now()})
    print("Прогон остановлен для сверки." if halted else "Прогон завершён. Следующий шаг — benchmarks.review.")
    return 2 if halted else 0


if __name__ == "__main__":
    raise SystemExit(main())
