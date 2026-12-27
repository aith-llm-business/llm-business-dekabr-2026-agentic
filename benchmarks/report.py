"""Квантили, все попытки и полная переменная стоимость из реального журнала."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from .common import ROOT, digest, number, price_usage, read_json, usage_values, write_json
from .journal import load_runs
from .review import load_reviews


def quantile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def complete_sum(values):
    return sum(values) if all(number(v) for v in values) else None


def run_metrics(run, review, settlement=None):
    attempts = run["attempts"]
    token_rows = [usage_values(a.get("usage")) for a in attempts]
    inp = complete_sum([r["input_tokens"] for r in token_rows])
    out = complete_sum([r["output_tokens"] for r in token_rows])
    costs = []
    original_costs = []
    cny_costs = []
    for attempt in attempts:
        # Пересчитываем по usage и тарифу из конкретной попытки, а не текущему config.
        cost = price_usage(attempt.get("usage"), attempt["pricing"]) if attempt.get("pricing") else None
        saved = attempt.get("api_cost_usd")
        if cost is not None and (not number(saved) or not math.isclose(cost, saved, rel_tol=1e-9, abs_tol=1e-12)):
            raise ValueError("Сохранённая стоимость не совпала с usage и тарифом")
        original_costs.append(cost)
        if settlement:
            rate = settlement["cny_per_usd"]
            if not number(rate) or rate <= 0:
                raise ValueError("Нужен положительный курс CNY за 1 USD")
            period = attempt.get("pricing_period")
            cny = price_usage(attempt.get("usage"), settlement["models"][run["model"]][period]) if period else None
            cny_costs.append(cny)
            cost = cny / rate if cny is not None else None
        costs.append(cost)
    cost = complete_sum(costs + [run["other_cost_usd"]])
    outcome = "not_solved" if run["status"] != "ok" else review.get("outcome", "pending_review")
    return {"run_id": run["run_id"], "case_id": run["case_id"], "repeat": run["repeat"],
            "model": run["model"], "status": run["status"], "outcome": outcome,
            "duration_seconds": run["duration_seconds"], "call_count": run["call_count"],
            "input_tokens": inp, "output_tokens": out,
            "total_tokens": inp + out if inp is not None and out is not None else None,
            "cost_usd": cost, "api_cost_cny": complete_sum(cny_costs) if settlement else None,
            "original_usd_tariff_cost": complete_sum(original_costs), "known_cost_subtotal_usd": sum(c for c in costs if c is not None) + (run["other_cost_usd"] or 0)}


def summarize(runs, config, reviews, planned_per_model, settlement=None):
    rows = [run_metrics(run, reviews.get(run["run_id"], {}), settlement) for run in runs]
    models = []
    for model in config["models"]:
        subset = [r for r in rows if r["model"] == model["id"]]
        quantiles = {}
        for metric in ("duration_seconds", "input_tokens", "output_tokens", "total_tokens"):
            values = [r[metric] for r in subset if number(r[metric])]
            quantiles[metric] = {"n": len(values), "missing": len(subset) - len(values),
                                 **{f"p{int(p*100)}": quantile(values, p) for p in (0.5, 0.9, 0.95)}}
        solved = sum(r["outcome"] == "solved" for r in subset)
        pending = sum(r["outcome"] == "pending_review" for r in subset)
        total_cost = complete_sum([r["cost_usd"] for r in subset]) if subset else None
        per_solved = total_cost / solved if total_cost is not None and solved and not pending else None
        fixed = model["fixed_monthly_usd"] + config["common_fixed_monthly_usd"]
        monthly = [{"solved_tasks": count, "monthly_usd": count * per_solved + fixed,
                    "full_cost_per_solved_usd": per_solved + fixed / count}
                   for count in (100, 1000, 10000)] if per_solved is not None else []
        models.append({"model": model["id"], "documented_version": model["documented_version"],
                       "planned": planned_per_model, "started": len(subset),
                       "not_started": planned_per_model - len(subset), "solved": solved,
                       "pending_review": pending, "statuses": dict(Counter(r["status"] for r in subset)),
                       "unknown_cost_runs": sum(r["cost_usd"] is None for r in subset),
                       "cost_usd": total_cost,
                       "api_cost_cny": complete_sum([r["api_cost_cny"] for r in subset]) if settlement and subset else None,
                       "known_cost_subtotal_usd": sum(r["known_cost_subtotal_usd"] for r in subset),
                       "variable_usd_per_solved": per_solved, "fixed_monthly_usd": fixed,
                       "mean_input_tokens_per_started": (sum(r["input_tokens"] for r in subset) / len(subset)
                                                         if subset and all(r["input_tokens"] is not None for r in subset) else None),
                       "mean_output_tokens_per_started": (sum(r["output_tokens"] for r in subset) / len(subset)
                                                          if subset and all(r["output_tokens"] is not None for r in subset) else None),
                       "calls_per_started": sum(r["call_count"] for r in subset) / len(subset) if subset else None,
                       "quantiles": quantiles, "monthly_scenarios": monthly})
    reviewers = sorted({r["reviewer"] for r in reviews.values()
                        if r.get("reviewer") and r["outcome"] != "pending_review"})
    review_info = {"reviewers": reviewers,
                   "method": "assistant_semantic_review" if reviewers == ["codex-agent"] else "as_declared_in_review_csv",
                   "human_review": False if reviewers == ["codex-agent"] else None}
    return {"kind": "measured_api_results", "currency": "USD", "review": review_info, "quantile_method": "linear: index=(n-1)*p",
            "cost_basis": "CNY_usage_tariffs_converted_to_USD" if settlement else "reported_usage_times_saved_tariff_not_invoice",
            "settlement": settlement, "models": models, "runs": rows}


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value):
    return "нет данных" if value is None else f"{value:.6f}" if isinstance(value, float) else str(value)


def render_report(result, directory):
    lines = ["# Реальные запуски DeepSeek", "", "Стоимость рассчитана из нативного usage и сохранённых тарифов; это не банковская выписка.",
             "Ошибки включены в затраты, неизвестные суммы не заменены нулями.", "",
             "| Модель | Запуски / план | Решено | Ожидают проверки | Расходы, USD | USD / решение |",
             "|---|---:|---:|---:|---:|---:|"]
    for model in result["models"]:
        lines.append(f"| {model['model']} | {model['started']} / {model['planned']} | {model['solved']} | "
                     f"{model['pending_review']} | {fmt(model['cost_usd'])} | {fmt(model['variable_usd_per_solved'])} |")
    if result.get("settlement"):
        settlement = result["settlement"]
        lines.extend(["", f"Единая валюта — USD. CNY-затраты по usage делятся на {settlement['cny_per_usd']} "
                      f"CNY/USD (CFETS, {settlement['fx_rate_date']}). "
                      "Первоначальные USD-тарифы в сыром журнале сохранены для аудита; в итоговой стоимости "
                      "использованы тарифы валюты списания и курс из settlement.json."])
    reviewers = result.get("review", {}).get("reviewers", [])
    lines.extend(["", "Проверяющие: " + (", ".join(reviewers) or "исходы ещё не проверены") + "."])
    if result.get("review", {}).get("method") == "assistant_semantic_review":
        lines.extend(["", "Исходы размечены ассистентом по запросу пользователя и исходным критериям. "
                      "Это проверка агентом; человеческая проверка не заявляется. "
                      "Пограничные решения и источники — review_findings.md и review_audit.json."])
    if result.get("billing_reconciliation", {}).get("status") == "requires_provider_statement":
        lines.extend(["", "**Денежное списание не сверено:** баланс изменился в CNY. "
                      "Все USD-суммы ниже — тарифный расчёт; см. billing_reconciliation.json."])
    reconciliation = result.get("billing_reconciliation", {})
    if reconciliation.get("status") == "aggregate_reconciled_to_dashboard_precision":
        lines.extend(["", f"Общая сумма сверена по панели DeepSeek: {reconciliation['dashboard_total_cny']:.2f} CNY; "
                      f"расчёт по CNY-тарифам — {reconciliation['calculated_total_cny']:.7f} CNY. "
                      "Дата, московское время и отсутствие других запросов подтверждены пользователем. " +
                      ("USD-суммы получены конвертацией CNY-расчёта по курсу из settlement.json. " if result.get("settlement") else
                       "USD-суммы — отдельный расчёт по официальным USD-тарифам, не валютная конвертация. ") +
                      "Точность подтверждения и расчёт по моделям: billing_reconciliation.json."])
    lines.extend(["", "Квантили: линейная интерполяция по индексу (n−1)×p; все начатые запуски, включая ошибки.",
                  "При 51 запуске p95 опирается на несколько наблюдений; повторы 17 вопросов не независимы.", ""])
    for model in result["models"]:
        lines.extend([f"## {model['model']}", "", f"Версия по документации: {model['documented_version']}.", "",
                      f"Статусы: {json.dumps(model['statuses'], ensure_ascii=False)}; не начато {model['not_started']}; "
                      f"неизвестная стоимость у {model['unknown_cost_runs']} запусков.", "",
                      "| Метрика за запуск | n | Пропуски | p50 | p90 | p95 |", "|---|---:|---:|---:|---:|---:|"])
        for name, stats in model["quantiles"].items():
            lines.append(f"| {name} | {stats['n']} | {stats['missing']} | {fmt(stats['p50'])} | {fmt(stats['p90'])} | {fmt(stats['p95'])} |")
        lines.extend(["", "Нагрузка ниже — допущения, фактического прогноза команды нет.", "",
                      "| Решено в месяц | Расходы, USD/месяц | Полная USD/задачу |", "|---:|---:|---:|"])
        for scenario in model["monthly_scenarios"]:
            lines.append(f"| {scenario['solved_tasks']} | {fmt(scenario['monthly_usd'])} | {fmt(scenario['full_cost_per_solved_usd'])} |")
        if not model["monthly_scenarios"]:
            lines.extend(["", "Месячный бюджет не вычислен: нужны известные расходы и завершённая проверка исходов."])
    lines.extend(["", "Все запуски: runs.csv. Все попытки и тарифы: attempts.csv и исходный journal.jsonl.", "",
                  "Первый запуск для проверки расчёта:", ""])
    if result["runs"]:
        row = result["runs"][0]
        lines.append("    " + json.dumps(row, ensure_ascii=False))
        if result.get("settlement"):
            lines.extend(["", "cost_usd = сумма CNY-затрат всех попыток / cny_per_usd + other_cost_usd.",
                          "CNY-затраты = ((input − cached) × input_rate_CNY + cached × cache_rate_CNY + output × output_rate_CNY) / 1 000 000."])
        else:
            lines.extend(["", "cost_usd = сумма api_cost_usd всех попыток + other_cost_usd.",
                      "api_cost_usd = ((input − cached) × input_rate + cached × cache_rate + output × output_rate) / 1 000 000."])
    else:
        lines.append("Реальных запусков пока нет.")
    (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "checkpoint3/runs")
    parser.add_argument("--settlement", type=Path, help="Снимок CNY-тарифов и курса для конкретного эксперимента")
    args = parser.parse_args(argv)
    manifest = read_json(args.directory / "manifest.json")
    if manifest.get("kind") != "real_api_experiment":
        raise ValueError("Нужен манифест реального прогона, не offline prepare")
    runs = load_runs(args.directory / "journal.jsonl")
    config = manifest["config"]
    expected = {(m["id"], i["case_id"], repeat) for m in config["models"]
                for i in manifest["inputs"] for repeat in range(1, config["repeats"] + 1)}
    seen = set()
    for run in runs:
        key = (run["model"], run["case_id"], run["repeat"])
        if key not in expected or key in seen:
            raise ValueError("Чужой или повторный запуск в эксперименте")
        seen.add(key)
    reviews = load_reviews(args.directory / "review.csv", runs)
    settlement = read_json(args.settlement) if args.settlement else None
    default_settlement = ROOT / "checkpoint3/settlement.json"
    if settlement is None and default_settlement.exists():
        candidate = read_json(default_settlement)
        if candidate.get("experiment_id") == manifest.get("experiment_id"):
            settlement = candidate
    if settlement and settlement["experiment_id"] != manifest.get("experiment_id"):
        raise ValueError("Снимок валюты относится к другому эксперименту")
    result = summarize(runs, config, reviews, len(manifest["inputs"]) * config["repeats"], settlement)
    audit_path = args.directory / "review_audit.json"
    if audit_path.is_file():
        audit = read_json(audit_path)
        current = (audit.get("review_csv_sha256") == digest((args.directory / "review.csv").read_text()) and
                   audit.get("journal_sha256") == digest((args.directory / "journal.jsonl").read_text()))
        result["review"]["audit_current"] = current
        if current:
            result["review"].update({"reviewed_at": audit["reviewed_at"],
                                     "borderline_decisions": sum(r["borderline"] for r in audit["decisions"]),
                                     "distinct_answers": audit["distinct_answers"]})
    reconciliation = args.directory / "billing_reconciliation.json"
    if reconciliation.is_file():
        result["billing_reconciliation"] = read_json(reconciliation)
    write_json(args.directory / "summary.json", result)
    fields = list(result["runs"][0]) if runs else ["run_id", "model", "status"]
    write_csv(args.directory / "runs.csv", result["runs"], fields)
    attempts = []
    for run in runs:
        for attempt in run["attempts"]:
            row = {"run_id": run["run_id"], "model": run["model"], **attempt}
            if settlement:
                cny = price_usage(attempt.get("usage"), settlement["models"][run["model"]][attempt["pricing_period"]]) if attempt.get("pricing_period") else None
                row["calculated_cny"] = cny
                row["converted_cost_usd"] = cny / settlement["cny_per_usd"] if cny is not None else None
            row["usage"] = json.dumps(row.get("usage"), ensure_ascii=False)
            row["pricing"] = json.dumps(row.get("pricing"), ensure_ascii=False)
            attempts.append(row)
    write_csv(args.directory / "attempts.csv", attempts,
              ["run_id", "model", "index", "generation_id", "actual_model", "system_fingerprint", "http_status",
               "started_at", "finished_at", "duration_seconds", "usage", "pricing_period", "pricing",
               "api_cost_usd", "calculated_cny", "converted_cost_usd", "cost_unknown_reason", "finish_reason", "validation_error"])
    quantiles = [{"model": model["model"], "metric": metric, **stats}
                 for model in result["models"] for metric, stats in model["quantiles"].items()]
    write_csv(args.directory / "quantiles.csv", quantiles, ["model", "metric", "n", "missing", "p50", "p90", "p95"])
    render_report(result, args.directory)
    print(f"Сохранены summary.json, report.md, runs.csv, attempts.csv, quantiles.csv в {args.directory}")


if __name__ == "__main__":
    main()
