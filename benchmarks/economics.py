"""Экономика API и собственного узла; сценарные числа отделены от измерений."""
from __future__ import annotations

import argparse
import math
from html import escape
from pathlib import Path

from .common import DEFAULT_CONFIG, ROOT, number, read_json, write_json


def server_cost(server, workload, common_fixed=0, speed_factor=1, success_factor=1):
    success = workload["success_fraction"] * server["local_success_relative_to_api"] * success_factor
    if not 0 < success <= 1:
        raise ValueError("Локальная доля решений должна быть в (0,1]")
    seconds = (workload["input_per_run"] / (server["prefill_tokens_per_second"] * speed_factor) +
               workload["output_per_run"] / (server["decode_tokens_per_second"] * speed_factor) +
               workload["calls_per_run"] * server["overhead_seconds_per_call"])
    if seconds <= 0 or server["active_kw"] < server["idle_kw"]:
        raise ValueError("Неверные параметры времени/электричества")
    seconds_per_solved = seconds / success
    fixed_parts = {
        "amortization": (server["purchase_usd"] + server["delivery_setup_usd"]) / server["lifetime_months"],
        "hosting": server["hosting_excluding_power_usd_month"], "maintenance": server["maintenance_usd_month"],
        "idle_electricity": server["idle_kw"] * server["hours_per_month"] * server["pue"] * server["electricity_usd_kwh"],
        "external_fixed": server["external_fixed_monthly_usd"] + common_fixed,
    }
    variable = ((server["active_kw"] - server["idle_kw"]) * seconds_per_solved / 3600 *
                server["pue"] * server["electricity_usd_kwh"] +
                server["external_variable_usd_per_run"] / success)
    capacity = math.floor(server["hours_per_month"] * 3600 * server["availability"] *
                          server["utilization_limit"] / server["peak_to_mean"] / seconds_per_solved)
    return {"fixed_parts_usd": fixed_parts, "fixed_monthly_usd": sum(fixed_parts.values()),
            "variable_usd_per_solved": variable, "capacity_solved_month": capacity,
            "seconds_per_attempted_run": seconds, "seconds_per_solved": seconds_per_solved,
            "local_success_fraction_assumed": success}


def comparison(server, api):
    df = server["fixed_monthly_usd"] - api["fixed_monthly_usd"]
    ds = server["variable_usd_per_solved"] - api["variable_usd_per_solved"]
    cap = server["capacity_solved_month"]
    crossing = -df / ds if ds else None
    crossing = crossing if crossing is not None and crossing >= 0 else None
    if ds < 0:
        low, high = max(0, -df / ds), cap
        interval = [low, high] if low < high else None
    elif ds > 0:
        low, high = 0, min(cap, -df / ds)
        interval = [low, high] if high > 0 else None
    else:
        interval = [0, cap] if df < 0 and cap > 0 else None
    return {"api_model": api["model"], "algebraic_intersection_tasks": crossing,
            "intersection_within_capacity": crossing is not None and crossing <= cap,
            "server_cheaper_interval_tasks": interval,
            "note": "Строгое неравенство внутри интервала; в точке пересечения цены равны."}


def build_economics(config, assumptions, measured=None):
    planning = assumptions["api_planning"]
    api_lines = []
    flash_workload = None
    if measured is not None and measured.get("kind") != "measured_api_results":
        raise ValueError("Для измеренного режима нужен summary.json реальных запусков")
    measured_models = {m["model"]: m for m in measured["models"]} if measured else {}
    for model in config["models"]:
        if measured is not None:
            stats = measured_models[model["id"]]
            if (not number(stats["variable_usd_per_solved"]) or not stats["started"] or
                    stats["pending_review"] or stats["unknown_cost_runs"] or stats["not_started"]):
                raise ValueError("Нужен полный прогон и проверка всех исходов без неизвестных расходов")
            if stats["mean_input_tokens_per_started"] is None or stats["mean_output_tokens_per_started"] is None:
                raise ValueError("Неизвестны длины запросов/ответов для расчёта мощности")
            slope = stats["variable_usd_per_solved"]
            workload = {"input_per_run": stats["mean_input_tokens_per_started"],
                        "output_per_run": stats["mean_output_tokens_per_started"],
                        "calls_per_run": stats["calls_per_started"],
                        "success_fraction": stats["solved"] / stats["started"]}
        else:
            calls, success = planning["calls_per_run"], planning["success_fraction"]
            if not 0 < success <= 1 or not 0 <= planning["cached_fraction"] <= 1 or calls < 1:
                raise ValueError("Неверные сценарные доли/число вызовов")
            pricing = model["pricing"][planning["pricing_period"]]
            inp, out, cached = planning["input_tokens_per_call"], planning["output_tokens_per_call"], planning["cached_fraction"]
            slope = ((inp * (1 - cached) * pricing["input_per_million"] +
                      inp * cached * pricing["cache_read_per_million"] + out * pricing["output_per_million"]) *
                     calls / 1e6 + config["other_variable_usd_per_run"]) / success
            workload = {"input_per_run": inp * calls, "output_per_run": out * calls,
                        "calls_per_run": calls, "success_fraction": success}
        api_lines.append({"model": model["id"], "variable_usd_per_solved": slope,
                          "fixed_monthly_usd": model["fixed_monthly_usd"] + config["common_fixed_monthly_usd"]})
        if model["id"] == assumptions["server"]["model"]:
            flash_workload = workload
    if flash_workload is None:
        raise ValueError("Не найдена модель API для сравнения с сервером")
    server = server_cost(assumptions["server"], flash_workload, config["common_fixed_monthly_usd"])
    # Проверяем выбранный локальный контекст, включая повторы как отдельные вызовы.
    max_input = planning["input_tokens_per_call"]
    max_output = planning["output_tokens_per_call"]
    if measured:
        per_run = [r for r in measured["runs"] if r["model"] == assumptions["server"]["model"]]
        # Сумма токенов попыток — консервативная верхняя граница длины отдельного вызова.
        max_input = max(r["input_tokens"] for r in per_run)
        max_output = max(r["output_tokens"] for r in per_run)
    sequence_ok = max_input + max_output <= assumptions["server"]["max_sequence_tokens"]
    memory = assumptions["server"]
    memory_used = sum(memory[k] for k in ("weights_storage_gb", "weights_runtime_reserve_gb", "kv_cache_reserve_gb", "workspace_reserve_gb"))
    if not sequence_ok or memory_used > memory["gpu_memory_gb"]:
        raise ValueError("Конфигурация памяти/контекста не покрывает рабочую нагрузку")
    scenarios = []
    for count in assumptions["load_scenarios"]:
        scenarios.append({"tasks": count,
                          "api_monthly_usd": {a["model"]: a["fixed_monthly_usd"] + count * a["variable_usd_per_solved"] for a in api_lines},
                          "server_monthly_usd": server["fixed_monthly_usd"] + count * server["variable_usd_per_solved"]
                          if count <= server["capacity_solved_month"] else None})
    sensitivity = []
    for speed in memory["throughput_sensitivity_factors"]:
        for success in memory["success_sensitivity_factors"]:
            result = server_cost(memory, flash_workload, config["common_fixed_monthly_usd"], speed, success)
            sensitivity.append({"speed_factor": speed, "success_factor": success, **result,
                                "comparisons": [comparison(result, a) for a in api_lines]})
    return {"kind": "measured_api_plus_assumed_server" if measured else "planning_only_no_api_measurements",
            "currency": "USD", "api": api_lines, "workload_for_server": flash_workload, "server": server,
            "settlement": measured.get("settlement") if measured else None,
            "api_measurements": [{"model": m["model"], "solved": m["solved"], "started": m["started"],
                                  "p50_seconds": m["quantiles"]["duration_seconds"]["p50"],
                                  "p95_seconds": m["quantiles"]["duration_seconds"]["p95"]} for m in measured["models"]] if measured else [],
            "review": measured.get("review") if measured else None,
            "billing_reconciliation": measured.get("billing_reconciliation") if measured else None,
            "memory_budget_gb": memory_used, "scenarios": scenarios,
            "comparisons": [comparison(server, a) for a in api_lines], "sensitivity": sensitivity,
            "expected_load": assumptions["expected_load"], "assumptions": assumptions}


def draw_chart(result, path):
    server = result["server"]
    cap = server["capacity_solved_month"]
    xmax = max(cap * 1.15, max(s["tasks"] for s in result["scenarios"]) * 1.2, 1)
    ymax = max(server["fixed_monthly_usd"] + server["variable_usd_per_solved"] * cap,
               *(a["fixed_monthly_usd"] + a["variable_usd_per_solved"] * xmax for a in result["api"])) * 1.5
    width, height, left, top, pw, ph = 1100, 680, 100, 110, 940, 420
    def x(v): return left + pw * math.log10(1 + v) / math.log10(1 + xmax)
    def y(v): return top + ph - ph * math.log10(1 + v) / math.log10(1 + ymax)
    def txt(px, py, value, **attrs):
        extra = " ".join(f'{k.replace("_", "-")}="{escape(str(v))}"' for k, v in attrs.items())
        return f'<text x="{px:.2f}" y="{py:.2f}" {extra}>{escape(str(value))}</text>'
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="#fff"/>',
             '<g font-family="Arial, sans-serif" font-size="13" fill="#172536">',
             txt(40, 35, "DeepSeek API и собственный сервер: расходы в месяц", font_size=23),
             txt(40, 62, "Плановый расчёт — API-замеры не использованы" if result["kind"].startswith("planning") else
                 "API — журнал и затраты в USD; сервер — обоснованные допущения скорости.", fill="#9a4314"),
             txt(40, 85, "Обе оси: log10(1 + значение). Серверная линия ограничена мощностью.")]
    for power in range(0, math.ceil(math.log10(1 + xmax)) + 1):
        tick = 0 if power == 0 else 10 ** power
        if tick > xmax: continue
        parts.extend([f'<path d="M{x(tick):.2f},{top} V{top+ph}" stroke="#e7edf3"/>',
                      txt(x(tick), top + ph + 24, f"{tick:,}", text_anchor="middle")])
    y_ticks = [0] + [10 ** power for power in range(math.ceil(math.log10(1 + ymax)) + 1)]
    for tick in y_ticks:
        if tick > ymax: continue
        parts.extend([f'<path d="M{left},{y(tick):.2f} H{left+pw}" stroke="#e7edf3"/>',
                      txt(left-12, y(tick)+4, f"{tick:g}", text_anchor="end")])
    colors = ["#1267b0", "#7654b8"]
    for i, api in enumerate(result["api"]):
        points = []
        for j in range(201):
            count = 10 ** (math.log10(1 + xmax) * j / 200) - 1
            points.append(f"{x(count):.2f},{y(api['fixed_monthly_usd']+count*api['variable_usd_per_solved']):.2f}")
        parts.extend([f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[i]}" stroke-width="3"/>',
                      txt(left+20+i*300, 610, api["model"] + " API", fill=colors[i], font_size=15)])
    points = []
    for j in range(201):
        count = 10 ** (math.log10(1 + cap) * j / 200) - 1
        points.append(f"{x(count):.2f},{y(server['fixed_monthly_usd']+count*server['variable_usd_per_solved']):.2f}")
    parts.extend([f'<polyline points="{" ".join(points)}" fill="none" stroke="#c33d29" stroke-width="3"/>',
                  f'<path d="M{x(cap):.2f},{top} V{top+ph}" stroke="#c33d29" stroke-dasharray="5 5"/>',
                  txt(x(cap)-5, top+35, f"Предел: {cap:,} задач/мес.", text_anchor="end", fill="#c33d29"),
                  txt(left+640, 610, "Свой узел 8 × H200", fill="#c33d29", font_size=15)])
    for i, scenario in enumerate(result["scenarios"]):
        count = scenario["tasks"]
        parts.extend([f'<path d="M{x(count):.2f},{top+70} V{top+ph}" stroke="#8c9aa8" stroke-dasharray="2 5"/>',
                      txt(x(count)+5, top+65+i*17, f"Сценарий {count:,}", fill="#566575")])
    expected = result["expected_load"]
    if expected is not None and 0 <= expected <= xmax:
        parts.extend([f'<path d="M{x(expected):.2f},{top} V{top+ph}" stroke="#218637"/>',
                      txt(x(expected), top+20, (f"База (допущение): {expected}" if result["assumptions"].get("expected_load_is_assumed") else f"Ожидается: {expected}"), fill="#218637")])
    for comparison_row in result["comparisons"]:
        crossing = comparison_row["algebraic_intersection_tasks"]
        if comparison_row["intersection_within_capacity"]:
            parts.append(f'<circle cx="{x(crossing):.2f}" cy="{y(server["fixed_monthly_usd"]+crossing*server["variable_usd_per_solved"]):.2f}" r="5" fill="#172536"/>')
            parts.append(txt(x(crossing)+8, y(server["fixed_monthly_usd"]+crossing*server["variable_usd_per_solved"])-10,
                             f"Пересечение: {crossing:,.0f}"))
    parts.extend([txt(left+pw/2, 578, "Решённые задачи в месяц", text_anchor="middle", font_size=16),
                  txt(15, 103, "USD/месяц", font_size=14),
                  txt(40, 646, ("База — допущение; количественного прогноза команды нет." if expected is not None else "Ожидаемая нагрузка неизвестна; пунктиром показаны сценарии, а не прогноз.")),
                  txt(40, 668, "Пересечения в пределах мощности: " + "; ".join(
                      f"{c['api_model']}: {'есть' if c['intersection_within_capacity'] else 'нет'}" for c in result["comparisons"])),
                  "</g></svg>"])
    Path(path).write_text("\n".join(parts), encoding="utf-8")


def write_report(result, directory):
    server = result["server"]
    planning = result["kind"].startswith("planning")
    lines = ["# API и собственное оборудование", "",
             "**Плановый расчёт по допущениям; реальные замеры API не использованы.**" if planning else
             "**API: токены из журнала × сохранённый тариф; сервер: допущения скорости и доли решений.**", "",
             "Источники и обоснование памяти: [sources.md](../sources.md). Все входы: economics.json и config.json.", "",
             f"Сервер: {result['assumptions']['server']['hardware']}.", "",
             f"Постоянные затраты: {server['fixed_monthly_usd']:.2f} USD/месяц; переменные: "
             f"{server['variable_usd_per_solved']:.6f} USD/решение. Мощность: {server['capacity_solved_month']:,} решений/месяц.", "",
             "Состав постоянных расходов:", ""]
    lines += [f"- {key}: {value:.2f} USD/месяц" for key, value in server["fixed_parts_usd"].items()]
    if result.get("review"):
        lines.extend(["", "Разметка исходов: " + ", ".join(result["review"].get("reviewers", [])) +
                      ". Метод: " + result["review"].get("method", "не указан") + "."])
    if (result.get("billing_reconciliation") or {}).get("status") == "requires_provider_statement":
        lines.extend(["", "**Оплата требует сверки с провайдером:** баланс изменился в CNY. "
                      "USD-суммы — сравнение по тарифам, без подтверждения фактического списания."])
    if (result.get("billing_reconciliation") or {}).get("status") == "aggregate_reconciled_to_dashboard_precision":
        reconciliation = result["billing_reconciliation"]
        lines.extend(["", "Общая сумма прогона подтверждена панелью DeepSeek до 0.01 CNY: "
                      f"{reconciliation['dashboard_total_cny']:.2f} CNY при расчёте "
                      f"{reconciliation['calculated_total_cny']:.7f} CNY. Основное сравнение ниже — в одной валюте USD "
                      + (f"по CNY-тарифам / {result['settlement']['cny_per_usd']} CNY/USD, CFETS {result['settlement']['fx_rate_date']}." if result.get("settlement") else
                         "по официальным USD-тарифам; оно не является пересчётом CNY-списания по валютному курсу.")])
    if result["expected_load"] is not None:
        basis = result["assumptions"].get("load_basis", {})
        lines.extend(["", f"Базовая нагрузка (допущение): **{result['expected_load']} решённых задач/месяц**. "
                      f"Формула: {basis.get('assumed_users', '?')} пользователей × "
                      f"{basis.get('assumed_solved_queries_per_workday', '?')} решений/рабочий день × "
                      f"{basis.get('assumed_workdays', '?')} дней. "
                      "Первый чекпоинт задаёт процесс еженедельного мониторинга, но количественных оценок "
                      "команда не предоставила. Все три числа — плановые допущения; рядом показаны сценарии 100 и 10 000."])
    reference = result["assumptions"]["server"].get("performance_reference")
    if reference:
        lines.extend(["", "Ориентир скорости: [опубликованный замер той же модели на 8×H200](" + reference["source"] +
                      "). Плановый runtime: " + reference["engine"] + ". " + reference["planning_discount"] +
                      " Наши длины берутся из журнала, скорость своего сервера не измерялась."])
    lines.extend(["", "| Сценарий, решений/месяц | Flash API, USD | Pro API, USD | Сервер, USD |", "|---:|---:|---:|---:|"])
    for scenario in result["scenarios"]:
        server_value = f"{scenario['server_monthly_usd']:.2f}" if scenario["server_monthly_usd"] is not None else "за пределом мощности"
        lines.append(f"| {scenario['tasks']} | {scenario['api_monthly_usd']['deepseek-flash']:.2f} | "
                     f"{scenario['api_monthly_usd']['deepseek-v4-pro']:.2f} | {server_value} |")
    lines.extend(["", "## Пересечения", ""])
    for c in result["comparisons"]:
        crossing = c["algebraic_intersection_tasks"]
        description = f"математическое пересечение при {crossing:,.0f} задач/месяц" if crossing is not None else "неотрицательного пересечения нет"
        lines.append(f"- {c['api_model']}: {description}; диапазон экономии в пределах мощности: "
                     f"{c['server_cheaper_interval_tasks'] or 'отсутствует'}.")
    cheapest = min(result["api"], key=lambda a: a["fixed_monthly_usd"] +
                   1000 * a["variable_usd_per_solved"])
    lines.extend(["", f"На сценарии 1 000 решений наиболее дешёвый API: {cheapest['model']}.", "",
                  "## Чувствительность собственного узла", "",
                  "| Скорость × | Локальная доля решений × | Мощность, решений/месяц | USD/решение, переменные |",
                  "|---:|---:|---:|---:|"])
    for row in result["sensitivity"]:
        lines.append(f"| {row['speed_factor']} | {row['success_factor']} | {row['capacity_solved_month']} | {row['variable_usd_per_solved']:.6f} |")
    lines.extend(["", "## Решение для пилота", ""])
    if planning:
        lines.append("Предварительный кандидат — Flash API. Финальный выбор по стоимости решённой задачи и времени ожидания "
                     "отложен до реального прогона и проверки исходов. Публиковать этот расчёт как измеренный результат нельзя.")
    else:
        lines.append("Кандидат по стоимости на сценарии 1 000 решений — " + cheapest["model"] +
                     ". Время ожидания смотрите в report.md реального прогона; SLA команды пока не задан, "
                     "поэтому приемлемость задержки должен подтвердить руководитель проекта.")
    lines.extend(["", "Пересмотреть запуск при изменении тарифов/длин запросов/доли решений, "
                  "росте нагрузки к пределу мощности, появлении требований к задержке или возможности использовать уже имеющееся оборудование. "
                  "Покупку обсуждать только если пересечение с Flash и самым дешёвым API попало в допустимую мощность.", "",
                  "![Расходы](costs.svg)", ""])
    (directory / "economics.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--assumptions", type=Path, default=ROOT / "checkpoint3/economics.json")
    parser.add_argument("--summary", type=Path, help="summary.json после реального полного прогона и ручной проверки")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoint3/planning")
    args = parser.parse_args(argv)
    config = read_json(args.config)
    result = build_economics(config, read_json(args.assumptions), read_json(args.summary) if args.summary else None)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "economics_results.json", result)
    draw_chart(result, args.output / "costs.svg")
    write_report(result, args.output)
    print(f"Сохранены экономика и график в {args.output}. Основание: {result['kind']}")


if __name__ == "__main__":
    main()
