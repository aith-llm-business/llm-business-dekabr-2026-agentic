"""Файлы, схема ответа, расходы и локальная загрузка .env."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "checkpoint3/config.json"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def load_key():
    """Только переменная окружения и простой KEY=value; shell-код не исполняется."""
    if os.environ.get("DEEPSEEK_API_KEY"):
        return os.environ["DEEPSEEK_API_KEY"]
    env = ROOT / ".env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.strip().partition("=")
            if sep and name.strip() == "DEEPSEEK_API_KEY":
                return value.strip().strip("\"'")
    return ""


def number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def token_count(value):
    return type(value) is int and value >= 0


def usage_values(usage):
    """Нативные токены DeepSeek: cache входит во вход, reasoning — в выход."""
    if not isinstance(usage, dict):
        usage = {}
    inp, out = usage.get("prompt_tokens"), usage.get("completion_tokens")
    details = usage.get("prompt_tokens_details") or {}
    cached = usage.get("prompt_cache_hit_tokens")
    if cached is None and isinstance(details, dict):
        cached = details.get("cached_tokens")
    miss = usage.get("prompt_cache_miss_tokens")
    consistent = (token_count(inp) and token_count(out) and token_count(cached) and cached <= inp)
    if miss is not None and (not token_count(miss) or not consistent or miss + cached != inp):
        consistent = False
    total = usage.get("total_tokens")
    if total is not None and (not token_count(total) or not token_count(inp) or
                              not token_count(out) or total != inp + out):
        consistent = False
    tools = usage.get("server_tool_use") or {}
    if not isinstance(tools, dict) or any(v != 0 for v in tools.values()):
        consistent = False  # серверные инструменты в этом эксперименте не подключены
    return {"input_tokens": inp if token_count(inp) else None,
            "output_tokens": out if token_count(out) else None,
            "cached_input_tokens": cached if token_count(cached) else None,
            "usage_consistent": consistent}


def price_usage(usage, pricing):
    """Расчёт по сохранённому тарифу, не сумма списания из кабинета провайдера."""
    values = usage_values(usage)
    if not values["usage_consistent"]:
        return None
    inp, out, cached = (values[k] for k in ("input_tokens", "output_tokens", "cached_input_tokens"))
    return ((inp - cached) * pricing["input_per_million"] +
            cached * pricing["cache_read_per_million"] +
            out * pricing["output_per_million"]) / 1_000_000


def validate_answer(content, allowed_sources):
    try:
        value = json.loads(content)
    except (ValueError, TypeError):
        raise ValueError("Ответ не является JSON") from None
    fields = {"answer", "sources", "needs_clarification", "missing_information"}
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("Неверные поля ответа")
    if not isinstance(value["answer"], str) or not value["answer"].strip():
        raise ValueError("Пустой ответ")
    sources = value["sources"]
    if not isinstance(sources, list) or not all(isinstance(s, str) for s in sources):
        raise ValueError("Неверный список источников")
    if len(set(sources)) != len(sources) or not set(sources) <= set(allowed_sources):
        raise ValueError("Источник отсутствует в контексте или дублируется")
    if type(value["needs_clarification"]) is not bool:
        raise ValueError("needs_clarification должен быть bool")
    missing = value["missing_information"]
    if not isinstance(missing, list) or not all(isinstance(s, str) and s.strip() for s in missing):
        raise ValueError("Неверный список недостающих сведений")
    if value["needs_clarification"] != bool(missing):
        raise ValueError("Уточнение и список недостающих сведений противоречат друг другу")
    if not sources and not value["needs_clarification"]:
        raise ValueError("Ответ без уточнения должен содержать источники")
    return value


def validate_config(config):
    if config.get("provider") != "deepseek" or config.get("base_url") != "https://api.deepseek.com":
        raise ValueError("Согласован прямой API DeepSeek")
    if config.get("currency") != "USD" or not number(config.get("budget_usd")):
        raise ValueError("Требуются бюджет и валюта USD")
    if not 0 < config["budget_usd"] <= 3:
        raise ValueError("Согласованный предел — 3 USD на весь эксперимент")
    for key in ("repeats", "top_k", "max_attempts"):
        if not token_count(config.get(key)) or config[key] < 1:
            raise ValueError(f"Неверное значение {key}")
    if config["max_attempts"] > 2 or config["repeats"] > 3 or config["top_k"] != 5:
        raise ValueError("Согласовано top-5, до 3 повторов и до 2 попыток")
    for key in ("timeout_seconds", "retry_delay_seconds", "other_variable_usd_per_run",
                "common_fixed_monthly_usd"):
        if not number(config.get(key)):
            raise ValueError(f"Неверное значение {key}")
    if not 0 < config["timeout_seconds"] <= 90:
        raise ValueError("Тайм-аут должен быть в пределах 90 секунд")
    settings = config["settings"]
    if settings != {"temperature": 0, "max_tokens": 1024, "response_format": {"type": "json_object"},
                    "thinking": {"type": "disabled"}}:
        raise ValueError("Настройки отличаются от согласованного эксперимента")
    allowed = {"deepseek-flash", "deepseek-v4-pro"}
    if {m["id"] for m in config["models"]} != allowed or len(config["models"]) != 2:
        raise ValueError("Нужны две согласованные модели DeepSeek")
    for model in config["models"]:
        for period in ("peak", "off_peak"):
            for key in ("input_per_million", "output_per_million", "cache_read_per_million"):
                if not number(model["pricing"][period].get(key)):
                    raise ValueError("Неизвестный тариф")
        if not number(model.get("fixed_monthly_usd")):
            raise ValueError("Неизвестные фиксированные расходы")
    return config
