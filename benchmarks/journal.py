"""Чтение журнала без потери оборванных/неизвестно оплаченных вызовов."""
from pathlib import Path
import json


def load_runs(path):
    groups = {}
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            run_id, kind = event["run_id"], event["event"]
        except (ValueError, KeyError, TypeError):
            raise ValueError(f"Повреждена строка журнала {line_no}; нельзя молча исключить расходы") from None
        if kind not in {"start", "call_start", "attempt", "run"}:
            raise ValueError(f"Неизвестный тип события в строке {line_no}")
        group = groups.setdefault(run_id, {"start": None, "calls": {}, "attempts": {}, "run": None})
        if kind in {"start", "run"}:
            if group[kind] is not None:
                raise ValueError(f"Повтор события {kind} для {run_id}")
            group[kind] = event
        else:
            key = event["attempt"]["index"] if kind == "attempt" else event["attempt"]
            target = group["attempts"] if kind == "attempt" else group["calls"]
            if key in target:
                raise ValueError(f"Повтор попытки {run_id}/{key}")
            target[key] = event["attempt"] if kind == "attempt" else event
    runs = []
    for run_id, group in groups.items():
        start = group["start"]
        if start is None:
            raise ValueError(f"Нет начала запуска {run_id}")
        if not set(group["attempts"]) <= set(group["calls"]):
            raise ValueError(f"Попытка без call_start: {run_id}")
        attempts = [group["attempts"].get(i, {
            "index": i, "http_status": None, "duration_seconds": None, "usage": None,
            "api_cost_usd": None, "cost_unknown_reason": "Вызов начат, но результат не записан",
            "pricing": None}) for i in sorted(group["calls"])]
        final = group["run"]
        if final:
            if final["attempts"] != attempts or final["call_count"] != len(attempts):
                raise ValueError(f"Итог не совпал с событиями попыток: {run_id}")
            runs.append(final)
        else:
            runs.append({**start, "event": "run", "status": "interrupted", "outcome": "not_solved",
                         "attempts": attempts, "call_count": len(attempts), "duration_seconds": None,
                         "answer": None, "prepared_input": None,
                         "other_cost_usd": None if attempts else 0})
    return runs
