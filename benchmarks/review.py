"""Создать лист ручной проверки, не подменяя валидность JSON успехом задачи."""
import argparse
import csv
import json
from pathlib import Path

from .common import ROOT, read_json
from .journal import load_runs


def load_reviews(path, runs):
    if path is None or not Path(path).exists():
        return {}
    by_id = {r["run_id"]: r for r in runs}
    result = {}
    with Path(path).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            rid = row["run_id"]
            if rid not in by_id or rid in result:
                raise ValueError("Лист проверки содержит чужой или повторный run_id")
            outcome = row["outcome"]
            if outcome not in {"pending_review", "solved", "not_solved"}:
                raise ValueError("Допустимы pending_review, solved и not_solved")
            if outcome != "pending_review" and (not row["reviewer"].strip() or not row["note"].strip()):
                raise ValueError("Для исхода нужны reviewer (псевдоним) и note")
            if outcome == "solved" and by_id[rid]["status"] != "ok":
                raise ValueError("Нельзя отметить ошибку/невалидный ответ как solved")
            result[rid] = row
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "checkpoint3/runs")
    args = parser.parse_args(argv)
    runs = load_runs(args.directory / "journal.jsonl")
    manifest = read_json(args.directory / "manifest.json")
    criteria = {c["case_id"]: c for c in manifest["criteria"]["cases"]}
    path = args.directory / "review.csv"
    if path.exists():
        raise ValueError("review.csv уже существует: не перезаписываем решения проверяющего")
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["run_id", "case_id", "model", "outcome", "reviewer", "note"], lineterminator="\n")
        writer.writeheader()
        for run in runs:
            writer.writerow({"run_id": run["run_id"], "case_id": run["case_id"], "model": run["model"],
                             "outcome": "pending_review", "reviewer": "", "note": ""})
    lines = ["# Ручная проверка исходов", "", "В review.csv заполните outcome, reviewer (псевдоним), note.",
             "Не записывайте реальные имена сотрудников. JSON ok ещё не означает solved.", "",
             "Сверяйте утверждения с prepared_input каждого запуска в journal.jsonl.", ""]
    for run in runs:
        lines.extend([f"## {run['run_id']}", "", f"Вопрос: {criteria[run['case_id']]['query']}", "",
                      f"Критерий: {criteria[run['case_id']]['expected_answer']}", "",
                      f"Уточнение допускается: {criteria[run['case_id']]['allow_clarification']}", "",
                      f"Статус: {run['status']}", "", "Ответ:", "",
                      "    " + json.dumps(run["answer"], ensure_ascii=False), ""])
    (args.directory / "review.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Созданы {path} и review.md. После проверки запустите benchmarks.report.")


if __name__ == "__main__":
    main()
