"""Показать число запросов и вызовов по моделям из calls.jsonl."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def summarize(rows):
    requests = defaultdict(list)
    for number, row in enumerate(rows):
        request_id = row.get("request_id") or f"legacy:{number}"
        requests[(row["model"], request_id)].append(row)

    totals = defaultdict(Counter)
    for (model, _), steps in requests.items():
        total = totals[model]
        total["requests"] += 1
        for step in steps:
            local_no_match = (
                step.get("step") == "choice"
                and step["outcome"] == "no_match"
                and "id" not in step
            )
            total["calls"] += step.get("api_called", not local_no_match)
        total["seconds"] += sum(step.get("seconds", 0) for step in steps)
        total["usd"] += sum(step.get("usd", 0) for step in steps)
        outcome = steps[-1]["outcome"]
        if steps[-1].get("step") == "filters" and outcome == "ok":
            outcome = "incomplete"
        category = outcome if outcome in {"ok", "no_match", "invalid"} else "errors"
        total[category] += 1
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", nargs="?", type=Path, default=Path("calls.jsonl"))
    args = parser.parse_args()
    try:
        with args.journal.open(encoding="utf-8") as file:
            rows = [json.loads(line) for line in file if line.strip()]
        totals = summarize(rows)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Не удалось прочитать журнал: {error}\n")

    if not totals:
        print("Журнал пуст.")
        return

    print(
        "Модель | Запросы | Вызовы API | ok | no_match | invalid | Ошибки | Секунды | USD"
    )
    for model, total in sorted(totals.items()):
        print(
            f"{model} | {total['requests']} | {total['calls']} | "
            f"{total['ok']} | {total['no_match']} | {total['invalid']} | "
            f"{total['errors']} | {total['seconds']:.1f} | {total['usd']:.6f}"
        )


if __name__ == "__main__":
    main()
