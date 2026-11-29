"""Прогнать учебный набор на двух моделях и проверить рекомендации."""

import argparse
import hashlib
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from openai import OpenAI

import kino
from kinobot.catalog import load_catalog

ROOT = Path(__file__).resolve().parent
OLLAMA_URL = "http://127.0.0.1:11434/v1"
MODELS = (kino.MODEL, kino.OLLAMA_MODEL)


def load_queries(path, known):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("Нужен непустой список запросов")
    queries = {}
    for item in data:
        query, expect = item["query"], item["expect"]
        if not isinstance(query, str) or not query.strip() or query in queries:
            raise ValueError("Запросы должны быть непустыми и уникальными")
        if not isinstance(expect, dict) or not expect:
            raise ValueError(f"Нет ожидания для запроса {query!r}")
        if expect.keys() - {"status", "no_match", "must", "forbid"}:
            raise ValueError(f"Неизвестные поля ожидания для запроса {query!r}")
        for key in ("must", "forbid"):
            ids = expect.get(key, [])
            if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
                raise ValueError(f"{key} должен содержать список ID для {query!r}")
            unknown = set(ids) - known
            if unknown:
                raise ValueError(
                    f"ID из {key} отсутствуют в каталоге: {sorted(unknown)}"
                )
        queries[query] = expect
    return queries


def read_results(path, benchmark, runs):
    results = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("benchmark") == benchmark and 1 <= row["run"] <= runs:
                results[row["model"], row["request"], row["run"]] = row
    return results


def evaluate(client, model, films, known, query, expect, benchmark, run):
    started = time.perf_counter()
    with kino.capture_calls() as calls:
        result = kino.pick(client, model, films, query)
    last = calls[-1] if calls else {}
    if last.get("outcome") in {"no_connection", "error_401", "error_403", "error_429"}:
        raise RuntimeError(
            f"{model}: {last['outcome']}. Прогон можно продолжить позже."
        )

    picks = []
    if isinstance(result, kino.Recommendation):
        outcome = result.status
        picks = [pick.film_id for pick in result.picks]
    elif isinstance(result, kino.ConsentNeeded):
        outcome = "clarify"
    else:
        outcome = last.get("outcome", "invalid")
        if outcome == "ok":
            outcome = "invalid"

    proposed = set(last.get("proposed", picks))
    foreign = proposed - known
    forbidden = proposed.intersection(expect.get("forbid", []))
    expected = expect.get("status", "no_match" if expect.get("no_match") else "ok")
    problems = []
    if outcome != expected:
        problems.append(f"ожидался {expected}, получен {outcome}")
    if expect.get("must") and not set(picks).intersection(expect["must"]):
        problems.append("нет ни одного ID из must")
    if forbidden:
        problems.append("есть ID из forbid")
    if foreign:
        problems.append("есть ID вне каталога")

    if last.get("step") == "choice":
        row = last
    else:
        row = {
            "time": time.strftime("%H:%M:%S"),
            "model": model,
            "request": query,
            "step": "choice",
            "request_id": last.get("request_id") or uuid4().hex,
            "seconds": 0,
            "api_called": False,
        }
        calls.append(row)
    row.update(
        benchmark=benchmark,
        run=run,
        outcome=outcome,
        film_ids=picks,
        forbidden_ids=sorted(forbidden),
        foreign_ids=sorted(foreign),
        problems=problems,
        passed=not problems,
        elapsed_seconds=round(time.perf_counter() - started, 3),
        total_usd=sum(call.get("usd", 0) for call in calls),
    )
    return calls


def print_summary(results, total):
    print(
        "Модель | Готово | Пройдено | Доля | Ответы с forbid | Чужие ID | Секунды | USD"
    )
    for model in MODELS:
        rows = [row for key, row in results.items() if key[0] == model]
        count = len(rows)
        passed = sum(row["passed"] for row in rows)
        rate = f"{passed / count:.1%}" if count else "—"
        print(
            f"{model} | {count}/{total} | {passed} | {rate} | "
            f"{sum(bool(row['forbidden_ids']) for row in rows)} | "
            f"{sum(len(row['foreign_ids']) for row in rows)} | "
            f"{sum(row['elapsed_seconds'] for row in rows):.1f} | "
            f"{sum(row['total_usd'] for row in rows):.6f}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=ROOT / "data/films.json")
    parser.add_argument("--queries", type=Path, default=ROOT / "queries.json")
    parser.add_argument("--journal", type=Path, default=ROOT / "calls.jsonl")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--report-only", action="store_true", help="Без вызовов моделей"
    )
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs должен быть положительным")

    try:
        films = load_catalog(args.catalog)
        known = {film["id"] for film in films}
        queries = load_queries(args.queries, known)
        fingerprint = json.dumps(
            [films, queries, MODELS, OLLAMA_URL], ensure_ascii=False
        )
        benchmark = hashlib.sha256(fingerprint.encode()).hexdigest()
        results = read_results(args.journal, benchmark, args.runs)
        pending = [
            (model, query, run)
            for run in range(1, args.runs + 1)
            for query in queries
            for model in MODELS
            if (model, query, run) not in results
        ]
        if pending and not args.report_only:
            load_dotenv(ROOT / ".env")
            with ExitStack() as stack:
                clients = {}
                pending_models = {model for model, _, _ in pending}
                if kino.MODEL in pending_models:
                    if not os.environ.get("OPENAI_API_KEY"):
                        raise ValueError(f"Для {kino.MODEL} нужен OPENAI_API_KEY")
                    clients[kino.MODEL] = stack.enter_context(OpenAI(max_retries=0))
                if kino.OLLAMA_MODEL in pending_models:
                    clients[kino.OLLAMA_MODEL] = stack.enter_context(
                        OpenAI(base_url=OLLAMA_URL, api_key="ollama", max_retries=0)
                    )
                with args.journal.open("a", encoding="utf-8") as file:
                    for model, query, run in pending:
                        calls = evaluate(
                            clients[model],
                            model,
                            films,
                            known,
                            query,
                            queries[query],
                            benchmark,
                            run,
                        )
                        row = calls[-1]
                        file.write(
                            "".join(
                                json.dumps(call, ensure_ascii=False) + "\n"
                                for call in calls
                            )
                        )
                        file.flush()
                        results[model, query, run] = row
                        verdict = "; ".join(row["problems"]) or "пройден"
                        print(
                            f"{model} · {run}/{args.runs} · {query} — {verdict}",
                            flush=True,
                        )
        print_summary(results, len(queries) * args.runs)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Проверка остановлена: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
