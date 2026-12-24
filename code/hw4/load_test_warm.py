"""HW4: warm, in-process benchmark; requires the original load_test.py beside it."""

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path

from load_test import (
    DATASET,
    INDEX,
    PIPELINES,
    ROOT,
    fingerprint,
    fmt,
    git_info,
    hardware,
    read_questions,
    summarize,
)


class SharedSearch:
    """One loaded search instance; serialize retrieval, not LLM calls."""

    def __init__(self, search):
        self._search = search
        self._lock = threading.Lock()
        self._local = threading.local()
        self.args = search.args

    def __getattr__(self, name):
        return getattr(self._search, name)

    def reset_stats(self):
        self._local.wait = 0.0
        self._local.retrieval = 0.0

    def stats(self):
        return {
            "retrieval_lock_wait_s": getattr(self._local, "wait", 0.0),
            "retrieval_s": getattr(self._local, "retrieval", 0.0),
        }

    def search(self, *args, **kwargs):
        start = time.perf_counter()
        with self._lock:
            acquired = time.perf_counter()
            self._local.wait = getattr(self._local, "wait", 0.0) + acquired - start
            try:
                return self._search.search(*args, **kwargs)
            finally:
                self._local.retrieval = (
                    getattr(self._local, "retrieval", 0.0) + time.perf_counter() - acquired
                )


def error_category(exc):
    value = str(exc).lower()
    if "429" in value or "rate limit" in value:
        return "rate_limit"
    if "out of memory" in value or isinstance(exc, MemoryError):
        return "out_of_memory"
    if "timeout" in value or "timed out" in value:
        return "timeout"
    if "401" in value or "403" in value or "unauthorized" in value:
        return "authentication_or_access"
    return type(exc).__name__


def request(run_fn, search, llm, question, pipeline, concurrency, phase):
    qid, query = question
    search.reset_stats()
    llm.calls.clear()
    start = time.perf_counter()
    row = {"question_id": qid, "pipeline": pipeline, "concurrency": concurrency, "phase": phase}
    try:
        result = run_fn(query, search, llm)
        answer = result["answer"]
        latency = float(result["latency_s"])
        sources = result["sources"]
        if not isinstance(answer, str) or not answer.strip() or not isinstance(sources, list):
            raise ValueError("Invalid or empty answer")
        if not math.isfinite(latency) or latency < 0:
            raise ValueError("Invalid latency")
        row.update(
            status="ok", error=None, pipeline_s=latency, source_count=len(sources),
            retrieval_steps=result.get("retrieval_steps"), logical_llm_calls=len(llm.calls),
        )
    except Exception as exc:
        # Never persist raw response, credentials, exception text or retrieved context.
        row.update(status="error", error=error_category(exc), logical_llm_calls=len(llm.calls))
    finally:
        row["wall_s"] = time.perf_counter() - start
        row.update(search.stats())
        llm.calls.clear()
    return row


def run_series(run_fn, search, clients, questions, pipeline, concurrency, log):
    available = queue.Queue()
    for client in clients[:concurrency]:
        available.put(client)

    def task(question):
        client = available.get()
        try:
            return request(run_fn, search, client, question, pipeline, concurrency, "measured")
        finally:
            available.put(client)

    rows = []
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(task, q) for q in questions]
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            rows.append(row)
            log(row)
            print(f"{pipeline} C={concurrency}: {len(rows)}/{len(questions)} {row['status']} {row['wall_s']:.2f}s", flush=True)
    result = summarize(rows, time.perf_counter() - start, pipeline, concurrency)
    successful = [r for r in rows if r["status"] == "ok"]
    result["mean_retrieval_lock_wait_s"] = (
        sum(r["retrieval_lock_wait_s"] for r in successful) / len(successful) if successful else None
    )
    result["mean_retrieval_s"] = (
        sum(r["retrieval_s"] for r in successful) / len(successful) if successful else None
    )
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="execute real paid inference")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--pipelines", nargs="+", choices=PIPELINES, default=list(PIPELINES))
    parser.add_argument("--warmup", type=int, default=1, help="warmup requests per pipeline")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--output", type=Path, default=ROOT / "habr_rag_output/hw4_warm")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    parser.add_argument("--model", default=os.getenv("OPENROUTER_MODEL", "openai/gpt-4.1-mini"))
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--candidate-k", type=int, default=60)
    parser.add_argument("--context-chars", type=int, default=24000)
    parser.add_argument("--machine", default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (args.requests < 1 or args.warmup < 0 or min(args.concurrency) < 1
            or max(args.concurrency) > args.requests or len(set(args.concurrency)) != len(args.concurrency)
            or len(set(args.pipelines)) != len(args.pipelines) or args.candidate_k < args.top_k
            or min(args.top_k, args.candidate_k, args.context_chars) < 1):
        parser.error("Invalid requests/concurrency/warmup/search parameters")
    args.concurrency.sort()
    return args


def write_outputs(out, config, summaries, status):
    def save(name, value):
        (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    save("run_config.json", config)
    save("summary.json", {"status": status, "series": summaries})
    hw = config["hardware"]
    lines = [
        "# ДЗ №4 — нагрузочный тест с предварительно загруженными моделями", "",
        f"Статус: **{status}**.", "",
        "## Стенд", "",
        f"- ОС: {hw['os']}", f"- CPU: {hw['cpu']}; логических ядер: {hw['logical_cpus']}",
        f"- RAM (GiB): {hw.get('ram_gib', 'не определено')}",
        f"- Python: {hw['python']}; device: {config['device']}",
        f"- Дополнительное описание: {config['machine'] or 'не указано'}",
        f"- Git commit: {config['git']['commit']}; dirty: {config['git']['dirty_at_start']}",
        f"- LLM: `{config['model']}`; retrieval: `{config['mode']}`; seed: {config['seed']}",
        f"- Dataset SHA-256: `{config['dataset_sha256']}`",
        f"- Index manifest SHA-256: `{config['index_sha256']}`", "",
        "## Методика", "",
        "Один процесс Python на весь эксперимент. Search (E5, BM25, Qdrant) создаётся один раз; "
        "LLM-клиенты создаются заранее по максимальному параллелизму, по отдельному клиенту на активный запрос. "
        "Доступ к общей модели защищён lock: retrieval сериализован, LLM-вызовы выполняются конкурентно. "
        "Время ожидания lock входит в latency. Инициализация и прогрев не входят в измеряемые серии. "
        "Нет внешнего таймаута CLI; применяются таймауты/ретраи существующего клиента HW3. "
        "Тест in-process, не HTTP-сервис; сеть OpenRouter учитывается. TTFT не измеряется.", "",
        f"- Вопросов на серию: {len(config['question_ids'])}; C: {config['concurrency']}",
        f"- Прогрев: {config['warmup']} на pipeline, не входит в метрики.",
        f"- Инициализация (импорты HW3, Search, LLM): **{fmt(config.get('initialization_s'))} с**.", "",
        "## Результаты", "",
        "| Режим | C | N | OK | p50, с | p95, с | Pipeline p95, с | RPS | Ошибки, % | Среднее ожидание lock, с | SLO |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summaries:
        cells = [row['pipeline'], row['concurrency'], row['requests'], row['successful'],
                 fmt(row['wall_p50_s']), fmt(row['wall_p95_s']), fmt(row['pipeline_p95_s']),
                 fmt(row['successful_rps'], 3), fmt(row['error_rate_pct']),
                 fmt(row['mean_retrieval_lock_wait_s']), 'да' if row['wall_slo_observed'] else 'нет']
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    lines += ["", "p95 — nearest-rank по успешным запросам; RPS — успешные / длительность серии. "
              "SLO: p95 ≤ 40 с и error rate ≤ 2%; малый N не доказывает статистическое выполнение SLA.", "",
              "## Интерпретация", ""]
    for row in summaries:
        if row["errors"]:
            lines.append(f"- {row['pipeline']} C={row['concurrency']}: ошибки `{json.dumps(row['error_types'], ensure_ascii=False)}`.")
    for p in config["pipelines"]:
        group = [s for s in summaries if s["pipeline"] == p]
        if group:
            passing = [str(s["concurrency"]) for s in group if s["wall_slo_observed"]]
            lines.append(f"- {p}: наблюдаемый SLO выполнен при C = {', '.join(passing) or 'ни одной проверенной конфигурации'}.")
    lines += ["", "Сравнить с исходным CLI (`../hw4/report.md`) только при одинаковых данных, LLM, device и параметрах retrieval. "
              "Разница отражает также изменение модели исполнения: одна шаренная Search и сериализованный retrieval вместо нескольких независимых процессов. "
              "Не трактовать разницу как чистую стоимость загрузки модели. При росте ожидания lock проверять возможности батчинга или отдельного embedding-сервиса.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    count = len(args.concurrency) * args.requests + args.warmup
    calls = sum((1 if p == 'baseline' else 4) * count for p in args.pipelines)
    print(f"Requests incl. warmup: {len(args.pipelines) * count}; logical LLM calls up to {calls} before retries.", flush=True)
    if not args.run:
        print("Dry run; add --run for real inference.")
        return 0

    if sys.platform == "win32" and not sys.flags.utf8_mode:
        raise SystemExit("Run with python -X utf8 to avoid Windows FastEmbed encoding errors")
    args.dataset, args.index, out = (p.resolve() for p in (args.dataset, args.index, args.output))
    questions, warm = read_questions(args.dataset, args.requests, args.seed)
    config = {
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "hardware": hardware(), "git": git_info(),
        "dataset_sha256": fingerprint(args.dataset), "index_sha256": fingerprint(args.index),
        "question_ids": [q[0] for q in questions], "warmup_question_id": warm[0][0],
        "pipelines": args.pipelines, "concurrency": args.concurrency, "seed": args.seed, "warmup": args.warmup,
        "model": args.model, "mode": args.mode, "device": args.device, "top_k": args.top_k,
        "candidate_k": args.candidate_k, "context_chars": args.context_chars, "machine": args.machine,
        "execution": "in_process_shared_search_serial_retrieval", "initialization_s": None,
    }
    out.mkdir(parents=True, exist_ok=True)
    if any((out / n).exists() for n in ("run_config.json", "summary.json", "report.md", "results.jsonl")):
        raise SystemExit("Output already exists; choose a fresh --output directory")
    summaries = []
    write_outputs(out, config, summaries, "initializing")
    print("Loading HW3 imports, E5/BM25, Qdrant and LLM clients once...", flush=True)
    start = time.perf_counter()
    try:
        sys.path.insert(0, str(ROOT / "code/hw3"))
        import agentic
        import baseline
        from common import search_args
        from llm import LLM
        from search import Search

        parser = search_args(argparse.ArgumentParser())
        search_cli = ["--index", str(args.index), "--mode", args.mode, "--top-k", str(args.top_k),
                      "--candidate-k", str(args.candidate_k), "--context-chars", str(args.context_chars)]
        if args.device != "auto":
            search_cli += ["--device", args.device]
        search = SharedSearch(Search(parser.parse_args(search_cli)))
        clients = [LLM(args.model) for _ in range(max(args.concurrency))]
        functions = {"baseline": baseline.run, "agentic": agentic.run}
    except Exception as exc:
        config["initialization_s"] = time.perf_counter() - start
        config["initialization_error"] = error_category(exc)
        write_outputs(out, config, summaries, "initialization_failed")
        print(f"Initialization failed: {config['initialization_error']}", file=sys.stderr)
        return 2
    config["initialization_s"] = time.perf_counter() - start
    print(f"Initialization complete: {config['initialization_s']:.2f}s (excluded from request metrics)", flush=True)
    write_outputs(out, config, summaries, "incomplete")
    with (out / "results.jsonl").open("x", encoding="utf-8") as handle:
        def log(row):
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()

        for pipeline in args.pipelines:
            fn = functions[pipeline]
            for i in range(args.warmup):
                row = request(fn, search, clients[i % len(clients)], warm[0], pipeline, 1, "warmup")
                log(row)
                if row["status"] != "ok":
                    write_outputs(out, config, summaries, "warmup_failed")
                    print(f"Warmup failed: {pipeline}: {row['error']}", file=sys.stderr)
                    return 2
            for concurrency in args.concurrency:
                summaries.append(run_series(fn, search, clients, questions, pipeline, concurrency, log))
                write_outputs(out, config, summaries, "incomplete")
    write_outputs(out, config, summaries, "complete")
    print(f"Report: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
