"""Closed-loop end-to-end CLI benchmark for the HW3 RAG pipelines."""

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "code/gen_evals_dataset/rag_eval_dataset_v2.json"
INDEX = ROOT / "habr_rag_output/hw3/index.json"
OUTPUT = ROOT / "habr_rag_output/hw4"
PIPELINES = ("baseline", "agentic")


def percentile(values, p):
    """Nearest-rank empirical percentile (no interpolation)."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * p / 100) - 1)]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_questions(path, count, seed):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("Expected the HW3 JSON array of question objects")
    all_questions = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("question"), str):
            raise ValueError("Each dataset row must contain a question string")
        question = row["question"].strip()
        if question and question not in seen:
            all_questions.append((str(row.get("id", len(all_questions))), question))
            seen.add(question)
    if len(all_questions) < count:
        raise ValueError(f"Need {count} unique questions; found {len(all_questions)}")
    random.Random(seed).shuffle(all_questions)
    return all_questions[:count], all_questions[count : count + 1] or all_questions[:1]


def command(args, pipeline, question):
    cmd = [
        sys.executable, str(ROOT / "code/hw3" / f"{pipeline}.py"),
        "--mode", args.mode, "--model", args.model,
        "--index", str(args.index), "--question", question,
        "--top-k", str(args.top_k), "--candidate-k", str(args.candidate_k),
        "--context-chars", str(args.context_chars),
    ]
    if args.device != "auto":
        cmd += ["--device", args.device]
    print(cmd)
    return cmd


def invoke(cmd, timeout):
    start = time.perf_counter()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    try:
        proc = subprocess.run(
            cmd, cwd=ROOT, env=env, capture_output=True, encoding="utf-8",
            errors="replace", timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        return {"status": "error", "error": "timeout", "wall_s": time.perf_counter() - start}
    except OSError:
        return {"status": "error", "error": "process_start", "wall_s": time.perf_counter() - start}
    wall = time.perf_counter() - start
    base = {"wall_s": wall, "returncode": proc.returncode}
    if proc.returncode != 0:
        # Do not persist stdout/stderr: external errors can contain credentials or context.
        stderr = proc.stderr.lower()
        if "429" in stderr or "rate limit" in stderr or "too many requests" in stderr:
            error = "rate_limit"
        elif "out of memory" in stderr or "memoryerror" in stderr:
            error = "out_of_memory"
        elif "401" in stderr or "403" in stderr or "unauthorized" in stderr:
            error = "authentication_or_access"
        else:
            error = "nonzero_exit"
        return dict(base, status="error", error=error)
    try:
        data = json.loads(proc.stdout)
        answer = data["answer"]
        latency = float(data["latency_s"])
        sources = data["sources"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("empty answer")
        if not isinstance(sources, list) or not math.isfinite(latency) or latency < 0:
            raise ValueError("invalid result")
    except (ValueError, KeyError, TypeError, OverflowError):
        return dict(base, status="error", error="invalid_or_empty_json")
    return dict(base, status="ok", pipeline_s=latency, source_count=len(sources),
                retrieval_steps=data.get("retrieval_steps"), error=None)


def run_one(args, pipeline, concurrency, question, phase="measured"):
    qid, query = question
    return dict(invoke(command(args, pipeline, query), args.timeout),
                pipeline=pipeline, concurrency=concurrency, question_id=qid, phase=phase)


def summarize(rows, elapsed, pipeline, concurrency):
    ok = [r for r in rows if r["status"] == "ok"]
    wall = [r["wall_s"] for r in ok]
    internal = [r["pipeline_s"] for r in ok]
    errors = {}
    for row in rows:
        if row["status"] != "ok":
            error = row["error"]
            errors[error] = errors.get(error, 0) + 1
    error_rate = 100 * (len(rows) - len(ok)) / len(rows) if rows else None
    return {
        "pipeline": pipeline, "concurrency": concurrency, "requests": len(rows),
        "successful": len(ok), "errors": len(rows) - len(ok), "error_types": errors,
        "error_rate_pct": error_rate, "duration_s": elapsed,
        "wall_p50_s": statistics.median(wall) if wall else None,
        "wall_p95_s": percentile(wall, 95), "wall_max_s": max(wall) if wall else None,
        "pipeline_p50_s": statistics.median(internal) if internal else None,
        "pipeline_p95_s": percentile(internal, 95),
        "successful_rps": len(ok) / elapsed if elapsed > 0 else None,
        "completed_rps": len(rows) / elapsed if elapsed > 0 else None,
        "wall_slo_observed": bool(wall and percentile(wall, 95) <= 40 and error_rate <= 2),
        "pipeline_slo_observed": bool(internal and percentile(internal, 95) <= 40 and error_rate <= 2),
    }


def hardware():
    result = {"os": platform.platform(), "python": platform.python_version(),
              "cpu": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count()}
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    result["cpu"] = line.split(":", 1)[1].strip()
                    break
            result["ram_gib"] = round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30, 2)
        except (OSError, ValueError):
            pass
    elif sys.platform == "win32":
        try:
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (f"value{i}", ctypes.c_ulonglong) for i in range(7)
                ]

            memory = MemoryStatus()
            memory.length = ctypes.sizeof(memory)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
                result["ram_gib"] = round(memory.value0 / 2**30, 2)
        except (AttributeError, OSError):
            pass
    elif sys.platform == "darwin":
        try:
            result["ram_gib"] = round(int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 2**30, 2)
            result["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return result


def git_info():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        return {"commit": commit, "dirty_at_start": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty_at_start": None}


def fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def table_cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def report(config, summaries, state):
    hw = config["hardware"]
    lines = [
        "# ДЗ №4 — нагрузочное тестирование", "", f"Статус: **{state}**.", "",
        "## Окружение", "",
        f"- Время старта (UTC): {config['started_utc']}",
        f"- ОС: {hw['os']}", f"- CPU: {hw['cpu']}; логических ядер: {hw['logical_cpus']}",
        f"- RAM (GiB): {hw.get('ram_gib', 'не определено автоматически')}",
        f"- Python: {hw['python']}; Embedding device: {config['device']}",
        f"- Место запуска / GPU / дополнительные сведения: {config['machine'] or 'не указано'}",
        f"- Git commit: `{config['git']['commit']}`; незакоммиченные изменения: {config['git']['dirty_at_start']}",
        f"- LLM: `{config['model']}`; retrieval: `{config['mode']}`; top-k: {config['top_k']}; candidates: {config['candidate_k']}; context chars: {config['context_chars']}",
        f"- Qdrant: {config['qdrant_description']}",
        f"- Dataset SHA-256: `{config['dataset_sha256']}`", f"- Index manifest SHA-256: `{config['index_sha256']}`",
        "", "## Методика", "",
        f"Один фиксированный набор из {len(config['question_ids'])} уникальных вопросов (seed {config['seed']}) для всех серий. "
        "Closed-loop: до C одновременно работающих CLI-процессов; после завершения запускается следующий. "
        f"Прогрев: {config['warmup']} пробных вызовов на режим до измерений; таймаут внешнего CLI: {config['timeout']} с. "
        "Индекс неизменен, LLM-as-Judge отключён. Каждый запрос запускает новый Python-процесс; wall latency включает загрузку моделей, поиск и генерацию. "
        "Внутренняя latency взята из поля latency_s HW3 и не включает создание Search/LLM.", "",
        "p50 — медиана, p95 — nearest rank по успешным запросам. RPS = число успешных / длительность серии; ошибки включают таймауты, ненулевой exit code и невалидный/пустой JSON. "
        "Корректный отказ с непустым ответом и без источников считается техническим успехом, а не доказательством качества. TTFT не измеряется (нет streaming).", "",
        "## Результаты", "",
        "| Режим | C | N | OK | Wall p50, с | Wall p95, с | Pipeline p95, с | RPS | Ошибки | Error rate, % | Wall SLO |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in summaries:
        lines.append("| " + " | ".join(map(table_cell, [s['pipeline'], s['concurrency'], s['requests'], s['successful'], fmt(s['wall_p50_s']), fmt(s['wall_p95_s']), fmt(s['pipeline_p95_s']), fmt(s['successful_rps'], 3), s['errors'], fmt(s['error_rate_pct']), 'да' if s['wall_slo_observed'] else 'нет'])) + " |")
    lines += ["", "## Интерпретация", "", "Порог: p95 ≤ 40 с и error rate ≤ 2%. Оценка по малой выборке описательная, не статистическая гарантия SLA.", ""]
    for p in config["pipelines"]:
        group = [s for s in summaries if s["pipeline"] == p]
        if not group:
            continue
        passing = [str(s["concurrency"]) for s in group if s["wall_slo_observed"]]
        lines.append(f"- **{p}**: наблюдаемый wall SLO выполнен при C = {', '.join(passing) or 'ни одной проверенной конфигурации'}.")
        first, last = group[0], group[-1]
        if len(group) > 1 and first['successful_rps'] and first['wall_p95_s'] is not None and last['wall_p95_s'] is not None:
            lines.append(f"  При C={first['concurrency']} → {last['concurrency']} p95 изменился с {fmt(first['wall_p95_s'])} до {fmt(last['wall_p95_s'])} с, RPS — с {fmt(first['successful_rps'],3)} до {fmt(last['successful_rps'],3)}.")
        for s in group:
            if s['errors']:
                lines.append(f"  Ошибки C={s['concurrency']}: `{json.dumps(s['error_types'], ensure_ascii=False)}`.")
    lines += ["", "Сначала сравнить wall и pipeline latency: большая разница указывает на накладные расходы запуска CLI, но не измеряет отдельно CPU или загрузку модели. "
              "При rate_limit проверить квоты OpenRouter, при out_of_memory — память и число процессов. Без поэтапного профилирования CPU/GPU, Qdrant и LLM нельзя однозначно определить bottleneck. "
              "Для сервиса с постоянно загруженными моделями нужен отдельный повторный тест.", "", "Подробности: `results.jsonl`, `summary.json`, `run_config.json`. Прогрев не включён в таблицу.", ""]
    return "\n".join(lines)


def write_outputs(out, config, summaries, state):
    (out / "summary.json").write_text(json.dumps({"status": state, "series": summaries}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "report.md").write_text(report(config, summaries, state), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--requests", type=int, default=20, help="unique questions per series")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--pipelines", nargs="+", choices=PIPELINES, default=list(PIPELINES))
    parser.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    parser.add_argument("--model", default=os.environ.get("OPENROUTER_MODEL", "openai/gpt-4.1-mini"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--candidate-k", type=int, default=60)
    parser.add_argument("--context-chars", type=int, default=24000)
    parser.add_argument("--machine", default="", help="Test location, physical machine, GPU, Qdrant version, etc.")
    parser.add_argument("--qdrant-description", default="local or QDRANT_URL environment; verify actual deployment")
    parser.add_argument("--run", action="store_true", help="Explicitly authorize real LLM calls")
    args = parser.parse_args()
    if (args.requests < 1 or args.warmup < 0 or not math.isfinite(args.timeout) or args.timeout <= 0 or min(args.concurrency) < 1 or max(args.concurrency) > args.requests or len(set(args.concurrency)) != len(args.concurrency) or len(set(args.pipelines)) != len(args.pipelines) or min(args.top_k, args.candidate_k, args.context_chars) < 1 or args.candidate_k < args.top_k):
        parser.error("Invalid requests/concurrency/warmup/timeout/search parameters")
    args.concurrency.sort()
    return args


def main():
    args = parse_args()
    planned_requests = len(args.pipelines) * (len(args.concurrency) * args.requests + args.warmup)
    planned_llm = sum((1 if p == 'baseline' else 4) * (len(args.concurrency) * args.requests + args.warmup) for p in args.pipelines)
    print(f"CLI requests including warmup: {planned_requests}; logical LLM calls up to {planned_llm} before retries.", flush=True)
    if not args.run:
        print("Dry run: add --run to execute real paid inference.")
        return 0

    args.dataset, args.index, args.output = (p.resolve() for p in (args.dataset, args.index, args.output))
    for path in (args.dataset, args.index, *(ROOT / "code/hw3" / f"{p}.py" for p in args.pipelines)):
        if not path.is_file():
            raise SystemExit(f"Required file missing: {path}")
    questions, warm = read_questions(args.dataset, args.requests, args.seed)
    config = {"started_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "hardware": hardware(), "git": git_info(),
              "dataset_sha256": fingerprint(args.dataset), "index_sha256": fingerprint(args.index),
              "question_ids": [q[0] for q in questions], "warmup_question_id": warm[0][0],
              "pipelines": args.pipelines, "concurrency": args.concurrency, "seed": args.seed, "warmup": args.warmup,
              "timeout": args.timeout, "model": args.model, "mode": args.mode, "device": args.device,
              "top_k": args.top_k, "candidate_k": args.candidate_k, "context_chars": args.context_chars,
              "machine": args.machine, "qdrant_description": args.qdrant_description}
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / name).exists() for name in ("results.jsonl", "summary.json", "report.md", "run_config.json")):
        raise SystemExit("Output already exists; choose a fresh --output directory")
    (args.output / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summaries = []
    state = "incomplete"
    write_outputs(args.output, config, summaries, state)
    with (args.output / "results.jsonl").open("x", encoding="utf-8") as handle:
        def log(row):
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()

        for pipeline in args.pipelines:
            for _ in range(args.warmup):
                row = run_one(args, pipeline, 1, warm[0], "warmup")
                log(row)
                if row["status"] != "ok":
                    write_outputs(args.output, config, summaries, "warmup_failed")
                    print(f"Warmup failed: {pipeline}: {row['error']}. Diagnose HW3 CLI before rerun.", file=sys.stderr)
                    return 2
            for concurrency in args.concurrency:
                rows = []
                start = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
                    futures = [executor.submit(run_one, args, pipeline, concurrency, q) for q in questions]
                    for future in concurrent.futures.as_completed(futures):
                        row = future.result()
                        log(row)
                        rows.append(row)
                        print(f"{pipeline} C={concurrency}: {len(rows)}/{len(questions)} {row['status']} {row['wall_s']:.2f}s", flush=True)
                summaries.append(summarize(rows, time.perf_counter() - start, pipeline, concurrency))
                write_outputs(args.output, config, summaries, state)
        state = "complete"
    write_outputs(args.output, config, summaries, state)
    print(f"Report: {args.output / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
