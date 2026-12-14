"""Minimal shared utilities for offline experiments (no backend dependencies)."""

import argparse
import hashlib
import json
import os
from pathlib import Path

MODEL = "intfloat/multilingual-e5-large"
CHAT_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4.1-mini")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "deepseek/deepseek-v3.2")
ROOT = Path("habr_rag_output")
DATASET = Path("code/gen_evals_dataset/rag_eval_dataset_v2.json")
MANIFEST = DATASET.with_suffix(".manifest.json")
WORK = ROOT / "hw3"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_line(f, value):
    f.write(json.dumps(value, ensure_ascii=False) + "\n")
    f.flush()


def search_args(parser: argparse.ArgumentParser):
    parser.add_argument("--index", type=Path, default=WORK / "index.json")
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://localhost:6333"))
    parser.add_argument("--device", default=None, help="cpu or cuda; default auto")
    parser.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--candidate-k", type=int, default=60)
    parser.add_argument("--context-chars", type=int, default=24000)
    return parser
