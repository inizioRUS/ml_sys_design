"""Generate synthetic dev questions from a frozen, pre-chunking Habr corpus."""

import argparse
import hashlib
import json
import logging
import os
import random
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import requests

if __package__:
    from .prompt import PROMPT_GEN_DATASET
else:
    from prompt import PROMPT_GEN_DATASET

TYPES = ("factual", "multi_document", "compositional")
DIFFICULTIES = {
    "factual": {"easy"},
    "multi_document": {"medium", "hard"},
    "compositional": {"hard"},
}
BLOG_ALIASES = {
    "StudyAI": {"studyai"},
    "Кэмп": {"кэмп", "камп", "kampus", "kampusai", "кампус", "кэмпус"},
    "Ranvik": {"ranvik", "ранвик"},
}
MODEL = "deepseek/deepseek-v3.2"
API_URL = "https://openrouter.ai/api/v1/chat/completions"
LOG = logging.getLogger(__name__)


def read_records(path):
    with path.open(encoding="utf-8-sig") as stream:
        if path.suffix.lower() == ".jsonl":
            records = [json.loads(line) for line in stream if line.strip()]
        else:
            records = json.load(stream)
    if isinstance(records, dict):
        records = records.get("articles", records.get("documents"))
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError("Expected JSON array, articles/documents array or JSONL objects")
    return records


def record_id(row):
    metadata = row.get("metadata") or {}
    raw_id = next(
        (
            row.get(k)
            for k in ("article_id", "source_id", "id", "document_id", "post_id")
            if row.get(k) is not None
        ),
        None,
    )
    url = row.get("url") or row.get("source_url") or metadata.get("url") or ""
    url_id = re.search(r"habr\.com/(?:[^/]+/)*articles/(\d+)(?:[/?#]|$)", str(url))
    if raw_id is None and url_id:
        raw_id = url_id.group(1)
    try:
        article_id = int(str(raw_id).removeprefix("habr:"))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid article ID: {raw_id!r}") from exc
    if url_id and int(url_id.group(1)) != article_id:
        raise ValueError(f"URL/ID mismatch: {article_id}")
    return article_id


def markdown_records(path, metadata_path=None):
    if metadata_path is None:
        sibling = path.parent / "articles_meta.jsonl"
        if sibling.is_file():
            metadata_path = sibling
    by_id = {}
    if metadata_path is not None:
        for row in read_records(metadata_path):
            article_id = record_id(row)
            if article_id in by_id:
                raise ValueError(f"Duplicate metadata ID: {article_id}")
            by_id[article_id] = row
    result = []
    files = sorted(path.glob("*.md"))
    if not files:
        raise ValueError(f"No Markdown articles in {path}")
    for file in files:
        if not file.stem.isdecimal():
            raise ValueError(f"Expected numeric article filename: {file.name}")
        article_id = int(file.stem)
        text = file.read_text(encoding="utf-8-sig")
        title = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
        if metadata_path is not None and article_id not in by_id:
            raise ValueError(f"Missing metadata for {article_id}")
        row = dict(by_id.get(article_id, {}))
        row.update(article_id=article_id, text=text)
        if not row.get("title"):
            row["title"] = title.group(1).strip() if title else ""
        result.append(row)
    extra = set(by_id) - {row["article_id"] for row in result}
    if extra:
        raise ValueError(f"Metadata IDs without Markdown files: {sorted(extra)}")
    LOG.info("Markdown files=%s; metadata=%s", len(result), metadata_path or "not supplied")
    return result


def load_articles(path, expected_count, min_id, max_id, metadata_path=None):
    articles = {}
    if metadata_path is not None and not path.is_dir():
        raise ValueError("--metadata is supported for a Markdown directory")
    records = markdown_records(path, metadata_path) if path.is_dir() else read_records(path)
    for row in records:
        if any(key in row for key in ("chunk_id", "chunk_index", "chunk_text")):
            raise ValueError("Input contains chunks; use full articles before chunking")
        metadata = row.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")
        article_id = record_id(row)
        if not min_id <= article_id <= max_id:
            raise ValueError(f"Article {article_id} outside expected corpus ID range")
        if article_id in articles:
            raise ValueError(f"Repeated article ID {article_id}; input may contain chunks")
        text = row.get("text") or row.get("markdown") or row.get("content")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Empty or invalid full text: {article_id}")
        articles[article_id] = {
            "article_id": article_id,
            "url": f"https://habr.com/ru/articles/{article_id}/",
            "title": str(row.get("title") or metadata.get("title") or ""),
            "text": text,
            "hubs": row.get("hubs") or metadata.get("hubs") or [],
            "primary_hub": row.get("primary_hub") or metadata.get("primary_hub") or "",
            "tags": row.get("tags") or metadata.get("tags") or [],
            "complexity": row.get("complexity"),
            "tokens": row.get("tokens"),
            "source_sha256": row.get("sha256"),
            "blog": {
                k: row.get(k) or metadata.get(k)
                for k in (
                    "blog",
                    "company",
                    "author",
                    "author_name",
                    "corporate_blog",
                    "company_name",
                    "company_alias",
                    "blog_name",
                    "blog_url",
                    "author_login",
                    "companies",
                    "corporate_hubs",
                    "company_hubs",
                )
            },
        }
    if len(articles) != expected_count:
        raise ValueError(f"Expected {expected_count} articles, got {len(articles)}")
    return [articles[key] for key in sorted(articles)]


def corpus_version(articles):
    raw = json.dumps(articles, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return "habr-sha256:" + hashlib.sha256(raw).hexdigest()


def normalized_blog(value):
    value = str(value).casefold().strip()
    value = re.sub(r"^блог\s+(?:компании\s+)?", "", value)
    return re.sub(r"[^\w]|_", "", value)


def blog_values(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from blog_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from blog_values(item)
    elif isinstance(value, str):
        yield value


def exclusion_groups(articles):
    groups = {name: set() for name in BLOG_ALIASES}
    for article in articles:
        fields = [article["blog"], article["hubs"], article.get("primary_hub")]
        names = {normalized_blog(v) for v in blog_values(fields)}
        for name, aliases in BLOG_ALIASES.items():
            if names & aliases:
                groups[name].add(article["article_id"])
    return groups


def excluded_articles(articles, manual_ids):
    known = {a["article_id"] for a in articles}
    if not manual_ids <= known:
        raise ValueError(f"Excluded IDs not in corpus: {sorted(manual_ids - known)}")
    return set().union(*exclusion_groups(articles).values(), manual_ids)


def tokens(value):
    return set(re.findall(r"[a-zа-яё0-9]{3,}", str(value).casefold()))


def candidates(articles, kind, seed):
    rng = random.Random(seed)
    if kind != "multi_document":
        result = [(a,) for a in articles]
        rng.shuffle(result)
        return result
    # Candidate selection is independent of every tested chunking/index strategy.
    # Prefer pairs sharing specific title words and/or hubs, not random articles.
    features = {
        a["article_id"]: (tokens(a["title"]) | tokens(a.get("tags", [])), tokens(a["hubs"]))
        for a in articles
    }
    freq = Counter(w for title, _ in features.values() for w in title)
    pairs = []
    for left, right in combinations(articles, 2):
        lt, lh = features[left["article_id"]]
        rt, rh = features[right["article_id"]]
        score = sum(1 / freq[w] for w in sorted(lt & rt)) + 0.1 * len(lh & rh)
        if score > 0:
            pairs.append((score, rng.random(), (left, right)))
    pairs.sort(key=lambda p: (-p[0], p[1]))
    return [p[2] for p in pairs]


def extract_json_from_response(content):
    content = content.strip()
    if content.startswith("```") and content.endswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I)
    result = json.loads(content)
    if not isinstance(result, dict):
        raise ValueError("LLM response must be a JSON object")
    return result


def source_lines(text):
    """Return original lines with their character offsets (1-based line IDs)."""
    lines = []
    offset = 0
    for line in text.splitlines(keepends=True):
        lines.append((offset, offset + len(line), line))
        offset += len(line)
    return lines


def numbered_text(text):
    # Number blank lines too: no content is omitted or truncated.
    return "\n".join(
        f"{i}: {line.rstrip(chr(10) + chr(13))}"
        for i, (_, _, line) in enumerate(source_lines(text), 1)
    )


def range_span(text, lines, bounds):
    if not isinstance(bounds, list) or len(bounds) != 2 or any(type(n) is not int for n in bounds):
        raise ValueError("Expected [first_line, last_line] with integer line IDs")
    first, last = bounds
    if not 1 <= first <= last <= len(lines):
        raise ValueError("Evidence line range outside article")
    start, end = lines[first - 1][0], lines[last - 1][1]
    original = text[start:end]
    start += len(original) - len(original.lstrip())
    end -= len(original) - len(original.rstrip())
    if end - start < 15:
        raise ValueError("Evidence range too short or empty")
    return start, end


def generate_question(session, api_key, model, kind, articles):
    payload = {
        "type": kind,
        "articles": [
            {"source": f"S{i}", "title": a["title"], "text": numbered_text(a["text"])}
            for i, a in enumerate(articles, 1)
        ],
    }
    response = session.post(
        API_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": PROMPT_GEN_DATASET},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "temperature": 0.2,
            "max_tokens": 2400,
        },
        timeout=120,
    )
    response.raise_for_status()
    choice = response.json()["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("Truncated model response")
    return extract_json_from_response(choice["message"]["content"])


def normalize_question(question):
    return " ".join(re.findall(r"\w+", question.casefold()))


def validate_question(raw, kind, articles, seen):
    if raw.get("skip") is True:
        raise ValueError("Model rejected unsuitable sources")
    question, answer = raw.get("question"), raw.get("answer")
    if not all(isinstance(s, str) and s.strip() for s in (question, answer)):
        raise ValueError("Empty question/answer")
    if not re.search(r"[а-яё]", question, re.I) or not re.search(r"[а-яё]", answer, re.I):
        raise ValueError("Expected Russian QA")
    key = normalize_question(question)
    if not key or key in seen:
        raise ValueError("Duplicate question")
    if raw.get("type") != kind or raw.get("difficulty") not in DIFFICULTIES[kind]:
        raise ValueError("Wrong question type/difficulty")
    sources = raw.get("sources")
    by_label = {f"S{i}": a for i, a in enumerate(articles, 1)}
    if not isinstance(sources, dict) or set(sources) != set(by_label):
        raise ValueError("Expected exactly the supplied source labels")
    docs = []
    for label, article in by_label.items():
        article_id = article["article_id"]
        ranges = sources[label]
        if not isinstance(ranges, list) or not ranges:
            raise ValueError("Missing evidence ranges")
        text = article["text"]
        lines = source_lines(text)
        spans = sorted(range_span(text, lines, bounds) for bounds in ranges)
        if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            raise ValueError("Overlapping evidence")
        if kind == "compositional" and len(spans) < 2:
            raise ValueError("Composite question requires multiple distinct evidence spans")
        evidence = [{"text": text[a:b], "start": a, "end": b} for a, b in spans]
        docs.append(
            {
                "article_id": article_id,
                "document_id": f"habr:{article_id}",
                "url": article["url"],
                "text": "\n\n".join(e["text"] for e in evidence),
                "evidence": evidence,
            }
        )
    return {
        "question": question.strip(),
        "answers": [answer.strip()],
        "type": kind,
        "difficulty": raw["difficulty"],
        "ground_truth_docs": docs,
    }


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus", type=Path, required=True, help="Markdown directory or JSON/JSONL full articles"
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        help="Metadata JSONL/JSON for Markdown directory; auto-detects sibling articles_meta.jsonl",
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("rag_eval_dataset.json")
    )
    parser.add_argument("--expected-count", type=int, default=432)
    parser.add_argument("--min-id", type=int, default=1105348)
    parser.add_argument("--max-id", type=int, default=1106348)
    parser.add_argument("--per-type", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--exclude-ids", type=Path, help="JSON array of article IDs from excluded series"
    )
    parser.add_argument("--expected-excluded", type=int, default=60)
    parser.add_argument(
        "--max-chars",
        type=int,
        default=100000,
        help="Skip oversized input groups entirely; never truncate article text",
    )
    parser.add_argument("--max-attempts-per-type", type=int, default=250)
    parser.add_argument(
        "--max-api-calls",
        type=int,
        default=None,
        help="Optional hard limit on attempted API calls across all types",
    )
    parser.add_argument("--model", default=os.getenv("OPENROUTER_MODEL", MODEL))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if min(args.per_type, args.max_chars, args.max_attempts_per_type) <= 0:
        raise SystemExit("Counts and max-chars must be positive")
    if args.max_api_calls is not None and args.max_api_calls <= 0:
        raise SystemExit("--max-api-calls must be positive")
    articles = load_articles(
        args.corpus, args.expected_count, args.min_id, args.max_id, args.metadata
    )
    manual_ids = (
        set(json.loads(args.exclude_ids.read_text(encoding="utf-8"))) if args.exclude_ids else set()
    )
    excluded = excluded_articles(articles, manual_ids)
    for blog, ids in exclusion_groups(articles).items():
        LOG.info("Excluded %s: %s IDs: %s", blog, len(ids), sorted(ids))
    LOG.info("Detected excluded IDs (%s): %s", len(excluded), sorted(excluded))
    LOG.info(
        "Corpus articles=%s; eligible after blog exclusions=%s",
        len(articles),
        len(articles) - len(excluded),
    )
    if len(excluded) != args.expected_excluded:
        raise SystemExit(
            f"Expected {args.expected_excluded} excluded articles; identified {len(excluded)}. "
            "Verify blog metadata or provide --exclude-ids with confirmed IDs."
        )
    version = corpus_version(articles)
    pool = [a for a in articles if a["article_id"] not in excluded]
    groups = {
        kind: [
            g
            for g in candidates(pool, kind, args.seed + i)
            if sum(len(a["text"]) + len(a["title"]) for a in g) <= args.max_chars
        ]
        for i, kind in enumerate(TYPES)
    }
    LOG.info(
        "Corpus=%s, articles=%s, excluded=%s, candidate groups=%s",
        version,
        len(articles),
        len(excluded),
        {k: len(v) for k, v in groups.items()},
    )
    if args.dry_run:
        if any(len(g) < args.per_type for g in groups.values()):
            LOG.warning("Not enough candidate groups for target; generation would fail")
        return
    if any(len(g) < args.per_type for g in groups.values()):
        raise SystemExit(
            "Not enough candidates; check full texts, title/hub metadata and length limit"
        )
    api_key = ""
    if not api_key:
        raise SystemExit("Set OPENROUTER_API_KEY in the environment")
    partial = args.output.with_name(args.output.stem + ".partial.json")
    manifest_path = args.output.with_name(args.output.stem + ".manifest.json")
    if not args.overwrite and any(p.exists() for p in (args.output, partial, manifest_path)):
        raise SystemExit(
            "Output already exists; choose another --output or explicitly use --overwrite"
        )
    if args.overwrite:
        partial.unlink(missing_ok=True)
    dataset, seen = [], set()
    counts = Counter()
    rejected = Counter()
    rejection_reasons = Counter()
    api_calls = 0
    with requests.Session() as session:
        for kind in TYPES:
            # Avoid repeated source articles within a type where possible.
            used = set()
            attempts = 0
            for group in groups[kind]:
                if counts[kind] >= args.per_type or attempts >= args.max_attempts_per_type:
                    break
                ids = {a["article_id"] for a in group}
                if ids & used:
                    continue
                if args.max_api_calls is not None and api_calls >= args.max_api_calls:
                    LOG.warning(
                        "API call limit reached (%s); counts=%s; rejected=%s",
                        api_calls,
                        dict(counts),
                        dict(rejection_reasons),
                    )
                    raise SystemExit(f"Stopped at API call limit; see {partial} if generated")
                attempts += 1
                api_calls += 1
                try:
                    raw = generate_question(session, api_key, args.model, kind, group)
                    item = validate_question(raw, kind, group, seen)
                except requests.RequestException as exc:
                    # Stop rather than repeatedly charging or hitting an invalid API key.
                    raise SystemExit(
                        f"API request failed; partial output retained if available: {exc}"
                    ) from exc
                except (ValueError, KeyError, TypeError, IndexError) as exc:
                    rejected[kind] += 1
                    rejection_reasons[str(exc)] += 1
                    LOG.warning("Rejected %s %s: %s", kind, sorted(ids), exc)
                    continue
                item.update(
                    id=f"q_{len(dataset):04d}",
                    corpus_version=version,
                    split="dev",
                    review_status="pending",
                )
                dataset.append(item)
                seen.add(normalize_question(item["question"]))
                used.update(ids)
                counts[kind] += 1
                write_json(partial, dataset)
                LOG.info("%s: %s/%s", kind, counts[kind], args.per_type)
    if any(counts[kind] != args.per_type for kind in TYPES):
        raise SystemExit(f"Incomplete dataset: {dict(counts)}; see {partial} if generated")
    manifest = {
        "corpus_version": version,
        "corpus_article_ids": [a["article_id"] for a in articles],
        "excluded_article_ids": sorted(excluded),
        "excluded_by_blog": {k: sorted(v) for k, v in exclusion_groups(articles).items()},
        "seed": args.seed,
        "model": args.model,
        "temperature": 0.2,
        "max_chars": args.max_chars,
        "prompt_sha256": hashlib.sha256(PROMPT_GEN_DATASET.encode()).hexdigest(),
        "counts": dict(counts),
        "rejected": dict(rejected),
        "split": "dev",
        "api_calls": api_calls,
        "rejection_reasons": dict(rejection_reasons),
        "evidence_selection": "original_line_ranges_v1",
        "dataset_sha256": hashlib.sha256(partial.read_bytes()).hexdigest(),
    }
    write_json(manifest_path, manifest)
    partial.replace(args.output)
    LOG.info("Saved %s questions to %s", len(dataset), args.output)


if __name__ == "__main__":
    main()
