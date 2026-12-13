"""Canonical corpus loading: same schema and hash as the dev generator."""

import hashlib
import json
import logging
import re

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
