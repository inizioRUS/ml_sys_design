"""Stage 1: load the frozen Markdown snapshot and create E5-safe token chunks."""

import argparse
import uuid
from pathlib import Path

from common import MANIFEST, MODEL, ROOT, WORK, load_json, save_json, sha256, write_line
from corpus import corpus_version, load_articles


def chunk_text(text, tokenizer, size, overlap):
    # Token offsets preserve original Markdown and evidence character coordinates.
    offsets = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False
    )["offset_mapping"]
    offsets = [(a, b) for a, b in offsets if b > a]
    if not offsets:
        return
    start = 0
    while start < len(offsets):
        end = min(start + size, len(offsets))
        while end > start:
            a, b = offsets[start][0], offsets[end - 1][1]
            chunk = text[a:b]
            # Re-tokenization can change boundary tokens; check actual prefixed input.
            if (
                len(tokenizer("passage: " + chunk, truncation=False, verbose=False)["input_ids"])
                <= 512
            ):
                break
            end -= 1
        if end <= start:
            raise ValueError("Unable to build a chunk within E5 limit")
        yield a, b, chunk
        if end == len(offsets):
            break
        start = max(start + 1, end - overlap)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--articles", type=Path, default=ROOT / "articles")
    p.add_argument("--metadata", type=Path, default=ROOT / "articles_meta.jsonl")
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    p.add_argument("--output", type=Path, default=WORK / "chunks.jsonl")
    p.add_argument("--chunk-size", type=int, default=480)
    p.add_argument("--overlap", type=int, default=64)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not 0 <= args.overlap < args.chunk_size <= 500:
        p.error("Require 0 <= overlap < chunk-size <= 500 (E5 limit 512 incl. prefix)")
    m = load_json(args.manifest)
    ids = set(m["corpus_article_ids"])
    articles = load_articles(args.articles, len(ids), min(ids), max(ids), args.metadata)
    if {a["article_id"] for a in articles} != ids or corpus_version(articles) != m[
        "corpus_version"
    ]:
        raise ValueError(
            "Corpus differs from dev manifest: do not benchmark against another snapshot"
        )
    print(
        f"Corpus verified: {len(articles)} articles (including articles excluded only from QA generation)"
    )
    if args.dry_run:
        return
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    count = 0
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for article in articles:
            aid = article["article_id"]
            doc_id = f"habr:{aid}"
            n = 0
            for i, (start, end, text) in enumerate(
                chunk_text(article["text"], tokenizer, args.chunk_size, args.overlap)
            ):
                key = (
                    f"{m['corpus_version']}:{args.chunk_size}:{args.overlap}:{doc_id}:{start}:{end}"
                )
                write_line(
                    f,
                    {
                        "chunk_id": str(uuid.uuid5(uuid.NAMESPACE_URL, key)),
                        "document_id": doc_id,
                        "doc_id": doc_id,
                        "article_id": aid,
                        "chunk_index": i,
                        "text": text,
                        "start": start,
                        "end": end,
                        "source_url": article["url"],
                        "metadata": {"title": article["title"], "url": article["url"]},
                    },
                )
                count += 1
                n += 1
            if not n:
                raise ValueError(f"No chunks for {doc_id}")
    tmp.replace(args.output)
    save_json(
        args.output.with_suffix(".manifest.json"),
        {
            "corpus_version": m["corpus_version"],
            "corpus_article_ids": sorted(ids),
            "embedding_model": MODEL,
            "chunk_size": args.chunk_size,
            "overlap": args.overlap,
            "chunk_count": count,
            "chunks_sha256": sha256(args.output),
        },
    )
    print(f"Saved {count} chunks to {args.output}")


if __name__ == "__main__":
    main()
