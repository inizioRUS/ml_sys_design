"""Offline EDA of a generated Habr dev set. No network or LLM calls."""

import argparse
import csv
import hashlib
import json
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

TYPES = ("factual", "multi_document", "compositional")
LEVELS = ("easy", "medium", "hard")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def distribution(values):
    ordered = sorted(values)
    position = (len(ordered) - 1) * 0.95
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return {
        "min": ordered[0],
        "median": statistics.median(ordered),
        "p95": round(ordered[low] + (ordered[high] - ordered[low]) * (position - low), 2),
        "max": ordered[-1],
    }


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze(dataset_path, manifest_path, out, metadata_path=None, articles_path=None):
    data, manifest = load_json(dataset_path), load_json(manifest_path)
    if not data:
        raise ValueError("Empty dataset")
    out.mkdir(parents=True, exist_ok=True)
    corpus = set(map(int, manifest["corpus_article_ids"]))
    excluded = set(map(int, manifest["excluded_article_ids"]))
    ids, questions, refs, spans, rows = Counter(), Counter(), Counter(), [], []
    types, levels, source_counts, issues = Counter(), Counter(), Counter(), []
    text_cache = {}
    if articles_path is not None:
        files = {int(p.stem): p for p in articles_path.glob("*.md") if p.stem.isdecimal()}
        if set(files) != corpus:
            raise ValueError("Local Markdown ID set differs from manifest")
    else:
        files = {}
    for item in data:
        qid = item["id"]
        question = item["question"]
        answers = item["answers"]
        answer = "\n".join(answers)
        kind, level = item["type"], item["difficulty"]
        docs = item["ground_truth_docs"]
        ids[qid] += 1
        questions[normalized(question)] += 1
        types[kind] += 1
        levels[level] += 1
        source_counts[len(docs)] += 1
        doc_ids = [int(doc["article_id"]) for doc in docs]
        problems = []
        if not question.strip() or not answers or any(not a.strip() for a in answers):
            problems.append("empty_question_or_answer")
        if kind not in TYPES or level not in LEVELS:
            problems.append("invalid_type_or_difficulty")
        if (
            item.get("corpus_version") != manifest["corpus_version"]
            or item.get("split") != manifest["split"]
        ):
            problems.append("version_or_split_mismatch")
        if not set(doc_ids) <= corpus:
            problems.append("gold_outside_manifest")
        if set(doc_ids) & excluded:
            problems.append("excluded_gold")
        if len(set(doc_ids)) != len(doc_ids) or len(docs) != (2 if kind == "multi_document" else 1):
            problems.append("wrong_source_count")
        for doc, aid in zip(docs, doc_ids):
            refs[aid] += 1
            if doc.get("document_id") != f"habr:{aid}":
                problems.append("document_id_mismatch")
            if doc.get("url", "").rstrip("/") != f"https://habr.com/ru/articles/{aid}":
                problems.append("url_mismatch")
            evidence = doc.get("evidence", [])
            if not evidence or doc.get("text") != "\n\n".join(e["text"] for e in evidence):
                problems.append("evidence_join_mismatch")
            previous_end = -1
            for e in evidence:
                start, end, quote = e["start"], e["end"], e["text"]
                spans.append(len(quote))
                if start < 0 or end <= start or end - start != len(quote) or not quote.strip():
                    problems.append("invalid_span")
                if start < previous_end:
                    problems.append("overlapping_spans")
                previous_end = end
                if articles_path is not None and aid in files:
                    if aid not in text_cache:
                        text_cache[aid] = files[aid].read_text(encoding="utf-8-sig")
                    if text_cache[aid][start:end] != quote:
                        problems.append("original_text_mismatch")
        if kind == "compositional" and sum(len(g.get("evidence", [])) for g in docs) < 2:
            problems.append("too_few_compositional_spans")
        issues.extend({"id": qid, "issue": p} for p in sorted(set(problems)))
        rows.append(
            {
                "id": qid,
                "type": kind,
                "difficulty": level,
                "question_chars": len(question),
                "answer_chars": len(answer),
                "question_words": len(question.split()),
                "answer_words": len(answer.split()),
                "source_count": len(docs),
                "article_ids": ";".join(map(str, doc_ids)),
                "review_status": item.get("review_status", "unknown"),
            }
        )
    sha_ok = hashlib.sha256(dataset_path.read_bytes()).hexdigest() == manifest["dataset_sha256"]
    unique = set(refs)
    summary = {
        "questions": len(data),
        "types": dict(types),
        "difficulty": dict(levels),
        "type_difficulty": {
            t: dict(Counter(x["difficulty"] for x in data if x["type"] == t)) for t in TYPES
        },
        "corpus_articles": len(corpus),
        "excluded_articles": len(excluded),
        "unique_gold_articles": len(unique),
        "gold_references": sum(refs.values()),
        "coverage_corpus_pct": round(100 * len(unique & corpus) / len(corpus), 2),
        "coverage_eligible_pct": round(
            100 * len(unique & (corpus - excluded)) / len(corpus - excluded), 2
        ),
        "questions_all_gold_in_manifest": sum(
            bool(x["ground_truth_docs"])
            and all(int(g["article_id"]) in corpus for g in x["ground_truth_docs"])
            for x in data
        ),
        "source_counts": dict(source_counts),
        "evidence_spans": len(spans),
        "gold_outside_manifest": sorted(unique - corpus),
        "excluded_gold": sorted(unique & excluded),
        "duplicate_ids": sum(n - 1 for n in ids.values()),
        "duplicate_questions": sum(n - 1 for n in questions.values()),
        "structural_issues": issues,
        "dataset_hash_matches": sha_ok,
        "manifest_counts_match": dict(types) == manifest["counts"],
        "review_status": dict(Counter(r["review_status"] for r in rows)),
        "original_text_check": "performed" if articles_path is not None else "not_run",
        "api_calls": manifest["api_calls"],
        "rejection_reasons": manifest["rejection_reasons"],
        "acceptance_pct": round(100 * len(data) / manifest["api_calls"], 2),
        "lengths": {
            t: {
                key: distribution([r[key] for r in rows if t == "all" or r["type"] == t])
                for key in ("question_chars", "answer_chars", "question_words", "answer_words")
            }
            for t in (*TYPES, "all")
        },
        "metadata_check": "not_run",
    }
    hub_rows = []
    if metadata_path is not None:
        meta = {}
        for line in metadata_path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                record = json.loads(line)
                aid = int(record["article_id"])
                if aid in meta:
                    raise ValueError(f"Duplicate metadata ID {aid}")
                meta[aid] = record
        if set(meta) != corpus:
            raise ValueError("Metadata ID set differs from manifest")
        all_hubs = Counter(meta[aid].get("primary_hub") or "unknown" for aid in corpus)
        eligible_hubs = Counter(
            meta[aid].get("primary_hub") or "unknown" for aid in corpus - excluded
        )
        gold_hubs = Counter(meta[aid].get("primary_hub") or "unknown" for aid in unique & corpus)
        for hub, n in all_hubs.most_common():
            hub_rows.append(
                {
                    "primary_hub": hub,
                    "corpus_articles": n,
                    "eligible_articles": eligible_hubs[hub],
                    "gold_articles": gold_hubs[hub],
                    "coverage_pct": round(100 * gold_hubs[hub] / n, 2),
                }
            )
        summary.update(
            metadata_check="performed",
            primary_hubs_corpus=len(all_hubs),
            primary_hubs_gold=len(gold_hubs),
            primary_hubs_eligible=len(eligible_hubs),
        )
        write_csv(out / "hub_coverage.csv", hub_rows, list(hub_rows[0]))
    write_csv(out / "questions.csv", rows, list(rows[0]))
    write_csv(out / "structural_issues.csv", issues, ["id", "issue"])
    write_csv(
        out / "article_usage.csv",
        [{"article_id": aid, "question_references": n} for aid, n in refs.most_common()],
        ["article_id", "question_references"],
    )
    audit = [
        {
            "id": x["id"],
            "type": x["type"],
            "difficulty": x["difficulty"],
            "question": x["question"],
            "answer": "\n".join(x["answers"]),
            "sources": "\n\n".join(f"{g['url']}\n{g['text']}" for g in x["ground_truth_docs"]),
            "status": "pending",
            "notes": "",
        }
        for x in data
    ]
    write_csv(out / "review_template.csv", audit, list(audit[0]))
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot(rows, summary, hub_rows, out)
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "lengths"}, ensure_ascii=False, indent=2
        )
    )
    if (
        issues
        or not sha_ok
        or not summary["manifest_counts_match"]
        or summary["duplicate_ids"]
        or summary["duplicate_questions"]
    ):
        raise SystemExit("Structural checks failed; inspect summary.json")
    return summary


def plot(rows, summary, hubs, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(name):
        plt.tight_layout()
        plt.savefig(out / name, dpi=160, bbox_inches="tight")
        plt.close()

    plt.figure(figsize=(7, 4))
    bottom = [0] * len(TYPES)
    for level in LEVELS:
        values = [summary["type_difficulty"][t].get(level, 0) for t in TYPES]
        plt.bar(TYPES, values, bottom=bottom, label=level)
        bottom = [a + b for a, b in zip(bottom, values)]
    plt.ylabel("Questions")
    plt.title("Question type and difficulty")
    plt.legend()
    save("types_difficulty.png")
    for key, name, title in (
        ("question_chars", "question_lengths.png", "Question length by type"),
        ("answer_chars", "answer_lengths.png", "Answer length by type"),
    ):
        plt.figure(figsize=(7, 4))
        plt.boxplot([[r[key] for r in rows if r["type"] == t] for t in TYPES])
        plt.xticks(range(1, len(TYPES) + 1), TYPES)
        plt.ylabel("Characters")
        plt.title(title)
        save(name)
    plt.figure(figsize=(6, 4))
    counts = summary["source_counts"]
    plt.bar([str(k) for k in sorted(counts)], [counts[k] for k in sorted(counts)])
    plt.xlabel("Gold articles per question")
    plt.ylabel("Questions")
    save("sources_per_question.png")
    plt.figure(figsize=(7, 3))
    n, used, excl = (
        summary["corpus_articles"],
        summary["unique_gold_articles"],
        summary["excluded_articles"],
    )
    left = 0
    for label, count in (
        ("Gold", used),
        ("Eligible, not used", n - used - excl),
        ("Excluded", excl),
    ):
        plt.barh(["Corpus"], [count], left=left, label=f"{label}: {count}")
        left += count
    plt.xlabel("Unique articles")
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    save("article_coverage.png")
    plt.figure(figsize=(8, 4))
    reasons = sorted(summary["rejection_reasons"].items(), key=lambda p: p[1])
    if reasons:
        plt.barh([p[0] for p in reasons], [p[1] for p in reasons])
    plt.xlabel("Rejected generations")
    plt.title("Generation rejection reasons")
    save("rejections.png")
    if hubs:
        top = sorted(hubs, key=lambda r: r["corpus_articles"], reverse=True)[:12][::-1]
        plt.figure(figsize=(10, 6))
        plt.barh(
            [r["primary_hub"] for r in top], [r["corpus_articles"] for r in top], label="Corpus"
        )
        plt.barh([r["primary_hub"] for r in top], [r["gold_articles"] for r in top], label="Gold")
        plt.legend()
        plt.xlabel("Unique articles")
        plt.title("Coverage of top primary hubs")
        save("hub_coverage.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--articles", type=Path)
    args = parser.parse_args()
    analyze(args.dataset, args.manifest, args.output, args.metadata, args.articles)


if __name__ == "__main__":
    main()
