import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "articles.json"
        self.rows = [
            {
                "id": 1105348 + i,
                "title": "Redis cache",
                "hubs": ["Redis"],
                "text": f"Redis хранит значение номер {i}.\nRedis поддерживает истечение ключей.",
                "blog": "StudyAI" if i == 4 else "Independent",
            }
            for i in range(5)
        ]
        self.path.write_text(json.dumps(self.rows, ensure_ascii=False), encoding="utf-8")
        self.articles = main.load_articles(self.path, 5, 1105348, 1106348)

    def raw(self, kind, group):
        sources = {
            f"S{i}": [[1, 1], [2, 2]] if kind == "compositional" else [[1, 1]]
            for i, _ in enumerate(group, 1)
        }
        return {
            "question": f"Как работает Redis в случае {kind}?",
            "answer": "Redis хранит значения.",
            "type": kind,
            "difficulty": {"factual": "easy", "multi_document": "medium", "compositional": "hard"}[
                kind
            ],
            "sources": sources,
        }

    def test_corpus_and_exclusions(self):
        self.assertEqual(main.excluded_articles(self.articles, set()), {1105352})
        self.assertEqual(main.corpus_version(self.articles), main.corpus_version(self.articles))
        self.rows[0]["id"] = 1017434
        self.path.write_text(json.dumps(self.rows), encoding="utf-8")
        with self.assertRaises(ValueError):
            main.load_articles(self.path, 5, 1105348, 1106348)

    def test_markdown_and_metadata(self):
        folder = Path(self.temp.name) / "articles"
        folder.mkdir()
        for row in self.rows:
            (folder / f"{row['id']}.md").write_text(
                f"# {row['title']}\n\n{row['text']}", encoding="utf-8"
            )
        meta = folder.parent / "articles_meta.jsonl"
        meta.write_text(
            "\n".join(
                json.dumps({k: v for k, v in row.items() if k not in ("text", "title")})
                for row in self.rows
            ),
            encoding="utf-8",
        )
        articles = main.load_articles(folder, 5, 1105348, 1106348)
        self.assertEqual(articles[0]["title"], "Redis cache")
        self.assertTrue(articles[0]["text"].startswith("# Redis cache"))
        self.assertEqual(main.excluded_articles(articles, set()), {1105352})
        (folder / "1105352.md").unlink()
        with self.assertRaises(ValueError):
            main.load_articles(folder, 4, 1105348, 1106348)

    def test_real_metadata_schema(self):
        rows = [
            {"article_id": "1105424", "author": "StudyAI", "hubs": ["Блог компании StudyAI"]},
            {"article_id": "1105430", "author": "DimaIam", "hubs": ["Блог компании StudyAI", "ИИ"]},
            {"article_id": "1105444", "author": "kampus_ai", "hubs": []},
            {"article_id": "1105434", "author": "tohas1986", "hubs": ["Блог компании OpenYard"]},
            {
                "article_id": "1105422",
                "author": "other",
                "hubs": [],
                "primary_hub": "Блог компании Ranvik",
            },
        ]
        for row in rows:
            row.update(text="Тестовый текст статьи", tags=["тест"], tokens=10)
        self.path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        articles = main.load_articles(self.path, 5, 1105348, 1106348)
        self.assertEqual(
            main.exclusion_groups(articles),
            {
                "StudyAI": {1105424, 1105430},
                "Кэмп": {1105444},
                "Ranvik": {1105422},
            },
        )
        self.assertEqual(
            main.excluded_articles(articles, set()), {1105424, 1105430, 1105444, 1105422}
        )
        self.assertEqual(articles[0]["tags"], ["тест"])

    def test_reject_chunks(self):
        self.rows[0]["chunk_id"] = "chunk_1"
        self.path.write_text(json.dumps(self.rows), encoding="utf-8")
        with self.assertRaises(ValueError):
            main.load_articles(self.path, 5, 1105348, 1106348)

    def test_validate_types(self):
        for kind in main.TYPES:
            group = self.articles[:2] if kind == "multi_document" else self.articles[:1]
            item = main.validate_question(self.raw(kind, group), kind, group, set())
            self.assertEqual(len(item["ground_truth_docs"]), len(group))
            for doc, article in zip(item["ground_truth_docs"], group):
                for e in doc["evidence"]:
                    self.assertEqual(article["text"][e["start"] : e["end"]], e["text"])

    def test_reject_invalid_qa(self):
        group = self.articles[:1]
        raw = self.raw("factual", group)
        with self.assertRaises(ValueError):
            main.validate_question(
                raw, "factual", group, {main.normalize_question(raw["question"])}
            )
        raw["sources"]["S1"] = [[99, 99]]
        with self.assertRaises(ValueError):
            main.validate_question(raw, "factual", group, set())

    def test_source_line_ranges_preserve_original(self):
        text = "# Заголовок\r\n\r\n  Redis — хранит  ключи.\r\n| x | y |\r\nКонец."
        lines = main.source_lines(text)
        self.assertIn("3:   Redis — хранит  ключи.", main.numbered_text(text))
        a, b = main.range_span(text, lines, [3, 4])
        self.assertEqual(text[a:b], "Redis — хранит  ключи.\r\n| x | y |")
        for bounds in ([0, 1], [4, 3], [1, 999], [True, 2], ["1", 2], [2, 2]):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                main.range_span(text, lines, bounds)

    def test_reject_wrong_source_label_and_overlapping_ranges(self):
        group = self.articles[:2]
        raw = self.raw("multi_document", group)
        raw["sources"]["S3"] = raw["sources"].pop("S2")
        with self.assertRaises(ValueError):
            main.validate_question(raw, "multi_document", group, set())
        raw = self.raw("compositional", group[:1])
        raw["sources"]["S1"] = [[1, 2], [2, 2]]
        with self.assertRaises(ValueError):
            main.validate_question(raw, "compositional", group[:1], set())

    def test_api_call_cap(self):
        output = Path(self.temp.name) / "cap.json"
        argv = [
            "main.py",
            "--corpus",
            str(self.path),
            "--output",
            str(output),
            "--expected-count",
            "5",
            "--expected-excluded",
            "1",
            "--per-type",
            "1",
            "--max-api-calls",
            "1",
        ]
        with (
            patch("sys.argv", argv),
            patch.dict("os.environ", {"OPENROUTER_API_KEY": "fake"}),
            patch.object(
                main, "generate_question", side_effect=lambda s, k, m, t, g: self.raw(t, g)
            ) as gen,
        ):
            with self.assertRaises(SystemExit):
                main.main()
            self.assertEqual(gen.call_count, 1)
        self.assertEqual(
            len(json.loads(output.with_name("cap.partial.json").read_text(encoding="utf-8"))), 1
        )

    def test_full_run_mocked(self):
        output = Path(self.temp.name) / "eval.json"
        argv = [
            "main.py",
            "--corpus",
            str(self.path),
            "--output",
            str(output),
            "--expected-count",
            "5",
            "--expected-excluded",
            "1",
            "--per-type",
            "1",
        ]
        with (
            patch("sys.argv", argv),
            patch.dict("os.environ", {"OPENROUTER_API_KEY": "fake"}),
            patch.object(
                main, "generate_question", side_effect=lambda s, k, m, t, g: self.raw(t, g)
            ),
        ):
            main.main()
        dataset = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual({q["type"] for q in dataset}, set(main.TYPES))
        self.assertEqual(len(dataset), 3)
        self.assertTrue(all(q["split"] == "dev" for q in dataset))
        self.assertTrue(output.with_name("eval.manifest.json").exists())
        self.assertFalse(output.with_name("eval.partial.json").exists())


if __name__ == "__main__":
    unittest.main()
